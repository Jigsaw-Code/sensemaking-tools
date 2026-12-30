# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""This module provides a wrapper around the Google Generative AI API."""

import asyncio
import inspect
import logging
import os
import random
import time
from typing import Any, Callable, Tuple, TypedDict

from google import genai
from google.api_core import exceptions as google_api_core_exceptions
from google.api_core import exceptions as google_exceptions
from google.genai import errors as google_genai_errors
from google.genai import types as genai_types
from google.protobuf import duration_pb2
from google.protobuf import json_format
import httpx
import pandas as pd
import tqdm.asyncio

from src import run_health
from src.models import base_model
from src.models import custom_types
from src.models.base_model import BaseModel


class GenaiModelError(Exception):
  """Base exception for errors in the GenaiModel."""

  pass


class ModelStalledError(GenaiModelError):
  """Raised when the model has returned only infrastructure errors for too long.

  Infrastructure errors (HTTP 429/503) never consume a job's standard retry
  budget. Instead, if no call on a model instance has succeeded for
  `max_stall_minutes` while infrastructure errors keep arriving, the model is
  considered stalled: all workers stop and this error is raised so the run
  fails loudly rather than silently degrading results.
  """

  pass


class Job(TypedDict, total=False):
  """A TypedDict for representing a job to be processed by the LLM."""

  allocations: Any | None
  job_id: int
  opinion: str | None
  opinion_num: int | None
  prompt: str
  response_mime_type: str | None
  response_schema: dict[str, Any] | None
  retry_attempts: int
  stats: dict[str, Any]
  system_prompt: str | None
  topic: str | None
  thinking_level: genai_types.ThinkingLevel | None
  temperature: float | None


# The maximum number of times an LLM call should be retried.
MAX_LLM_RETRIES = 20
# How long in seconds to wait between successful LLM calls.
WAIT_BETWEEN_SUCCESSFUL_CALLS_SECONDS = 0.1
# How long in seconds to wait between failed LLM calls.
FAIL_RETRY_DELAY_SECONDS = 60
# Initial global-pause delay in seconds for infrastructure errors (429/503)
# without a server-provided RetryInfo delay. Doubles on each new pause.
INFRA_INITIAL_BACKOFF_SECONDS = 2
# Cap in seconds for the infrastructure global-pause delay.
INFRA_MAX_BACKOFF_SECONDS = 60.0
# Minutes without any successful call (while infrastructure errors keep
# arriving) after which a model instance is declared stalled.
DEFAULT_MAX_STALL_MINUTES = 20
# Maximum number of concurrent API calls. By default Genai limits to 10.
MAX_CONCURRENT_CALLS = 100
# Default httpx async connection pool cap when aiohttp is not installed.
_DEFAULT_HTTPX_MAX_CONNECTIONS = 100
# Headroom multiplier applied when sizing max_connections above concurrency.
_HTTPX_POOL_HEADROOM_FACTOR = 2
# Maximum delay in seconds for any retry attempt (1 hour).
MAX_RETRY_DELAY_SECONDS = 3600
# Timeout in seconds for API calls. Default Gemini timeout is 10 minutes.
TIMEOUT_SECONDS = 601
# Default thinking level for Gemini.
THINKING_LEVEL: genai_types.ThinkingLevel | None = None
# Maximum combined character length of enum values in a per-batch constrained
# schema before falling back to an unconstrained schema on Gemini, whose
# server-side FST constraint compiler has a state-count limit (5888 states).
MAX_CONSTRAINED_ENUM_CHARS = 2500


COMPLETED_BATCH_JOB_STATES = frozenset({
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
})

# Standard google-genai environment variables for Vertex AI / ADC auth.
ENTERPRISE_ENV_VAR = "GOOGLE_GENAI_USE_ENTERPRISE"
VERTEXAI_ENV_VAR = "GOOGLE_GENAI_USE_VERTEXAI"
CLOUD_PROJECT_ENV_VAR = "GOOGLE_CLOUD_PROJECT"
CLOUD_LOCATION_ENV_VAR = "GOOGLE_CLOUD_LOCATION"
_TRUTHY_ENV_VALUES = frozenset({"1", "true"})


def _clean_optional_str(value: str | None) -> str | None:
  """Returns a stripped non-empty string, or None for None/blank input."""
  if value is None:
    return None
  stripped = value.strip()
  return stripped or None


def is_vertexai_enabled(vertexai: bool | None = None) -> bool:
  """Returns whether Vertex AI authentication is enabled.

  Matches the ``google-genai`` SDK's ``BaseApiClient.__init__`` precedence when
  ``vertexai`` is ``None``: checks ``GOOGLE_GENAI_USE_ENTERPRISE`` first (if
  set in the environment), then falls back to ``GOOGLE_GENAI_USE_VERTEXAI``,
  treating case-insensitive ``"true"`` or ``"1"`` as enabled.

  Args:
    vertexai: Optional explicit override. When ``None``, reads
      ``GOOGLE_GENAI_USE_ENTERPRISE`` (if set) or
      ``GOOGLE_GENAI_USE_VERTEXAI``.

  Returns:
    True if Vertex AI mode is enabled, False otherwise.
  """
  if vertexai is not None:
    return bool(vertexai)
  env_enterprise = os.getenv(ENTERPRISE_ENV_VAR)
  if env_enterprise is not None:
    return env_enterprise.strip().lower() in _TRUTHY_ENV_VALUES
  env_vertexai = os.getenv(VERTEXAI_ENV_VAR)
  return (
      env_vertexai is not None
      and env_vertexai.strip().lower() in _TRUTHY_ENV_VALUES
  )


def _validate_pool_limit(name: str, value: int, *, minimum: int = 1) -> int:
  """Validates a non-boolean integer connection pool limit."""
  if isinstance(value, bool) or not isinstance(value, int):
    raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
  if value < minimum:
    raise ValueError(f"{name} must be >= {minimum}, got {value}.")
  return value


def _build_async_http_options(
    max_connections: int | None = None,
    max_keepalive_connections: int | None = None,
) -> genai_types.HttpOptions | None:
  """Builds ``HttpOptions`` with ``httpx.Limits`` when any limit is set."""
  if max_connections is None and max_keepalive_connections is None:
    return None
  if max_connections is not None:
    _validate_pool_limit("max_connections", max_connections, minimum=1)
  if max_keepalive_connections is not None:
    _validate_pool_limit(
        "max_keepalive_connections", max_keepalive_connections, minimum=0
    )
  if (
      max_connections is not None
      and max_keepalive_connections is not None
      and max_keepalive_connections > max_connections
  ):
    raise ValueError(
        f"max_keepalive_connections ({max_keepalive_connections}) cannot exceed"
        f" max_connections ({max_connections})."
    )
  return genai_types.HttpOptions(
      async_client_args={
          "limits": httpx.Limits(
              max_connections=max_connections,
              max_keepalive_connections=max_keepalive_connections,
          )
      }
  )


def create_genai_client(
    gemini_api_key: str | None = None,
    *,
    vertexai: bool | None = None,
    project: str | None = None,
    location: str | None = None,
    allow_env_api_key: bool = True,
    max_connections: int | None = None,
    max_keepalive_connections: int | None = None,
) -> genai.Client:
  """Creates a ``google.genai.Client`` using either an API key or Vertex AI ADC.

  Blank or whitespace-only string values (such as ``--gemini_api_key ""`` from
  shell wrappers) are treated as unset. Vertex AI mode requires explicit opt-in
  via ``vertexai=True``, ``GOOGLE_GENAI_USE_ENTERPRISE=true`` (or ``1``), or
  ``GOOGLE_GENAI_USE_VERTEXAI=true`` (or ``1``); setting
  ``GOOGLE_CLOUD_PROJECT`` alone does not enable Vertex AI.

  In Vertex AI mode, ``project`` and ``location`` default to
  ``GOOGLE_CLOUD_PROJECT`` and ``GOOGLE_CLOUD_LOCATION`` when omitted, and any
  remaining defaults (such as inferring the project from Application Default
  Credentials and defaulting ``location`` to ``"global"``) are delegated to
  ``google.genai.Client``.

  Args:
    gemini_api_key: Explicit Gemini API key for the Gemini Developer API.
    vertexai: Explicit toggle for Vertex AI mode. When ``None``, reads
      ``GOOGLE_GENAI_USE_ENTERPRISE`` (taking precedence if set) or
      ``GOOGLE_GENAI_USE_VERTEXAI``.
    project: Optional Google Cloud project ID for Vertex AI mode. Falls back to
      ``GOOGLE_CLOUD_PROJECT``.
    location: Optional Google Cloud location for Vertex AI mode (e.g.,
      ``"global"`` or ``"us-central1"``). Falls back to
      ``GOOGLE_CLOUD_LOCATION``.
    allow_env_api_key: Whether to fall back to the ``GEMINI_API_KEY``
      environment variable when ``gemini_api_key`` is omitted in API-key mode.
    max_connections: Optional ``httpx.Limits.max_connections`` ceiling passed
      via ``HttpOptions.async_client_args``. Applies to ``google-genai``'s
      ``httpx`` async fallback client when ``aiohttp`` is not installed
      (when ``aiohttp`` is installed, ``google-genai`` already uses an unbounded
      connector and ignores ``limits``).
    max_keepalive_connections: Optional
      ``httpx.Limits.max_keepalive_connections`` limit passed alongside
      ``max_connections`` (must be ``>= 0`` and ``<= max_connections`` when both
      are set).

  Returns:
    An initialized ``google.genai.Client`` instance.

  Raises:
    ValueError: If Vertex AI mode is enabled alongside an API key, if
      ``project`` or ``location`` is explicitly passed without Vertex AI mode,
      or if API-key mode has no API key configured.
  """
  explicit_api_key = _clean_optional_str(gemini_api_key)
  explicit_project = _clean_optional_str(project)
  explicit_location = _clean_optional_str(location)
  http_options = _build_async_http_options(
      max_connections=max_connections,
      max_keepalive_connections=max_keepalive_connections,
  )

  if is_vertexai_enabled(vertexai):
    # Check both explicit and environment API keys because google-genai reads
    # GEMINI_API_KEY / GOOGLE_API_KEY itself and would otherwise bypass ADC
    # when GOOGLE_CLOUD_PROJECT is omitted.
    conflicting_api_key = (
        explicit_api_key
        or _clean_optional_str(os.getenv("GEMINI_API_KEY"))
        or _clean_optional_str(os.getenv("GOOGLE_API_KEY"))
    )
    if conflicting_api_key:
      raise ValueError(
          "Cannot combine a Gemini API key with Vertex AI ADC authentication."
          " Unset GEMINI_API_KEY/GOOGLE_API_KEY (and omit gemini_api_key) to"
          " use Vertex AI with ADC, or unset"
          f" {VERTEXAI_ENV_VAR}/{ENTERPRISE_ENV_VAR} (or pass vertexai=False)"
          " to use an API key."
      )

    resolved_project = explicit_project or _clean_optional_str(
        os.getenv(CLOUD_PROJECT_ENV_VAR)
    )
    resolved_location = explicit_location or _clean_optional_str(
        os.getenv(CLOUD_LOCATION_ENV_VAR)
    )
    client_kwargs: dict[str, Any] = {"vertexai": True}
    if resolved_project is not None:
      client_kwargs["project"] = resolved_project
    if resolved_location is not None:
      client_kwargs["location"] = resolved_location
    if http_options is not None:
      client_kwargs["http_options"] = http_options
    return genai.Client(**client_kwargs)

  if explicit_project is not None or explicit_location is not None:
    raise ValueError(
        "Vertex AI project and location require vertexai=True or"
        f" {VERTEXAI_ENV_VAR}=true."
    )

  api_key = explicit_api_key
  if not api_key and allow_env_api_key:
    api_key = _clean_optional_str(os.getenv("GEMINI_API_KEY"))
  if not api_key:
    if allow_env_api_key:
      raise ValueError(
          "Google API key not provided and GEMINI_API_KEY environment variable"
          " is not set. Set GEMINI_API_KEY (or pass gemini_api_key), or enable"
          " Vertex AI with Application Default Credentials by setting"
          f" {VERTEXAI_ENV_VAR}=true (along with {CLOUD_PROJECT_ENV_VAR} and"
          f" {CLOUD_LOCATION_ENV_VAR})."
      )
    raise ValueError(
        "Google API key not provided. Pass api_key, or enable Vertex AI with"
        f" Application Default Credentials by setting {VERTEXAI_ENV_VAR}=true"
        f" (along with {CLOUD_PROJECT_ENV_VAR} and {CLOUD_LOCATION_ENV_VAR})."
    )

  api_key_kwargs: dict[str, Any] = {"vertexai": False, "api_key": api_key}
  if http_options is not None:
    api_key_kwargs["http_options"] = http_options
  return genai.Client(**api_key_kwargs)


def _extract_non_thought_parts(candidate: Any) -> list[Any]:
  """Returns candidate content parts excluding internal thinking traces.

  Thinking models such as ``gemma-4-31b-it`` can return one or more parts with
  ``part.thought is True`` before the final answer part. Using strict identity
  comparison (``is not True``) avoids misclassifying ``None`` attributes or
  truthy test doubles as thought parts.

  Args:
    candidate: A single generation candidate from a ``google.genai`` response.

  Returns:
    Ordered list of non-thought content parts.
  """
  content = getattr(candidate, "content", None)
  parts = getattr(content, "parts", None) or []
  return [part for part in parts if getattr(part, "thought", None) is not True]


class GenaiModel(BaseModel):
  """A wrapper around the Google Generative AI API."""

  DEFAULT_STRICT_ARRAY_BOUNDS: bool = False
  DEFAULT_MAX_CONSTRAINED_ENUM_CHARS: int | None = MAX_CONSTRAINED_ENUM_CHARS

  def __init__(
      self,
      model_name: str | Any,
      gemini_api_key: str | None = None,
      safety_filters_on: bool = False,
      max_llm_retries: int | None = None,
      stats_log_file: str | None = None,
      max_stall_minutes: float = DEFAULT_MAX_STALL_MINUTES,
      strict_array_bounds: bool | None = None,
      max_constrained_enum_chars: int | None = MAX_CONSTRAINED_ENUM_CHARS,
      vertexai: bool | None = None,
      project: str | None = None,
      location: str | None = None,
      max_connections: int | None = None,
      max_keepalive_connections: int | None = None,
  ):
    """Initializes the GenaiModel.

    Args:
      model_name: The name of the model to use, or a fake client for testing.
      gemini_api_key: The Google Generative AI API key. If not provided, the
        GEMINI_API_KEY environment variable will be used unless Vertex AI mode
        is enabled.
      safety_filters_on: Whether to enable safety filters. Defaults to False.
      max_llm_retries: Override for maximum LLM retries.
      stats_log_file: Path to a file where exhausted retries will be logged.
      max_stall_minutes: Minutes of continuous infrastructure errors (429/503)
        without any successful call after which the model is declared stalled
        and `ModelStalledError` is raised. Infrastructure errors never consume
        the standard per-job retry budget.
      strict_array_bounds: Optional override for whether dynamic per-batch
        schemas should include `min_length`/`max_length` array bounds. Defaults
        to False on Gemini to avoid OpenFst bounded-array state explosion.
      max_constrained_enum_chars: Maximum combined character length of enum
        values in a per-batch constrained schema before falling back to an
        unconstrained schema (or None for no limit).
      vertexai: Optional toggle to use Vertex AI with Application Default
        Credentials instead of a Gemini API key. When None, reads
        ``GOOGLE_GENAI_USE_ENTERPRISE`` (if set) or
        ``GOOGLE_GENAI_USE_VERTEXAI`` (``"true"`` or ``"1"``).
      project: Optional Google Cloud project ID for Vertex AI mode. Falls back
        to ``GOOGLE_CLOUD_PROJECT`` (and then ADC when omitted).
      location: Optional Google Cloud location for Vertex AI mode (e.g.,
        ``"global"`` or ``"us-central1"``). Falls back to
        ``GOOGLE_CLOUD_LOCATION``.
      max_connections: Optional ``httpx`` async connection pool ceiling
        forwarded to ``create_genai_client``.
      max_keepalive_connections: Optional ``httpx`` async keep-alive pool limit
        forwarded to ``create_genai_client``.
    """
    super().__init__(
        strict_array_bounds=strict_array_bounds,
        max_constrained_enum_chars=max_constrained_enum_chars,
    )
    if not isinstance(model_name, str):
      self.client = model_name
      self.model = "fake-model"
      self._client_config: dict[str, Any] | None = None
      self._client_max_connections: int | None = None
    else:
      self._client_config = {
          "gemini_api_key": gemini_api_key,
          "vertexai": vertexai,
          "project": project,
          "location": location,
      }
      self.client = create_genai_client(
          **self._client_config,
          max_connections=max_connections,
          max_keepalive_connections=max_keepalive_connections,
      )
      self._client_max_connections = (
          max_connections
          if max_connections is not None
          else _DEFAULT_HTTPX_MAX_CONNECTIONS
      )
      self.model = model_name
    self.safety_settings = (
        [
            genai.types.SafetySetting(
                category=genai.types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                threshold=genai.types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
            ),
            genai.types.SafetySetting(
                category=genai.types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                threshold=genai.types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
            ),
            genai.types.SafetySetting(
                category=genai.types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                threshold=genai.types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
            ),
            genai.types.SafetySetting(
                category=genai.types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=genai.types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
            ),
        ]
        if safety_filters_on
        else [
            genai.types.SafetySetting(
                category=genai.types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                threshold=genai.types.HarmBlockThreshold.BLOCK_NONE,
            ),
            genai.types.SafetySetting(
                category=genai.types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                threshold=genai.types.HarmBlockThreshold.BLOCK_NONE,
            ),
            genai.types.SafetySetting(
                category=genai.types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                threshold=genai.types.HarmBlockThreshold.BLOCK_NONE,
            ),
            genai.types.SafetySetting(
                category=genai.types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=genai.types.HarmBlockThreshold.BLOCK_NONE,
            ),
        ]
    )
    # Event to signal a global pause for all workers, e.g., for quota limits or service availability.
    # It's set by default, meaning workers can proceed.
    self._global_pause_event = asyncio.Event()
    self._global_pause_event.set()

    self.max_llm_retries = (
        max_llm_retries if max_llm_retries is not None else MAX_LLM_RETRIES
    )
    self.stats_log_file = stats_log_file
    # Lock to ensure only one worker handles a global pause at a time.
    self._global_pause_lock = asyncio.Lock()
    self.total_wall_delay = 0.0

    # --- Service Availability Backoff ---
    # Global-pause delay for infrastructure errors: starts at 2 s, doubles on
    # each new pause, capped at 60 s; reset on success.
    self._initial_backoff_delay = INFRA_INITIAL_BACKOFF_SECONDS
    self._max_backoff_delay = INFRA_MAX_BACKOFF_SECONDS
    self._backoff_delay = self._initial_backoff_delay

    # --- Stall Detection ---
    self.max_stall_minutes = max_stall_minutes
    # Injectable monotonic clock so tests can simulate long stalls.
    self._clock: Callable[[], float] = time.monotonic
    # Clock time of the first infrastructure error since the last success.
    self._infra_streak_start: float | None = None
    self._infra_streak_503 = 0
    self._infra_streak_429 = 0
    self._stalled = False
    self._stall_message = ""

  async def generate_content(
      self,
      prompt: str,
      run_name: str,
      temperature: float = 0.0,
      system_prompt: str | None = None,
      response_mime_type: str | None = None,
      response_schema: dict[str, Any] | None = None,
      **kwargs,
  ) -> dict[str, Any]:
    """Calls the model with the given prompt by delegating to call_gemini."""
    return await self.call_gemini(
        prompt=prompt,
        run_name=run_name,
        temperature=temperature,
        system_prompt=system_prompt,
        response_mime_type=response_mime_type,
        response_schema=response_schema,
        **kwargs,
    )

  def _parse_duration(self, duration_str: str) -> int:
    """Parses a duration string (e.g., '18s') into seconds."""
    duration_proto = duration_pb2.Duration()
    json_format.Parse(f'"{duration_str}"', duration_proto)
    return duration_proto.seconds

  async def _handle_global_pause(self, delay: float | int):
    """Sleeps for a specified duration and then resumes all workers."""
    logging.debug(f"   Global pause for {delay} seconds...")
    start_time = time.time()
    await asyncio.sleep(delay)
    self.total_wall_delay += time.time() - start_time
    logging.debug("   Resuming all workers.")
    self._global_pause_event.set()

  async def _extract_error_details(
      self, e: Exception, log_prefix: str
  ) -> Tuple[bool, bool, float | None]:
    """Extracts error type and potential retry delay from an exception."""
    response = getattr(e, "response", None)
    realized_status = (
        getattr(response, "status_code", None)
        or getattr(response, "status", None)
        or getattr(e, "code", None)
        or getattr(e, "status_code", None)
    )
    err_str = str(e)
    is_quota_error = (
        (
            isinstance(e, google_genai_errors.ClientError)
            and (
                realized_status == 429
                or "RESOURCE_EXHAUSTED" in err_str
                or "Quota exceeded" in err_str
            )
        )
        or realized_status == 429
        or "RESOURCE_EXHAUSTED" in err_str
    )
    is_service_unavailable = (
        (
            isinstance(e, google_genai_errors.ServerError)
            and (realized_status == 503 or "UNAVAILABLE" in err_str)
        )
        or isinstance(e, google_exceptions.ServiceUnavailable)
        or realized_status == 503
    )

    server_delay: float | None = None
    if is_quota_error:
      try:
        error_details = getattr(e, "details", None)
        if not isinstance(error_details, dict) or not error_details:
          if response is not None and hasattr(response, "json"):
            raw_json = response.json()
            error_details = (
                await raw_json if inspect.isawaitable(raw_json) else raw_json
            )
        if isinstance(error_details, dict):
          for detail in error_details.get("error", {}).get("details", []):
            if (
                detail.get("@type")
                == "type.googleapis.com/google.rpc.RetryInfo"
            ):
              retry_delay_str = detail.get("retryDelay", "60s")
              server_delay = self._parse_duration(retry_delay_str) + 1
              break
            else:
              logging.debug(
                  f"{log_prefix} Error detail did not contain retry info, using"
                  f" default. Detail: {detail}"
              )
      except (ValueError, AttributeError, TypeError, IndexError) as parse_err:
        logging.debug(
            f"{log_prefix} Error parsing retry info. Did Gemini Response"
            f" structure change? Error: {parse_err}"
        )

    return is_quota_error, is_service_unavailable, server_delay

  def _next_infra_backoff(self) -> float:
    """Returns the next infra pause delay and doubles the base delay.

    Returns:
      The delay in seconds for the global pause about to be initiated.
    """
    delay = self._backoff_delay
    self._backoff_delay = min(self._backoff_delay * 2, self._max_backoff_delay)
    return delay

  def _record_infra_error(self, is_quota_error: bool) -> None:
    """Tracks the current infra-error streak and detects a stall.

    The streak starts at the first infrastructure error since the last
    successful call. If it has lasted at least `max_stall_minutes`, the model
    is marked stalled (logged loudly at ERROR) and paused workers are woken
    so they can exit.

    Args:
      is_quota_error: True for a 429 (quota) error, False for a 503.
    """
    now = self._clock()
    if self._infra_streak_start is None:
      self._infra_streak_start = now
    if is_quota_error:
      self._infra_streak_429 += 1
    else:
      self._infra_streak_503 += 1

    if self._stalled:
      return
    elapsed = now - self._infra_streak_start
    if elapsed < self.max_stall_minutes * 60:
      return

    self._stalled = True
    self._stall_message = (
        f"Model '{self.model}' stalled: no successful call for"
        f" {elapsed / 60:.1f} minutes (limit {self.max_stall_minutes:g} min)"
        f" while receiving {self._infra_streak_503} x 503 and"
        f" {self._infra_streak_429} x 429 errors. Aborting the run instead of"
        " silently degrading results."
    )
    logging.error("!" * 80)
    run_health.error(
        "model_stalled",
        f"MODEL STALLED: {self._stall_message}",
        detail=self._stall_message,
    )
    logging.error("!" * 80)
    # Wake any workers blocked on a global pause so they can exit promptly.
    self._global_pause_event.set()

  def _reset_infra_streak(self) -> None:
    """Resets infra backoff and the stall streak after a successful call."""
    self._backoff_delay = self._initial_backoff_delay
    self._infra_streak_start = None
    self._infra_streak_503 = 0
    self._infra_streak_429 = 0

  def raise_if_stalled(self) -> None:
    """Raises `ModelStalledError` if this model instance has stalled.

    Raises:
      ModelStalledError: If a stall was detected on this model instance. The
        stalled state is sticky for the lifetime of the instance.
    """
    if self._stalled:
      raise ModelStalledError(self._stall_message)

  def _exit_worker_for_stall(self, stop_event: asyncio.Event) -> None:
    """Stops a worker pool after a stall.

    The first worker of a pool to observe the stall sets the pool's
    `stop_event` and raises, so exactly one `ModelStalledError` surfaces from
    `asyncio.gather(*workers)`; the remaining workers exit quietly.

    Args:
      stop_event: The worker pool's stop event.

    Raises:
      ModelStalledError: If this is the first worker in the pool to stop.
    """
    if not stop_event.is_set():
      stop_event.set()
      raise ModelStalledError(self._stall_message)

  async def _handle_infrastructure_error(
      self,
      e: Exception,
      is_quota_error: bool,
      is_service_unavailable: bool,
      server_delay: float | None,
      log_prefix: str,
  ):
    """Triggers a global pause for infrastructure-level errors.

    Only the first worker to hit an infra error while no pause is in effect
    initiates a pause, so the exponential backoff advances once per pause
    rather than once per concurrent failing request.

    Args:
      e: The exception raised by the API call.
      is_quota_error: Whether the error is a 429 quota error.
      is_service_unavailable: Whether the error is a 503 error.
      server_delay: Server-provided RetryInfo delay (seconds) for 429s; when
        present it is honored instead of the exponential backoff.
      log_prefix: Prefix for log messages.
    """
    async with self._global_pause_lock:
      # Event is set by default, so this means a pause is not yet in effect.
      if self._global_pause_event.is_set():
        if server_delay is not None:
          delay = server_delay
        else:
          delay = self._next_infra_backoff()
        self._global_pause_event.clear()
        reason = "Quota limit hit" if is_quota_error else "Service unavailable"
        streak_min = 0.0
        if self._infra_streak_start is not None:
          streak_min = (self._clock() - self._infra_streak_start) / 60
        logging.warning(
            f"{log_prefix} {reason}. Initiating global pause for {delay:.1f}s"
            f" (no success for {streak_min:.1f} of"
            f" {self.max_stall_minutes:g} min; streak:"
            f" {self._infra_streak_503} x 503, {self._infra_streak_429} x 429)."
        )
        asyncio.create_task(self._handle_global_pause(delay))

  def _record_failed_try(
      self,
      e: Exception,
      attempt: int,
      resp: dict[str, Any] | None,
      prompt: str | None,
      failed_tries: list[dict[str, Any]],
  ):
    """Records details of a failed attempt for later debugging."""
    failed_tries.append({
        "attempt_index": attempt,
        "error_message": str(e),
        "raw_response": resp.get("text", "") if resp else "",
        "prompt": prompt,
    })

  async def _handle_api_error(
      self,
      e: Exception,
      job: Job,
      attempt: int,
      temperature: float,
      log_prefix: str,
      failed_tries: list[dict[str, Any]],
      results_list: list,
      resp: dict[str, Any] | None,
  ) -> Tuple[int, float]:
    """Handles exceptions occurring during API calls."""
    stats = job["stats"]
    job_id = job.get("job_id")
    opinion = job.get("opinion")
    topic = job.get("topic")
    chunk = job.get("chunk")
    response_schema = job.get("response_schema")
    combined_tokens = stats.get("combined_tokens")
    prompt = job.get("prompt")
    retry_attempts = job.get("retry_attempts")

    is_quota_error, is_service_unavailable, server_delay = (
        await self._extract_error_details(e, log_prefix)
    )

    if is_quota_error:
      stats["429_errors"] = stats.get("429_errors", 0) + 1
    if is_service_unavailable:
      stats["503_errors"] = stats.get("503_errors", 0) + 1

    # Infrastructure Errors: global pause; never consume a standard attempt.
    # Tolerance is bounded by wall-clock time (max_stall_minutes) instead.
    if is_quota_error or is_service_unavailable:
      job["infra_retries"] = job.get("infra_retries", 0) + 1
      self._record_infra_error(is_quota_error)
      if self._stalled:
        return attempt, temperature
      await self._handle_infrastructure_error(
          e, is_quota_error, is_service_unavailable, server_delay, log_prefix
      )
      return attempt, temperature

    # --- Job Error Handling (Generic/Parse/Safety) ---
    error_parts = [f"{log_prefix} ❌"]
    if opinion:
      opinion_str = getattr(opinion, "name", str(opinion))
      error_parts.append(f"Error on opinion '{opinion_str[:150]}'")
    elif topic:
      topic_str = getattr(topic, "name", str(topic))
      error_parts.append(f"Error on topic '{topic_str[:150]}'")
    elif chunk:
      chunk_str = getattr(chunk, "name", str(chunk))
      error_parts.append(f"Error on chunk '{chunk_str[:150]}'")
    elif response_schema == custom_types.EvaluationResult:
      error_parts.append(f"Error on evaluation result for job {job_id}")

    if combined_tokens is not None:
      error_parts.append(f"input_token: {combined_tokens}")

    stack = repr(e)
    error_parts.append(f"attempt {attempt + 1}: {stack[:150]}")
    error_msg = ", ".join(error_parts)
    logging.debug(error_msg)

    if "Model response failed Pydantic validation" in stack and resp:
      logging.debug(f"Raw response: \n{resp}")

    # Increment the non-quota failure count in the stats object
    stats["non_quota_failures"] += 1
    if resp and "total_token_count" in resp:
      stats["total_token_used"] = resp.get("total_token_count")
      stats["prompt_token_count"] = resp.get("prompt_token_count")
      stats["candidates_token_count"] = resp.get("candidates_token_count")

    self._record_failed_try(e, attempt, resp, prompt, failed_tries)

    attempt += 1
    temperature += 0.02

    if attempt < retry_attempts:
      # Job errors (parsing, safety, etc.) should retry ASAP.
      # We use a very small delay instead of random jitter to maximize throughput.
      retry_delay = 0.1
      logging.debug(f"   Job error. Retrying in {retry_delay:.2f} seconds...")
      await asyncio.sleep(retry_delay)
    else:
      log_identifier = ""
      if opinion:
        opinion_str = getattr(opinion, "name", str(opinion))
        log_identifier = f"opinion '{opinion_str[:20]}'"
      elif topic:
        topic_str = getattr(topic, "name", str(topic))
        log_identifier = f"topic '{topic_str[:20]}'"
      elif chunk:
        chunk_str = getattr(chunk, "name", str(chunk))
        log_identifier = f"chunk '{chunk_str[:20]}'"
      elif response_schema == custom_types.EvaluationResult:
        log_identifier = f"evaluation result for job {job_id}"
      else:
        log_identifier = f"job {job_id}"

      failure_msg = (
          f"Failed to process {log_identifier} after {retry_attempts} attempts."
      )
      logging.error(failure_msg)

      if self.stats_log_file:
        try:
          with open(self.stats_log_file, "a") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {failure_msg}\n")
        except Exception as io_err:
          logging.error(f"Failed to write to stats log file: {io_err}")

      # Mark this job as a complete failure in the stats
      stats["is_complete_failure"] = True

      # Append a failure result so that process_prompts_concurrently doesn't drop this job
      failed_result_data = {
          "result": {"error": f"Failed after {retry_attempts} attempts"},
          "propositions": [],
          "allocations": job.get("allocations"),
          "total_token_used": 0,
          "prompt_token_count": 0,
          "candidates_token_count": 0,
          "tool_use_prompt_token_count": 0,
          "thoughts_token_count": 0,
          "failed_tries": pd.DataFrame(failed_tries),
      }
      results_list.append({**job, **failed_result_data})

    return attempt, temperature

  async def _api_worker_with_retry(
      self,
      worker_id: int,
      queue: asyncio.Queue,
      results_list: list,
      stats_list: list,
      stop_event: asyncio.Event,
      response_parser: Callable[[str, dict[str, Any]], Any],
      max_concurrent_calls: int | None = None,
      pbar: Any = None,
  ):
    """Consumes jobs from the queue, calls the Gemini API with retry logic,
    and appends results to shared lists.

    Raises:
      ModelStalledError: If the model stalls (see `max_stall_minutes`). Only
        the first worker of a pool to observe the stall raises; the others
        exit quietly.
    """
    # Stagger the initial start of workers to prevent a thundering herd.
    initial_jitter = random.uniform(0, 1)
    await asyncio.sleep(initial_jitter)

    while not stop_event.is_set():
      if self._stalled:
        self._exit_worker_for_stall(stop_event)
        break
      try:
        # Use a timeout to periodically check the stop_event
        job: Job = await asyncio.wait_for(queue.get(), timeout=1.0)
      except asyncio.TimeoutError:
        continue  # No job in queue, check stop_event and loop again

      # The 'None' sentinel means the producer is done
      if job is None:
        break

      job_id = job.get("job_id")
      opinion_num = job.get("opinion_num")
      chunk = job.get("chunk")
      topic = job.get("topic")
      prompt = job.get("prompt")
      opinion = job.get("opinion")
      allocations = job.get("allocations")
      stats = job["stats"]
      combined_tokens = stats.get("combined_tokens")
      retry_attempts = job.get("retry_attempts")
      if retry_attempts is None:
        retry_attempts = self.max_llm_retries
        job["retry_attempts"] = retry_attempts
      system_prompt = job.get("system_prompt")
      response_mime_type = job.get("response_mime_type")
      response_schema = job.get("response_schema")
      thinking_level = job.get("thinking_level")
      temperature = job.get("temperature", 0.0)

      # Prepare logging prefix
      log_prefix_marker = job.get("log_prefix_marker")

      worker_part = f"Worker-{worker_id}"

      if opinion_num is not None:
        worker_part = f"O#{opinion_num} {worker_part}"

      if log_prefix_marker:
        marker_part = str(log_prefix_marker)
        log_prefix = f"[{worker_part} | {marker_part}]"
      else:
        log_prefix = f"[{worker_part}]"

      if opinion is not None:
        opinion_str = getattr(opinion, "name", str(opinion))
        log_body = f" Processing opinion '{opinion_str[:20]}'"
      elif topic is not None:
        topic_str = getattr(topic, "name", str(topic))
        log_body = f" Processing topic '{topic_str[:20]}'"
      elif chunk is not None:
        chunk_str = getattr(chunk, "name", str(chunk))
        log_body = f" Processing chunk '{chunk_str[:20]}'"
      elif response_schema == custom_types.EvaluationResult:
        log_body = f" Processing evaluation result for job {job_id}"
      else:
        log_body = f" Processing job {job_id}"

      # Initialize failure tracking stats
      stats["non_quota_failures"] = 0
      stats["is_complete_failure"] = False
      stats["api_calls_made"] = 0
      stats["is_success"] = False
      stats["429_errors"] = 0
      stats["503_errors"] = 0
      stats["delay_seconds"] = 0.0

      # This list tracks failures for this job, to be included in the final
      # results for debugging. It is not part of the retry logic itself.
      failed_tries = []
      # The main retry loop. This will continue until the job succeeds or is
      # stopped, at which point the loop will `break`.
      attempt = 0

      while attempt < retry_attempts:
        # Wait here if a global pause is in effect.
        start_wait = time.time()
        await self._global_pause_event.wait()
        stats["delay_seconds"] += time.time() - start_wait

        resp = None  # Initialize resp for this attempt
        if stop_event.is_set() or self._stalled:
          logging.debug(
              f"{log_prefix} {log_body} Stop event received, terminating."
          )
          break

        try:
          logging.debug(f"{log_prefix} {log_body} (Attempt {attempt + 1})")

          # Make the actual API call
          stats["api_calls_made"] += 1
          resp = await self.call_gemini(
              prompt=prompt,
              run_name=opinion,
              system_prompt=system_prompt,
              response_mime_type=response_mime_type,
              response_schema=response_schema,
              thinking_level=thinking_level,
              temperature=temperature,
              max_concurrent_calls=max_concurrent_calls,
          )

          if resp.get("error"):
            # Raise the error to be handled by the common exception block
            error = resp["error"]
            if isinstance(error, BaseException):
              raise error
            raise GenaiModelError(error)

          try:
            job["current_attempt"] = attempt
            result = response_parser(resp, job)
          except Exception as e:
            raise Exception(f"Response parsing failed: {e}")

          # --- Success Path ---
          result_data = {
              "result": result,
              "propositions": result,  # For backward compatibility
              "temperature": temperature,
              "allocations": allocations,
              "total_token_used": resp["total_token_count"],
              "prompt_token_count": resp["prompt_token_count"],
              "candidates_token_count": resp["candidates_token_count"],
              "tool_use_prompt_token_count": resp[
                  "tool_use_prompt_token_count"
              ],
              "thoughts_token_count": resp["thoughts_token_count"],
              "failed_tries": pd.DataFrame(failed_tries),
          }
          # Merge the original job data into the result
          result_data = {**job, **result_data}
          results_list.append(result_data)

          stats["total_token_used"] = resp["total_token_count"]
          stats["prompt_token_count"] = resp["prompt_token_count"]
          stats["candidates_token_count"] = resp["candidates_token_count"]
          stats["is_success"] = True
          stats_list.append(stats)

          # On success, reset the availability backoff and the stall streak.
          self._reset_infra_streak()

          logging.debug(f"{log_prefix} {log_body} ✅ Successfully processed.")

          # Add a delay after a successful call to respect rate limits.
          await asyncio.sleep(WAIT_BETWEEN_SUCCESSFUL_CALLS_SECONDS)

          # Break the retry loop on success
          break

        # Universal Error Handling
        except Exception as e:
          attempt, temperature = await self._handle_api_error(
              e,
              job,
              attempt,
              temperature,
              log_prefix,
              failed_tries,
              results_list,
              resp,
          )
          if self._stalled:
            break

      # Always append the stats object to the list, regardless of success.
      stats_list.append(stats)
      if pbar is not None:
        pbar.update(1)
      queue.task_done()

  def _ensure_async_pool_capacity(self, max_concurrent_calls: int) -> None:
    """Rebuilds the real client with a larger httpx pool when needed."""
    if (
        self._client_config is None
        or self._client_max_connections is None
        or max_concurrent_calls <= self._client_max_connections
    ):
      return
    new_max_connections = max_concurrent_calls * _HTTPX_POOL_HEADROOM_FACTOR
    new_keepalive = max_concurrent_calls
    self.client = create_genai_client(
        **self._client_config,
        max_connections=new_max_connections,
        max_keepalive_connections=new_keepalive,
    )
    self._client_max_connections = new_max_connections
    logging.debug(
        "Raised GenAI async httpx pool limit to max_connections=%d,"
        " max_keepalive_connections=%d for max_concurrent_calls=%d.",
        new_max_connections,
        new_keepalive,
        max_concurrent_calls,
    )

  def start_concurrent_workers(
      self,
      response_parser: Callable[[str, dict[str, Any]], Any],
      max_concurrent_calls: int | None = None,
      pbar: Any = None,
  ) -> Tuple[
      asyncio.Queue,
      list[asyncio.Task],
      list[dict],
      list[dict],
      asyncio.Event,
  ]:
    """Starts a pool of concurrent workers.

    Args:
        response_parser: A callable that parses the response from the LLM.
        max_concurrent_calls: The maximum number of concurrent API calls. Must
          be an integer >= 1; None uses MAX_CONCURRENT_CALLS.
        pbar: Optional progress bar updated as each job completes.

    Returns:
        A tuple containing:
        - queue: The queue to put jobs into.
        - workers: A list of worker tasks.
        - final_results: A list to hold the results.
        - final_stats: A list to hold the stats.
        - stop_event: An event to signal workers to stop.

    Raises:
        ModelStalledError: If this model instance has already stalled. Worker
          tasks also raise it (one per pool) if a stall occurs while running,
          so `await asyncio.gather(*workers)` surfaces the stall.
        TypeError: If `max_concurrent_calls` is not an integer.
        ValueError: If `max_concurrent_calls` is less than 1.
    """
    self.raise_if_stalled()
    max_concurrent_calls = base_model.resolve_max_concurrent_calls(
        max_concurrent_calls, MAX_CONCURRENT_CALLS
    )
    self._ensure_async_pool_capacity(max_concurrent_calls)
    queue: asyncio.Queue = asyncio.Queue()
    final_results: list[dict] = []
    final_stats: list[dict] = []
    stop_event = asyncio.Event()

    workers: list[asyncio.Task] = [
        asyncio.create_task(
            self._api_worker_with_retry(
                i,
                queue,
                final_results,
                final_stats,
                stop_event,
                response_parser,
                max_concurrent_calls,
                pbar,
            )
        )
        for i in range(max_concurrent_calls)
    ]
    return queue, workers, final_results, final_stats, stop_event

  async def process_prompts_concurrently(
      self,
      prompts: list[dict[str, Any]],
      response_parser: Callable[[str, dict[str, Any]], Any],
      max_concurrent_calls: int | None = None,
      retry_attempts: int | None = None,
      skip_log: bool = False,
  ) -> Tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """Orchestrates the process of generating prompts and processing them
    using a queue and concurrent workers.

    Args:
        prompts: A list of prompts to process.
        response_parser: A callable that parses the response from the LLM.
        max_concurrent_calls: The maximum number of concurrent API calls. Must
          be an integer >= 1; None uses MAX_CONCURRENT_CALLS.
        retry_attempts: The maximum number of times an LLM call should be
          retried.
        skip_log: If True, skip writing the summary block to the stats log file.

    Returns:
        A tuple containing:
        - llm_response: A DataFrame with the successful results.
        - llm_response_stats: A DataFrame with statistics for each job.
        - wall_delay: Total wall-clock delay during this execution.
        - duration: Total wall-clock duration of this execution.

    Raises:
        ModelStalledError: If this model instance has already stalled. Worker
          tasks also raise it (one per pool) if a stall occurs while running,
          so `await asyncio.gather(*workers)` surfaces the stall.
        TypeError: If `max_concurrent_calls` is not an integer.
        ValueError: If `max_concurrent_calls` is less than 1.
    """
    self.raise_if_stalled()
    max_concurrent_calls = base_model.resolve_max_concurrent_calls(
        max_concurrent_calls, MAX_CONCURRENT_CALLS
    )
    if retry_attempts is None:
      retry_attempts = self.max_llm_retries

    self.total_wall_delay = 0.0
    stage_start_time = time.time()

    pbar = tqdm.asyncio.tqdm(total=len(prompts), desc="Processing prompts")

    # Create and start the worker tasks
    (
        queue,
        workers,
        final_results,
        final_stats,
        stop_event,
    ) = self.start_concurrent_workers(
        response_parser, max_concurrent_calls, pbar
    )

    for i, prompt_data in enumerate(prompts):
      if stop_event.is_set():
        logging.info("Stopping generation process.")
        break

      job: Job = prompt_data.copy()
      job["job_id"] = i  # Add a unique identifier
      job["opinion_num"] = i + 1
      job["retry_attempts"] = retry_attempts
      job["thinking_level"] = THINKING_LEVEL

      # Ensure a stats object exists for every job
      if "stats" not in job or job["stats"] is None:
        job["stats"] = {}

      await queue.put(job)

    # --- Signal workers to stop once the queue is empty ---
    for _ in range(max_concurrent_calls):
      await queue.put(None)

    # --- Wait for all workers to finish their tasks ---
    try:
      await asyncio.gather(*workers)
    except ModelStalledError:
      # One worker surfaced the stall; cancel the rest and re-raise so the
      # caller crashes loudly instead of using partial/defaulted results.
      stop_event.set()
      for worker in workers:
        worker.cancel()
      await asyncio.gather(*workers, return_exceptions=True)
      raise
    except KeyboardInterrupt:
      logging.info("KeyboardInterrupt received. Stopping workers...")
      stop_event.set()
      # Wait for workers to finish gracefully
      await asyncio.gather(*workers, return_exceptions=True)
      logging.info("Workers stopped.")
    finally:
      pbar.close()

    # Defensive: never return results computed by a stalled model.
    self.raise_if_stalled()

    stage_duration = time.time() - stage_start_time
    wall_delay = self.total_wall_delay

    # --- Create final DataFrames from the aggregated results ---
    llm_response = pd.DataFrame(final_results)
    llm_response_stats = pd.DataFrame(final_stats)

    # Ensure responses are sorted in the same order as the prompts.
    llm_response = llm_response.sort_values(by="job_id").reset_index(drop=True)

    self._log_retry_summary(llm_response)

    if not skip_log and self.stats_log_file and final_stats:
      stage_name = (
          prompts[0].get("log_prefix_marker", "Unknown Stage")
          if prompts
          else "Unknown Stage"
      )
      self.log_stats_summary(
          final_stats, stage_name, wall_delay, stage_duration
      )

    return llm_response, llm_response_stats, wall_delay, stage_duration

  def _format_seconds(self, seconds: float) -> str:
    """Formats seconds into a string with minutes or hours if applicable."""
    if seconds >= 3600:
      return f"{seconds:.2f}s ({seconds / 3600:.2f} hrs)"
    if seconds >= 60:
      return f"{seconds:.2f}s ({seconds / 60:.2f} mins)"
    return f"{seconds:.2f}s"

  def log_stats_summary(
      self,
      final_stats: list[dict],
      stage_name: str,
      wall_delay: float,
      duration: float,
  ):
    """Logs a summary of the processing stats to the stats log file."""
    if not self.stats_log_file or not final_stats:
      return

    total_calls = len(final_stats)
    total_api_calls = sum(s.get("api_calls_made", 0) for s in final_stats)
    total_succeeded = sum(1 for s in final_stats if s.get("is_success", False))
    total_failed = total_calls - total_succeeded
    total_max_retries = sum(
        1 for s in final_stats if s.get("is_complete_failure", False)
    )
    total_503 = sum(s.get("503_errors", 0) for s in final_stats)
    total_429 = sum(s.get("429_errors", 0) for s in final_stats)
    total_delay = sum(s.get("delay_seconds", 0.0) for s in final_stats)

    jobs_with_delay = sum(
        1 for s in final_stats if s.get("delay_seconds", 0.0) > 0
    )

    summary_block = (
        f"\n{'=' * 50}\nSTAGE:"
        f" {stage_name}\n{'=' * 50}\nTotal"
        f" Jobs Processed:     {total_calls}\nTotal API Calls Made:    "
        f" {total_api_calls}\nTotal Succeeded:         "
        f" {total_succeeded}\nTotal Failed:            "
        f" {total_failed}\nReached Max Retries:      {total_max_retries}\nHit"
        f" 503 (Unavailable):    {total_503}\nHit 429 (Exhausted):     "
        f" {total_429}\nTotal Delay (seconds):    {total_delay:.2f}\n"
        f"Jobs with delay:          {jobs_with_delay}\n"
        f"Total delay (wall-clock): {self._format_seconds(wall_delay)}\n"
        f"Total stage duration:     {self._format_seconds(duration)}\n"
    )
    try:
      with open(self.stats_log_file, "a") as f:
        f.write(summary_block)
    except Exception as io_err:
      logging.error(f"Failed to write summary to stats log file: {io_err}")

  def _log_retry_summary(self, results_df: pd.DataFrame):
    """Logs a summary of how many retries each job required."""
    if "failed_tries" not in results_df.columns:
      return

    retry_counts = results_df["failed_tries"].apply(
        lambda df: len(df) if isinstance(df, pd.DataFrame) else 0
    )

    if retry_counts.sum() == 0:
      logging.info("All jobs succeeded on the first attempt.")
      return

    summary = retry_counts.value_counts().sort_index()
    logging.info("--- Job Retry Summary ---")
    for num_retries, count in summary.items():
      if num_retries == 0:
        logging.info(
            f"Jobs with 0 retries (succeeded on first attempt): {count}"
        )
      else:
        logging.info(f"Jobs with {num_retries} retries: {count}")
    logging.info("-----------------------")

  async def call_gemini(
      self,
      prompt: str,
      run_name: str,
      temperature: float = 0.0,
      system_prompt: str | None = None,
      response_mime_type: str | None = None,
      response_schema: dict[str, Any] | None = None,
      thinking_level: genai_types.ThinkingLevel | None = None,
      max_concurrent_calls: int | None = None,
  ) -> dict[str, Any] | None:
    """Calls the Gemini model with the given prompt.

    Args:
      prompt: The prompt to send to the model.
      run_name: The topic or opinion name for logging purposes.
      temperature: The temperature to use for the model.
      system_prompt: The system prompt to use for the model.
      response_mime_type: The response mime type to use for the model.
      response_schema: The response schema to use for the model.
      thinking_level: The thinking budget for the model's thinking process.
      max_concurrent_calls: Despite its name, this is passed to
        AutomaticFunctionCallingConfig.maximum_remote_calls (the limit on
        automatic function-calling round trips), not a concurrency limit.
        Must be an integer >= 1; None uses MAX_CONCURRENT_CALLS.

    Returns:
      A dictionary containing the model's response and token count,
      or None if an error occurred.

    Raises:
      TypeError: If `max_concurrent_calls` is not an integer.
      ValueError: If `max_concurrent_calls` is less than 1, or if `prompt` is
        empty.
    """
    # TODO: Decouple maximum_remote_calls from max_concurrent_calls; it limits
    # function-calling round trips, not concurrency.
    max_concurrent_calls = base_model.resolve_max_concurrent_calls(
        max_concurrent_calls, MAX_CONCURRENT_CALLS
    )
    if not prompt:
      raise ValueError("Prompt must be present to call Gemini.")

    if thinking_level:
      if "gemini-3" in self.model:
        thinking_config = genai.types.ThinkingConfig(
            thinking_level=thinking_level
        )
      else:
        thinking_budget_int = 0
        if thinking_level == genai_types.ThinkingLevel.HIGH:
          thinking_budget_int = 20000
        elif thinking_level == genai_types.ThinkingLevel.MEDIUM:
          thinking_budget_int = 10000
        elif thinking_level == genai_types.ThinkingLevel.LOW:
          thinking_budget_int = 5000
        elif thinking_level == genai_types.ThinkingLevel.MINIMAL:
          thinking_budget_int = 1000
        thinking_config = genai.types.ThinkingConfig(
            thinking_budget=thinking_budget_int
        )
    else:
      thinking_config = None

    if response_schema and not response_mime_type:
      response_mime_type = "application/json"

    try:
      response = await asyncio.wait_for(
          self.client.aio.models.generate_content(
              model=self.model,
              contents=prompt,
              config=genai.types.GenerateContentConfig(
                  system_instruction=system_prompt,
                  temperature=temperature,
                  safety_settings=self.safety_settings,
                  response_mime_type=response_mime_type,
                  response_schema=response_schema,
                  thinking_config=thinking_config,
                  automatic_function_calling=genai.types.AutomaticFunctionCallingConfig(
                      maximum_remote_calls=max_concurrent_calls
                  ),
              ),
          ),
          timeout=TIMEOUT_SECONDS,
      )
      if not response.candidates:
        logging.error(
            "The response from the API contained no candidates.\n"
            "This might be due to a problem with the prompt itself."
        )
        return {"error": response.prompt_feedback}

      candidate = response.candidates[0]
      non_thought_parts = _extract_non_thought_parts(candidate)

      function_call = next(
          (
              part.function_call
              for part in non_thought_parts
              if getattr(part, "function_call", None)
              and getattr(part.function_call, "name", None)
          ),
          None,
      )
      if function_call is not None:
        return {
            "function_name": function_call.name,
            "function_args": json_format.MessageToDict(function_call.args),
            "text": "",  # Ensure text field exists to avoid key errors
            "total_token_count": response.usage_metadata.total_token_count,
            "prompt_token_count": response.usage_metadata.prompt_token_count,
            "candidates_token_count": (
                response.usage_metadata.candidates_token_count
            ),
            "tool_use_prompt_token_count": (
                response.usage_metadata.tool_use_prompt_token_count
            ),
            "thoughts_token_count": (
                response.usage_metadata.thoughts_token_count
            ),
            "error": None,
        }

      if candidate.finish_reason and candidate.finish_reason.name != "STOP":
        logging.error(
            "The model stopped generating for a reason: '%s' for: %s",
            candidate.finish_reason.name,
            run_name,
        )
        logging.error(f"Safety Ratings: {candidate.safety_ratings}")
        return {
            "error": candidate.finish_reason.name,
            "finish_message": candidate.finish_message,
            "token_count": candidate.token_count,
        }

      response_text = "".join(
          part.text
          for part in non_thought_parts
          if isinstance(getattr(part, "text", None), str)
      )
      return {
          "text": response_text,
          "total_token_count": response.usage_metadata.total_token_count,
          "prompt_token_count": response.usage_metadata.prompt_token_count,
          "candidates_token_count": (
              response.usage_metadata.candidates_token_count
          ),
          "tool_use_prompt_token_count": (
              response.usage_metadata.tool_use_prompt_token_count
          ),
          "thoughts_token_count": response.usage_metadata.thoughts_token_count,
          "error": None,
      }
    except Exception as e:
      stack = repr(e)
      logging.error(
          "An unexpected error occurred during content generation: %s",
          stack[:100],
      )
      return {"error": e}

  def estimate_token_count_needed(
      self,
      prompt: str,
      run_name: str = "",
      temperature: float = 0.0,
  ) -> int:
    """Calculates or estimates the number of tokens needed for a given prompt.

    Args:
      prompt: The prompt to estimate the token count for.
      run_name: The name of the run for logging purposes.
      temperature: The temperature to use for the model.

    Returns:
      The number of tokens needed for the prompt.
    """
    token_count = self.client.models.count_tokens(
        model=self.model,
        contents=prompt,
    ).total_tokens
    logging.info(
        f"Token count for prompt of the run '{run_name}': {token_count}"
    )
    return token_count

  def _parse_batch_responses(
      self, batch_job: Any, num_expected_prompts: int
  ) -> list[dict[str, Any] | None]:
    """Parses the inlined responses from a completed batch job."""
    results = []
    if batch_job.dest and batch_job.dest.inlined_responses:
      for inline_response in batch_job.dest.inlined_responses:
        if inline_response.response and hasattr(
            inline_response.response, "text"
        ):
          results.append({"text": inline_response.response.text, "error": None})
        elif inline_response.error:
          results.append({"error": str(inline_response.error)})
        else:
          results.append({"error": "Unknown response format"})
    else:
      return [
          {"error": "No inline results found."}
          for _ in range(num_expected_prompts)
      ]

    if len(results) != num_expected_prompts:
      logging.warning("Mismatch between number of prompts and results.")

    return results
