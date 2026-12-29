# Copyright 2026 Google LLC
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

"""Factory for creating model instances."""

from collections.abc import Mapping
import logging
import os
import pathlib
import urllib.parse

from src.models import systemone
from src.models.base_model import BaseModel
from src.models.genai_model import GenaiModel
from src.models.openai_compatible_model import OpenAICompatibleModel

DECISION_ENDPOINT_SYSTEMONE = "systemone"
DEFAULT_LOCAL_OLLAMA_URL = "http://127.0.0.1:11434/v1"
_DEFAULT_DECISION_THRESHOLD = 0.5
# Keeps the default local Ollama model loaded between pipeline stages.
_OLLAMA_KEEP_ALIVE = "30m"


def normalize_ollama_v1_url(raw_host: str) -> str:
  """Normalizes an Ollama host or URL to an OpenAI-compatible ``/v1`` URL.

  Args:
    raw_host: Hostname, ``host:port``, or base URL for an Ollama server.

  Returns:
    Normalized OpenAI-compatible ``/v1`` endpoint URL.
  """
  value = raw_host.strip()
  if not value:
    return DEFAULT_LOCAL_OLLAMA_URL
  if "://" not in value:
    value = f"http://{value}"
  parsed = urllib.parse.urlsplit(value)
  netloc = parsed.netloc or parsed.path
  path = parsed.path if parsed.netloc else ""
  scheme = parsed.scheme or "http"
  if ":" not in netloc and scheme == "http":
    netloc = f"{netloc}:11434"
  clean_path = path.rstrip("/")
  if not clean_path.endswith("/v1"):
    clean_path = f"{clean_path}/v1"
  return urllib.parse.urlunsplit((scheme, netloc, clean_path, "", ""))


def is_ollama_model_tag(model_name: str | None) -> bool:
  """Returns True when ``model_name`` is an Ollama Gemma tag (e.g. ``gemma4:31b``).

  Ollama tags contain a colon (``:``), whereas Gemini API Gemma model IDs
  (e.g., ``gemma-4-31b-it``) do not and use the ``google_genai`` endpoint.

  Args:
    model_name: Model identifier string, or ``None``.

  Returns:
    ``True`` if ``model_name`` identifies a local/Ollama Gemma tag.
  """
  if not model_name:
    return False
  normalized = model_name.strip().lower()
  return normalized.startswith("gemma") and ":" in normalized


def resolve_ollama_endpoint_url(
    env: Mapping[str, str] | None = None,
    *,
    active_host_file: str | pathlib.Path | None = None,
) -> str:
  """Resolves the Ollama OpenAI-compatible ``/v1`` URL from env or host file.

  Resolution order:
  1. ``OLLAMA_HOST`` environment variable (if non-empty).
  2. ``active_host_file`` (opt-in; only read when explicitly provided and
     pointing to a readable, non-empty regular file).
  3. ``DEFAULT_LOCAL_OLLAMA_URL``.

  Args:
    env: Optional environment mapping to read ``OLLAMA_HOST`` from. When
      ``None``, reads via ``os.getenv``.
    active_host_file: Optional path to an active Ollama host file. Defaults to
      ``None`` (no file lookup).

  Returns:
    Normalized OpenAI-compatible Ollama endpoint URL.
  """
  ollama_host = (
      os.getenv("OLLAMA_HOST") if env is None else env.get("OLLAMA_HOST")
  )
  if ollama_host and ollama_host.strip():
    return normalize_ollama_v1_url(ollama_host)

  if active_host_file is not None:
    host_path = pathlib.Path(active_host_file)
    try:
      if host_path.is_file():
        active_ip = host_path.read_text(encoding="utf-8").strip()
        if active_ip:
          return normalize_ollama_v1_url(active_ip)
    except OSError:
      pass

  return DEFAULT_LOCAL_OLLAMA_URL


def resolve_model_endpoint(
    model_name: str,
    *,
    endpoint_type: str | None = None,
    endpoint_url: str | None = None,
    api_key: str | None = None,
    env: Mapping[str, str] | None = None,
    active_host_file: str | pathlib.Path | None = None,
) -> tuple[str, str | None, str | None]:
  """Resolves model endpoint configuration without mutating ``os.environ``.

  Explicit arguments take precedence over environment variables, which in turn
  take precedence over Ollama Gemma tag auto-detection.

  Args:
    model_name: Name of the model (e.g., ``'gemini-3.5-flash'``,
      ``'gemma4:31b'``).
    endpoint_type: Optional explicit endpoint type (``'google_genai'`` or
      ``'openai_api_compatible'``).
    endpoint_url: Optional explicit OpenAI-compatible base URL.
    api_key: Optional explicit API key for OpenAI-compatible endpoints.
    env: Optional environment mapping. When ``None``, reads via ``os.getenv``.
    active_host_file: Optional opt-in path to an active Ollama host file. When
      ``None`` (default), no file is read.

  Returns:
    Tuple ``(resolved_endpoint_type, resolved_endpoint_url, resolved_api_key)``.
  """
  get_env = os.getenv if env is None else env.get
  is_ollama = is_ollama_model_tag(model_name)

  resolved_type = endpoint_type
  if not resolved_type:
    resolved_type = get_env("MODEL_ENDPOINT_TYPE")
  if not resolved_type:
    resolved_type = "openai_api_compatible" if is_ollama else "google_genai"

  if resolved_type != "openai_api_compatible":
    return resolved_type, endpoint_url, api_key

  resolved_url = endpoint_url
  if not resolved_url:
    resolved_url = get_env("OPENAI_API_ENDPOINT_URL")
  if not resolved_url and is_ollama:
    resolved_url = resolve_ollama_endpoint_url(
        env=env, active_host_file=active_host_file
    )

  resolved_key = api_key
  if resolved_key is None:
    resolved_key = get_env("OPENAI_API_ENDPOINT_KEY")
  if resolved_key is None and is_ollama:
    resolved_key = "ollama"

  return resolved_type, resolved_url, resolved_key


def get_model(
    model_name: str,
    *,
    endpoint_type: str | None = None,
    endpoint_url: str | None = None,
    api_key: str | None = None,
    **kwargs,
) -> BaseModel:
  """Creates and returns a model instance.

  Supports explicit endpoint overrides so callers can mix Gemini API and
  OpenAI-compatible/Ollama models in the same process without mutating
  ``os.environ``. Ollama Gemma tags (containing ``:``, such as
  ``'gemma4:31b'``) automatically resolve to an OpenAI-compatible Ollama
  endpoint when ``endpoint_type`` and ``MODEL_ENDPOINT_TYPE`` are unset.

  Args:
      model_name: Name of the model (e.g., 'gemini-3.5-flash', 'gemma-4').
      endpoint_type: Optional explicit endpoint type override
        (``'google_genai'`` or ``'openai_api_compatible'``).
      endpoint_url: Optional explicit OpenAI-compatible endpoint URL override.
        Only supported when ``endpoint_type`` resolves to
        ``'openai_api_compatible'``.
      api_key: Optional explicit API key override for
        ``'openai_api_compatible'`` endpoints. Gemini API keys must be passed
        via ``gemini_api_key`` (forwarded in ``**kwargs``), not ``api_key``.
      **kwargs: Additional arguments to pass to the model constructor.

  Environment Variables:
      MODEL_ENDPOINT_TYPE: 'google_genai' or 'openai_api_compatible'. Defaults
        to 'google_genai' (or 'openai_api_compatible' for Ollama Gemma tags).
      GEMINI_API_KEY: API key for 'google_genai' when not using Vertex AI.
      GOOGLE_GENAI_USE_VERTEXAI: Set to 'true' or '1' to authenticate
        'google_genai' via Vertex AI and Application Default Credentials instead
        of an API key.
      GOOGLE_CLOUD_PROJECT: Optional GCP project ID for Vertex AI mode (defaults
        to ADC).
      GOOGLE_CLOUD_LOCATION: Optional GCP location for Vertex AI mode (e.g.,
        'global').
      OPENAI_API_ENDPOINT_URL: URL for OpenAI API compatible endpoint (required
        if type is 'openai_api_compatible' and not an Ollama Gemma tag).
      OPENAI_API_ENDPOINT_KEY: API key for OpenAI endpoint (optional).
      OLLAMA_HOST: Optional Ollama host/URL normalized to ``/v1``.

  Returns:
      An instance of a class inheriting from BaseModel.

  Raises:
      ValueError: If the resolved endpoint type is unknown, if ``endpoint_url``
        or ``api_key`` is provided for a ``'google_genai'`` endpoint, or if an
        ``openai_api_compatible`` endpoint has no URL configured.
  """
  resolved_type, resolved_url, resolved_key = resolve_model_endpoint(
      model_name=model_name,
      endpoint_type=endpoint_type,
      endpoint_url=endpoint_url,
      api_key=api_key,
  )

  if resolved_type == "google_genai":
    if endpoint_url is not None or api_key is not None:
      raise ValueError(
          "endpoint_url and api_key are only supported for"
          " 'openai_api_compatible' endpoints; pass gemini_api_key for"
          " 'google_genai' models or set"
          " endpoint_type='openai_api_compatible'."
      )
    logging.info(f"Creating GenaiModel with model: {model_name}")
    return GenaiModel(model_name=model_name, **kwargs)

  elif resolved_type == "openai_api_compatible":
    if not resolved_url:
      raise ValueError(
          "OPENAI_API_ENDPOINT_URL must be set when MODEL_ENDPOINT_TYPE is"
          " 'openai_api_compatible'."
      )

    logging.info(
        f"Creating OpenAICompatibleModel with model: {model_name},"
        f" endpoint: {resolved_url}"
    )
    return OpenAICompatibleModel(
        model_name=model_name,
        endpoint_url=resolved_url,
        api_key=resolved_key,
        **kwargs,
    )

  else:
    raise ValueError(f"Unknown MODEL_ENDPOINT_TYPE: {resolved_type}")


def get_decision_model() -> systemone.SystemOneClient | None:
  """Creates the System One client for judgment stages, if one is configured.

  Environment Variables:
      DECISION_ENDPOINT_TYPE: 'systemone' to send judgment stages to a System
        One decision model. Unset keeps them on the generative model.
      DECISION_MODEL: Model name, e.g. 'clef'. Required when
        DECISION_ENDPOINT_TYPE is 'systemone'.
      DECISION_MODEL_HOST: Host, base URL, or full endpoint URL (optional;
        see systemone.endpoint_url). Unset means a local Ollama server.
      DECISION_MODEL_API_KEY: Bearer key for hosted endpoints (optional).
      DECISION_MODEL_KEEP_ALIVE: How long Ollama keeps the model loaded, sent
        as keep_alive (optional). Defaults to 30m for the default local Ollama
        server. With DECISION_MODEL_HOST set it is sent only when given,
        because other servers reject the field.
      DECISION_MAX_QUESTIONS: Most questions per request (optional, default
        64, Ollama's limit).
      DECISION_MAX_CONCURRENT: Maximum requests in flight (optional, default
        1, since a local runner has one slot).

  Returns:
      A SystemOneClient, or None when DECISION_ENDPOINT_TYPE is unset.

  Raises:
      SystemOneError: If DECISION_ENDPOINT_TYPE is unknown, DECISION_MODEL is
        missing, DECISION_MODEL_HOST is not a valid host, or a numeric
        setting is not a positive integer.
  """
  endpoint_type = os.getenv("DECISION_ENDPOINT_TYPE")
  if not endpoint_type:
    return None
  if endpoint_type != DECISION_ENDPOINT_SYSTEMONE:
    raise systemone.SystemOneError(
        systemone.FailureKind.CONFIG,
        f"Unknown DECISION_ENDPOINT_TYPE: {endpoint_type}",
    )
  model = os.getenv("DECISION_MODEL")
  if not model:
    raise systemone.SystemOneError(
        systemone.FailureKind.CONFIG,
        "DECISION_MODEL must be set when DECISION_ENDPOINT_TYPE is"
        f" '{DECISION_ENDPOINT_SYSTEMONE}'.",
    )
  host = os.getenv("DECISION_MODEL_HOST")
  endpoint = (
      systemone.endpoint_url(host)
      if host and host.strip()
      else systemone.DEFAULT_ENDPOINT
  )
  api_key = os.getenv("DECISION_MODEL_API_KEY") or None
  keep_alive = os.getenv("DECISION_MODEL_KEEP_ALIVE") or (
      None if host and host.strip() else _OLLAMA_KEEP_ALIVE
  )
  logging.info(
      f"Creating SystemOneClient with model: {model}, endpoint: {endpoint}"
  )
  return systemone.SystemOneClient(
      model=model,
      endpoint=endpoint,
      api_key=api_key,
      keep_alive=keep_alive,
      max_questions=_positive_int_env(
          "DECISION_MAX_QUESTIONS", systemone.MAX_QUESTIONS
      ),
      max_concurrent=_positive_int_env("DECISION_MAX_CONCURRENT", 1),
  )


def _positive_int_env(name: str, default: int) -> int:
  """Reads a positive integer setting from the environment.

  Args:
    name: Environment variable name.
    default: Value used when the variable is unset or empty.

  Returns:
    The parsed value, or default.

  Raises:
    SystemOneError: If the value is not an integer or is below 1.
  """
  raw = os.getenv(name)
  if not raw:
    return default
  try:
    value = int(raw)
  except ValueError as exc:
    raise systemone.SystemOneError(
        systemone.FailureKind.CONFIG,
        f"{name} must be an integer, got {raw!r}.",
    ) from exc
  if value < 1:
    raise systemone.SystemOneError(
        systemone.FailureKind.CONFIG, f"{name} must be >= 1, got {value}."
    )
  return value


def get_decision_threshold() -> float:
  """Returns the probability cutoff for System One labels and equivalence.

  Environment Variables:
      DECISION_THRESHOLD: Cutoff in [0, 1] (optional, default 0.5).

  Raises:
      SystemOneError: If DECISION_THRESHOLD is not a float in [0, 1].
  """
  raw = os.getenv("DECISION_THRESHOLD")
  if not raw:
    return _DEFAULT_DECISION_THRESHOLD
  try:
    value = float(raw)
  except ValueError as exc:
    raise systemone.SystemOneError(
        systemone.FailureKind.CONFIG,
        f"DECISION_THRESHOLD must be a float, got {raw!r}.",
    ) from exc
  if not 0.0 <= value <= 1.0:
    raise systemone.SystemOneError(
        systemone.FailureKind.CONFIG,
        f"DECISION_THRESHOLD must be between 0 and 1, got {value}.",
    )
  return value
