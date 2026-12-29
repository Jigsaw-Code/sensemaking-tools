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

"""Semantic embeddings clients and cosine vector helpers for evaluations."""

import abc
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from concurrent import futures
import logging
import operator
import pathlib
import sqlite3
import threading
import time
from typing import Any

from google.genai import types as genai_types
import numpy as np
from sklearn.metrics import pairwise as sklearn_pairwise

from src.models import base_model
from src.models import genai_model

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-2"
DEFAULT_TASK_TYPE = "CLUSTERING"
DEFAULT_MAX_CONCURRENT_CALLS = 10
DEFAULT_MAX_RETRIES = 5
DEFAULT_INITIAL_RETRY_DELAY_SECONDS = 2.0
MAX_RETRY_DELAY_SECONDS = 60.0

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 503})
_RETRYABLE_ERROR_MARKERS: tuple[str, ...] = (
    "429",
    "503",
    "resource_exhausted",
    "quota",
    "unavailable",
    "timeout",
    "connection",
)


def _normalize_text(text: str) -> str:
  """Strips surrounding whitespace and validates that text is non-empty."""
  if not isinstance(text, str):
    raise TypeError(f"Expected text to be str, got {type(text).__name__}.")
  clean_text = text.strip()
  if not clean_text:
    raise ValueError("Text to embed must be non-empty.")
  return clean_text


def _validate_positive_int(value: int, name: str) -> int:
  """Validates that a parameter is a non-bool integer >= 1."""
  if isinstance(value, bool):
    raise TypeError(f"{name} must be an integer, got bool.")
  try:
    int_value = operator.index(value)
  except TypeError as exc:
    raise TypeError(
        f"{name} must be an integer, got {type(value).__name__}."
    ) from exc
  if int_value < 1:
    raise ValueError(f"{name} must be >= 1, got {int_value}.")
  return int_value


def _is_retryable_error(exc: Exception) -> bool:
  """Returns True when an embedding API exception looks transient."""
  if isinstance(exc, (TimeoutError, ConnectionError)):
    return True
  response = getattr(exc, "response", None)
  status_code = (
      getattr(response, "status_code", None)
      or getattr(response, "status", None)
      or getattr(exc, "code", None)
      or getattr(exc, "status_code", None)
  )
  if status_code in _RETRYABLE_STATUS_CODES:
    return True
  lowered = str(exc).lower()
  return any(marker in lowered for marker in _RETRYABLE_ERROR_MARKERS)


def l2_normalize(vector: np.ndarray) -> np.ndarray:
  """Returns a float32 L2-normalized copy of a 1D vector.

  Zero-norm vectors return a float32 zero vector of the same shape without NaN.

  Args:
    vector: One-dimensional numeric vector.

  Returns:
    Float32 unit vector (or zero vector when input norm is 0).

  Raises:
    ValueError: If `vector` is not 1D or is empty.
  """
  arr = np.asarray(vector, dtype=np.float64)
  if arr.ndim != 1 or arr.size == 0:
    raise ValueError(f"Expected a non-empty 1D vector, got shape {arr.shape}.")
  norm = float(np.linalg.norm(arr))
  if norm == 0.0:
    return np.zeros(arr.shape, dtype=np.float32)
  return (arr / norm).astype(np.float32)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
  """Computes cosine similarity in [-1.0, 1.0] between two 1D vectors.

  Delegates to `sklearn.metrics.pairwise.cosine_similarity`, returning 0.0 when
  either vector has zero norm.

  Args:
    vec_a: First 1D numeric vector.
    vec_b: Second 1D numeric vector of matching shape.

  Returns:
    Cosine similarity clipped to [-1.0, 1.0].

  Raises:
    ValueError: If inputs are not non-empty 1D vectors of equal length.
  """
  arr_a = np.asarray(vec_a, dtype=np.float64)
  arr_b = np.asarray(vec_b, dtype=np.float64)
  if arr_a.ndim != 1 or arr_a.size == 0:
    raise ValueError(
        f"Expected vec_a to be a non-empty 1D vector, got shape {arr_a.shape}."
    )
  if arr_b.ndim != 1 or arr_b.size == 0:
    raise ValueError(
        f"Expected vec_b to be a non-empty 1D vector, got shape {arr_b.shape}."
    )
  similarity = float(
      sklearn_pairwise.cosine_similarity(
          arr_a.reshape(1, -1), arr_b.reshape(1, -1)
      )[0, 0]
  )
  return max(-1.0, min(1.0, similarity))


def cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
  """Computes cosine distance (1 - cosine_similarity) in [0.0, 2.0]."""
  return 1.0 - cosine_similarity(vec_a, vec_b)


class EmbeddingsClient(abc.ABC):
  """Abstract interface for semantic text embedding clients."""

  @abc.abstractmethod
  def embed_text(self, text: str) -> np.ndarray:
    """Computes and returns the embedding vector for a single text string."""

  def embed_texts(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
    """Embeds a sequence of texts, deduplicating after whitespace normalization.

    Args:
      texts: Sequence of non-empty text strings to embed.

    Returns:
      Dictionary mapping each original input string to its embedding vector.
    """
    normalized_pairs = [(raw, _normalize_text(raw)) for raw in texts]
    unique_clean = list(dict.fromkeys(clean for _, clean in normalized_pairs))
    vectors_by_clean = {
        clean_text: self.embed_text(clean_text) for clean_text in unique_clean
    }
    return {raw: vectors_by_clean[clean] for raw, clean in normalized_pairs}


class GenaiEmbeddingsClient(EmbeddingsClient):
  """Google GenAI embeddings client with bounded concurrency and SQLite cache.

  Always sends strictly one text per `embed_content` call (`contents=[text]`)
  to prevent multi-text pooling behavior in `gemini-embedding-2`, retries
  transient errors with capped exponential backoff, and fails loudly without
  silent model fallbacks or zero-vector substitution.
  """

  def __init__(
      self,
      *,
      api_key: str | None = None,
      vertexai: bool | None = None,
      project: str | None = None,
      location: str | None = None,
      model_name: str = DEFAULT_EMBEDDING_MODEL,
      task_type: str = DEFAULT_TASK_TYPE,
      cache_path: str | pathlib.Path | None = None,
      max_concurrent_calls: int = DEFAULT_MAX_CONCURRENT_CALLS,
      max_retries: int = DEFAULT_MAX_RETRIES,
      initial_retry_delay_seconds: float = DEFAULT_INITIAL_RETRY_DELAY_SECONDS,
      genai_client: Any = None,
      sleep_fn: Callable[[float], None] = time.sleep,
  ) -> None:
    """Initializes the GenAI embeddings client.

    Args:
      api_key: Google GenAI API key. Required when `genai_client` is None and
        Vertex AI mode is not enabled.
      vertexai: Optional toggle to use Vertex AI with Application Default
        Credentials instead of an API key. When None, reads
        `GOOGLE_GENAI_USE_VERTEXAI` (`"true"` or `"1"`).
      project: Optional Google Cloud project ID for Vertex AI mode. Falls back
        to `GOOGLE_CLOUD_PROJECT` (and then ADC when omitted).
      location: Optional Google Cloud location for Vertex AI mode (e.g.,
        `"global"` or `"us-central1"`). Falls back to `GOOGLE_CLOUD_LOCATION`.
      model_name: Embedding model identifier.
      task_type: GenAI embedding task type (e.g., `"CLUSTERING"`).
      cache_path: Optional path to a SQLite database for persistent caching.
        When None, only an in-memory cache is used and no files are created.
      max_concurrent_calls: Maximum concurrent single-text API requests.
      max_retries: Maximum attempts per text on transient errors.
      initial_retry_delay_seconds: Initial exponential backoff delay in seconds.
      genai_client: Optional pre-built GenAI client (primarily for testing).
      sleep_fn: Injectable sleep function for backoff delays.

    Raises:
      ValueError: If authentication is missing or conflicting when
        `genai_client` is None, or if configuration parameters are invalid.
      TypeError: If numeric configuration parameters have invalid types.
    """
    if not model_name or not model_name.strip():
      raise ValueError("model_name must be a non-empty string.")
    if not task_type or not task_type.strip():
      raise ValueError("task_type must be a non-empty string.")
    if initial_retry_delay_seconds < 0.0:
      raise ValueError(
          "initial_retry_delay_seconds must be >= 0.0, got"
          f" {initial_retry_delay_seconds}."
      )

    self._model_name = model_name.strip()
    self._task_type = task_type.strip()
    self._max_concurrent_calls = base_model.validate_max_concurrent_calls(
        max_concurrent_calls
    )
    self._max_retries = _validate_positive_int(max_retries, "max_retries")
    self._initial_retry_delay_seconds = initial_retry_delay_seconds
    self._sleep_fn = sleep_fn

    if genai_client is not None:
      self._client = genai_client
    else:
      self._client = genai_model.create_genai_client(
          gemini_api_key=api_key,
          vertexai=vertexai,
          project=project,
          location=location,
          allow_env_api_key=False,
      )

    self._cache_lock = threading.Lock()
    self._memory_cache: dict[str, np.ndarray] = {}
    self._cache_path: pathlib.Path | None = (
        pathlib.Path(cache_path) if cache_path is not None else None
    )
    self._conn: sqlite3.Connection | None = None

    if self._cache_path is not None:
      self._init_sqlite_cache(self._cache_path)

  def _init_sqlite_cache(self, path: pathlib.Path) -> None:
    """Opens and initializes the opt-in SQLite embedding cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0, check_same_thread=False)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS embeddings ("
        "cache_key TEXT PRIMARY KEY, "
        "dim INTEGER NOT NULL, "
        "vector BLOB NOT NULL)"
    )
    conn.commit()
    self._conn = conn

  def close(self) -> None:
    """Closes the underlying SQLite cache connection if open."""
    with self._cache_lock:
      if self._conn is not None:
        self._conn.close()
        self._conn = None

  def __enter__(self) -> "GenaiEmbeddingsClient":
    return self

  def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
    del exc_type, exc_val, exc_tb
    self.close()

  def _make_cache_key(self, clean_text: str) -> str:
    """Builds the cache key scoped to model name, task type, and text."""
    return f"{self._model_name}:{self._task_type}:{clean_text}"

  def _cache_get(self, cache_key: str) -> np.ndarray | None:
    """Looks up an embedding in memory and optional SQLite cache."""
    with self._cache_lock:
      cached = self._memory_cache.get(cache_key)
      if cached is not None:
        return cached.copy()
      if self._conn is None:
        return None
      row = self._conn.execute(
          "SELECT dim, vector FROM embeddings WHERE cache_key = ?",
          (cache_key,),
      ).fetchone()
      if row is None:
        return None
      dim, blob = row
      vector = np.frombuffer(blob, dtype=np.float32).copy()
      if vector.size != dim:
        raise RuntimeError(
            f"Corrupted SQLite cache entry for key {cache_key!r}: expected dim"
            f" {dim}, got {vector.size}."
        )
      self._memory_cache[cache_key] = vector
      return vector.copy()

  def _cache_put(self, cache_key: str, vector: np.ndarray) -> None:
    """Stores an embedding in memory and persists to SQLite when enabled."""
    arr = np.asarray(vector, dtype=np.float32)
    with self._cache_lock:
      self._memory_cache[cache_key] = arr.copy()
      if self._conn is not None:
        self._conn.execute(
            "INSERT OR REPLACE INTO embeddings (cache_key, dim, vector)"
            " VALUES (?, ?, ?)",
            (cache_key, arr.size, arr.tobytes()),
        )
        self._conn.commit()

  def _extract_single_embedding(self, response: Any) -> np.ndarray:
    """Validates and extracts the single float32 embedding from an API reply."""
    embeddings = getattr(response, "embeddings", None)
    if embeddings is None or len(embeddings) != 1:
      count = 0 if embeddings is None else len(embeddings)
      raise RuntimeError(
          f"Expected exactly 1 embedding from model {self._model_name!r}, got"
          f" {count}."
      )
    values = getattr(embeddings[0], "values", None)
    if values is None or len(values) == 0:
      raise RuntimeError(
          f"Model {self._model_name!r} returned an empty embedding vector."
      )
    return np.asarray(values, dtype=np.float32)

  def _request_single_embedding(self, clean_text: str) -> np.ndarray:
    """Fetches a single text embedding with capped exponential retry backoff."""
    delay = self._initial_retry_delay_seconds
    last_error: Exception | None = None
    for attempt in range(1, self._max_retries + 1):
      try:
        response = self._client.models.embed_content(
            model=self._model_name,
            contents=[clean_text],
            config=genai_types.EmbedContentConfig(task_type=self._task_type),
        )
      except Exception as exc:  # pylint: disable=broad-exception-caught
        last_error = exc
        if not _is_retryable_error(exc):
          raise RuntimeError(
              f"Non-retryable embedding error for model {self._model_name!r}:"
              f" {exc}"
          ) from exc
        if attempt == self._max_retries:
          break
        logging.warning(
            "Transient embedding error for model %s (attempt %d/%d); retrying"
            " in %.1fs: %s",
            self._model_name,
            attempt,
            self._max_retries,
            delay,
            exc,
        )
        self._sleep_fn(delay)
        delay = min(delay * 2.0, MAX_RETRY_DELAY_SECONDS)
      else:
        return self._extract_single_embedding(response)

    raise RuntimeError(
        f"Embedding request exhausted {self._max_retries} attempts for model"
        f" {self._model_name!r}: {last_error}"
    ) from last_error

  def _embed_and_cache(self, clean_text: str) -> np.ndarray:
    """Requests a single embedding and stores it in the cache."""
    cache_key = self._make_cache_key(clean_text)
    cached = self._cache_get(cache_key)
    if cached is not None:
      return cached
    vector = self._request_single_embedding(clean_text)
    self._cache_put(cache_key, vector)
    return vector

  def embed_text(self, text: str) -> np.ndarray:
    """Returns the float32 embedding for a single non-empty text string."""
    clean_text = _normalize_text(text)
    return self._embed_and_cache(clean_text)

  def embed_texts(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
    """Embeds unique uncached texts concurrently using single-text requests.

    Args:
      texts: Sequence of non-empty text strings to embed.

    Returns:
      Dictionary mapping each original input string to its float32 embedding.
    """
    normalized_pairs = [(raw, _normalize_text(raw)) for raw in texts]
    unique_clean = list(dict.fromkeys(clean for _, clean in normalized_pairs))
    if not unique_clean:
      return {}

    vectors_by_clean: dict[str, np.ndarray] = {}
    uncached: list[str] = []
    for clean_text in unique_clean:
      cached = self._cache_get(self._make_cache_key(clean_text))
      if cached is not None:
        vectors_by_clean[clean_text] = cached
      else:
        uncached.append(clean_text)

    if uncached:
      logging.info(
          "Embedding %d uncached unique texts with %s (concurrency=%d).",
          len(uncached),
          self._model_name,
          self._max_concurrent_calls,
      )
      if len(uncached) == 1 or self._max_concurrent_calls == 1:
        for clean_text in uncached:
          vectors_by_clean[clean_text] = self._embed_and_cache(clean_text)
      else:
        max_workers = min(self._max_concurrent_calls, len(uncached))
        with futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
          future_to_text = {
              executor.submit(self._embed_and_cache, clean_text): clean_text
              for clean_text in uncached
          }
          for future in futures.as_completed(future_to_text):
            clean_text = future_to_text[future]
            vectors_by_clean[clean_text] = future.result()

    return {raw: vectors_by_clean[clean] for raw, clean in normalized_pairs}


class FakeEmbeddingsClient(EmbeddingsClient):
  """Deterministic mapping-backed embeddings client for zero-network tests."""

  def __init__(
      self,
      embeddings_by_text: Mapping[str, Sequence[float]],
      *,
      default_vector: Sequence[float] | None = None,
  ) -> None:
    """Initializes the fake embeddings client.

    Args:
      embeddings_by_text: Mapping from text strings to embedding sequences.
      default_vector: Optional fallback vector returned for unmapped texts.
    """
    self._embeddings_by_text: dict[str, np.ndarray] = {
        _normalize_text(text): np.asarray(vec, dtype=np.float32)
        for text, vec in embeddings_by_text.items()
    }
    self._default_vector: np.ndarray | None = (
        np.asarray(default_vector, dtype=np.float32)
        if default_vector is not None
        else None
    )
    self.requested_texts: list[str] = []

  def embed_text(self, text: str) -> np.ndarray:
    """Returns the configured float32 embedding for `text`."""
    clean_text = _normalize_text(text)
    self.requested_texts.append(clean_text)
    if clean_text in self._embeddings_by_text:
      return self._embeddings_by_text[clean_text].copy()
    if self._default_vector is not None:
      return self._default_vector.copy()
    raise KeyError(f"No fake embedding configured for text: {clean_text!r}.")
