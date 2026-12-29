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

"""Unit tests for src.evals.embeddings_lib."""

from collections.abc import Mapping
from collections.abc import Sequence
import os
import pathlib
import sqlite3
import tempfile
import threading
from typing import Any
import unittest
from unittest import mock

import numpy as np

from src.evals import embeddings_lib


class _FakeEmbedding:
  """Minimal stand-in for a GenAI ContentEmbedding object."""

  def __init__(self, values: Sequence[float]) -> None:
    self.values = list(values)


class _FakeEmbedResponse:
  """Minimal stand-in for a GenAI EmbedContentResponse object."""

  def __init__(self, embeddings: Sequence[_FakeEmbedding]) -> None:
    self.embeddings = list(embeddings)


class _FakeModelsApi:
  """Thread-safe stub implementing `client.models.embed_content`."""

  def __init__(
      self,
      vectors_by_text: Mapping[str, Sequence[float]],
      *,
      failures_before_success: Sequence[Exception] = (),
      override_response_embeddings: Sequence[_FakeEmbedding] | None = None,
  ) -> None:
    self._vectors_by_text = dict(vectors_by_text)
    self._remaining_failures = list(failures_before_success)
    self._override_response_embeddings = override_response_embeddings
    self._lock = threading.Lock()
    self.calls: list[dict[str, Any]] = []

  def embed_content(
      self,
      *,
      model: str,
      contents: Sequence[str],
      config: Any = None,
  ) -> _FakeEmbedResponse:
    with self._lock:
      self.calls.append({
          "model": model,
          "contents": list(contents),
          "task_type": getattr(config, "task_type", None),
      })
      if self._remaining_failures:
        raise self._remaining_failures.pop(0)

    if self._override_response_embeddings is not None:
      return _FakeEmbedResponse(self._override_response_embeddings)

    text = contents[0]
    if text not in self._vectors_by_text:
      raise KeyError(f"Unconfigured fake text: {text!r}")
    return _FakeEmbedResponse([_FakeEmbedding(self._vectors_by_text[text])])


class _FakeGenaiClient:
  """Stub wrapping `_FakeModelsApi` under `.models`."""

  def __init__(self, models_api: _FakeModelsApi) -> None:
    self.models = models_api


class VectorMathTest(unittest.TestCase):

  def test_l2_normalize_returns_float32_unit_vector(self) -> None:
    normalized = embeddings_lib.l2_normalize(np.array([3.0, 4.0]))
    self.assertEqual(normalized.dtype, np.float32)
    np.testing.assert_allclose(
        normalized, np.array([0.6, 0.8], dtype=np.float32), atol=1e-6
    )

  def test_l2_normalize_zero_vector_returns_zeros_without_nan(self) -> None:
    normalized = embeddings_lib.l2_normalize(np.zeros(4, dtype=np.float64))
    self.assertEqual(normalized.dtype, np.float32)
    self.assertFalse(np.isnan(normalized).any())
    np.testing.assert_array_equal(normalized, np.zeros(4, dtype=np.float32))

  def test_l2_normalize_rejects_empty_and_2d_inputs(self) -> None:
    with self.assertRaises(ValueError):
      embeddings_lib.l2_normalize(np.array([]))
    with self.assertRaises(ValueError):
      embeddings_lib.l2_normalize(np.ones((2, 2)))

  def test_cosine_similarity_and_distance_analytical(self) -> None:
    vec_x = np.array([1.0, 0.0], dtype=np.float32)
    vec_y = np.array([0.0, 1.0], dtype=np.float32)
    vec_neg_x = np.array([-2.0, 0.0], dtype=np.float32)
    vec_zero = np.array([0.0, 0.0], dtype=np.float32)

    self.assertAlmostEqual(
        embeddings_lib.cosine_similarity(vec_x, vec_x), 1.0, places=6
    )
    self.assertAlmostEqual(
        embeddings_lib.cosine_distance(vec_x, vec_x), 0.0, places=6
    )
    self.assertAlmostEqual(
        embeddings_lib.cosine_similarity(vec_x, vec_y), 0.0, places=6
    )
    self.assertAlmostEqual(
        embeddings_lib.cosine_distance(vec_x, vec_y), 1.0, places=6
    )
    self.assertAlmostEqual(
        embeddings_lib.cosine_similarity(vec_x, vec_neg_x), -1.0, places=6
    )
    self.assertAlmostEqual(
        embeddings_lib.cosine_distance(vec_x, vec_neg_x), 2.0, places=6
    )
    self.assertAlmostEqual(
        embeddings_lib.cosine_similarity(vec_x, vec_zero), 0.0, places=6
    )
    self.assertAlmostEqual(
        embeddings_lib.cosine_distance(vec_x, vec_zero), 1.0, places=6
    )

  def test_cosine_similarity_rejects_shape_mismatch(self) -> None:
    with self.assertRaises(ValueError):
      embeddings_lib.cosine_similarity(np.ones(2), np.ones(3))


class GenaiEmbeddingsClientTest(unittest.TestCase):

  def test_requires_api_key_or_genai_client(self) -> None:
    with mock.patch.dict(os.environ, {}, clear=True):
      with self.assertRaises(ValueError):
        embeddings_lib.GenaiEmbeddingsClient()
      with self.assertRaises(ValueError):
        embeddings_lib.GenaiEmbeddingsClient(api_key="   ")
    # Preserves explicit api_key requirement when Vertex AI is disabled.
    with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "env-key"}, clear=True):
      with self.assertRaises(ValueError):
        embeddings_lib.GenaiEmbeddingsClient()

  @mock.patch("google.genai.Client")
  def test_supports_vertexai_adc_env_and_kwargs(
      self, mock_client: mock.MagicMock
  ) -> None:
    env = {
        "GOOGLE_GENAI_USE_VERTEXAI": "true",
        "GOOGLE_CLOUD_PROJECT": "env-proj",
        "GOOGLE_CLOUD_LOCATION": "us-central1",
    }
    with mock.patch.dict(os.environ, env, clear=True):
      embeddings_lib.GenaiEmbeddingsClient()
    mock_client.assert_called_once_with(
        vertexai=True, project="env-proj", location="us-central1"
    )

    mock_client.reset_mock()
    with mock.patch.dict(os.environ, {}, clear=True):
      embeddings_lib.GenaiEmbeddingsClient(
          vertexai=True, project="arg-proj", location="global"
      )
    mock_client.assert_called_once_with(
        vertexai=True, project="arg-proj", location="global"
    )

    mock_client.reset_mock()
    with mock.patch.dict(
        os.environ,
        {"GOOGLE_GENAI_USE_VERTEXAI": "true", "GEMINI_API_KEY": "env-key"},
        clear=True,
    ):
      with self.assertRaisesRegex(ValueError, "Cannot combine"):
        embeddings_lib.GenaiEmbeddingsClient()
    mock_client.assert_not_called()

  def test_validates_concurrency_and_retry_parameters(self) -> None:
    fake_sdk = _FakeGenaiClient(_FakeModelsApi({}))
    with self.assertRaises(ValueError):
      embeddings_lib.GenaiEmbeddingsClient(
          genai_client=fake_sdk, max_concurrent_calls=0
      )
    with self.assertRaises(TypeError):
      embeddings_lib.GenaiEmbeddingsClient(
          genai_client=fake_sdk, max_concurrent_calls=True
      )
    with self.assertRaises(ValueError):
      embeddings_lib.GenaiEmbeddingsClient(genai_client=fake_sdk, max_retries=0)
    with self.assertRaises(TypeError):
      embeddings_lib.GenaiEmbeddingsClient(
          genai_client=fake_sdk, max_retries=False
      )
    with self.assertRaises(ValueError):
      embeddings_lib.GenaiEmbeddingsClient(
          genai_client=fake_sdk, initial_retry_delay_seconds=-1.0
      )

  def test_embed_texts_enforces_single_text_requests_and_deduplicates(
      self,
  ) -> None:
    models_api = _FakeModelsApi({
        "alpha": [1.0, 0.0],
        "beta": [0.0, 1.0],
        "gamma": [1.0, 1.0],
    })
    client = embeddings_lib.GenaiEmbeddingsClient(
        genai_client=_FakeGenaiClient(models_api),
        max_concurrent_calls=3,
    )

    result = client.embed_texts([" alpha ", "alpha", "beta", "gamma", "beta"])

    self.assertEqual(len(models_api.calls), 3)
    requested_texts = []
    for call in models_api.calls:
      # Every request must carry strictly one text to avoid multi-text pooling.
      self.assertEqual(len(call["contents"]), 1)
      self.assertEqual(call["model"], embeddings_lib.DEFAULT_EMBEDDING_MODEL)
      self.assertEqual(call["task_type"], embeddings_lib.DEFAULT_TASK_TYPE)
      requested_texts.append(call["contents"][0])

    self.assertCountEqual(requested_texts, ["alpha", "beta", "gamma"])
    self.assertCountEqual(
        list(result.keys()), [" alpha ", "alpha", "beta", "gamma"]
    )
    np.testing.assert_array_equal(
        result[" alpha "], np.array([1.0, 0.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        result["alpha"], np.array([1.0, 0.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        result["gamma"], np.array([1.0, 1.0], dtype=np.float32)
    )

  def test_rejects_empty_text(self) -> None:
    client = embeddings_lib.GenaiEmbeddingsClient(
        genai_client=_FakeGenaiClient(_FakeModelsApi({}))
    )
    with self.assertRaises(ValueError):
      client.embed_text("   ")

  def test_rejects_unexpected_embedding_count_without_retrying(self) -> None:
    sleeps: list[float] = []
    models_api = _FakeModelsApi(
        {},
        override_response_embeddings=[
            _FakeEmbedding([1.0, 0.0]),
            _FakeEmbedding([0.0, 1.0]),
        ],
    )
    client = embeddings_lib.GenaiEmbeddingsClient(
        genai_client=_FakeGenaiClient(models_api),
        max_retries=3,
        sleep_fn=sleeps.append,
    )

    with self.assertRaisesRegex(RuntimeError, "Expected exactly 1 embedding"):
      client.embed_text("hello")

    self.assertEqual(len(models_api.calls), 1)
    self.assertEqual(sleeps, [])

  def test_retries_transient_errors_with_capped_exponential_backoff(
      self,
  ) -> None:
    sleeps: list[float] = []
    models_api = _FakeModelsApi(
        {"hello": [0.5, 0.5]},
        failures_before_success=[
            RuntimeError("429 RESOURCE_EXHAUSTED"),
            RuntimeError("503 Service Unavailable"),
            TimeoutError("request timeout"),
        ],
    )
    client = embeddings_lib.GenaiEmbeddingsClient(
        genai_client=_FakeGenaiClient(models_api),
        max_retries=5,
        initial_retry_delay_seconds=20.0,
        sleep_fn=sleeps.append,
    )

    vec = client.embed_text("hello")

    np.testing.assert_array_equal(vec, np.array([0.5, 0.5], dtype=np.float32))
    self.assertEqual(len(models_api.calls), 4)
    # Delays double from 20s -> 40s -> capped at 60s.
    self.assertEqual(sleeps, [20.0, 40.0, 60.0])

  def test_exhausted_transient_retries_raises_runtime_error(self) -> None:
    sleeps: list[float] = []
    models_api = _FakeModelsApi(
        {"hello": [1.0, 0.0]},
        failures_before_success=[
            RuntimeError("503 unavailable"),
            RuntimeError("503 unavailable"),
            RuntimeError("503 unavailable"),
        ],
    )
    client = embeddings_lib.GenaiEmbeddingsClient(
        genai_client=_FakeGenaiClient(models_api),
        max_retries=3,
        initial_retry_delay_seconds=1.0,
        sleep_fn=sleeps.append,
    )

    with self.assertRaisesRegex(RuntimeError, "exhausted 3 attempts"):
      client.embed_text("hello")

    self.assertEqual(len(models_api.calls), 3)
    self.assertEqual(sleeps, [1.0, 2.0])

  def test_non_retryable_error_fails_loudly_without_model_fallback(
      self,
  ) -> None:
    sleeps: list[float] = []
    models_api = _FakeModelsApi(
        {"hello": [1.0, 0.0]},
        failures_before_success=[RuntimeError("400 INVALID_ARGUMENT")],
    )
    client = embeddings_lib.GenaiEmbeddingsClient(
        genai_client=_FakeGenaiClient(models_api),
        model_name="gemini-embedding-2",
        max_retries=5,
        sleep_fn=sleeps.append,
    )

    with self.assertRaisesRegex(RuntimeError, "Non-retryable embedding error"):
      client.embed_text("hello")

    self.assertEqual(len(models_api.calls), 1)
    self.assertEqual(models_api.calls[0]["model"], "gemini-embedding-2")
    self.assertEqual(sleeps, [])

  def test_cache_path_none_creates_no_files_and_uses_memory_cache(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      models_api = _FakeModelsApi({"alpha": [1.0, 2.0]})
      client = embeddings_lib.GenaiEmbeddingsClient(
          genai_client=_FakeGenaiClient(models_api),
          cache_path=None,
      )

      first = client.embed_text("alpha")
      second = client.embed_text("  alpha  ")

      self.assertEqual(len(models_api.calls), 1)
      np.testing.assert_array_equal(first, second)
      self.assertEqual(list(pathlib.Path(tmpdir).iterdir()), [])

  def test_opt_in_sqlite_cache_persists_and_scopes_by_model_and_task(
      self,
  ) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      cache_file = pathlib.Path(tmpdir) / "nested" / "embeddings.sqlite"
      models_api_1 = _FakeModelsApi({"alpha": [0.25, 0.75]})
      with embeddings_lib.GenaiEmbeddingsClient(
          genai_client=_FakeGenaiClient(models_api_1),
          model_name="gemini-embedding-2",
          task_type="CLUSTERING",
          cache_path=cache_file,
      ) as client_1:
        vec_1 = client_1.embed_text("alpha")

      self.assertTrue(cache_file.exists())
      self.assertEqual(len(models_api_1.calls), 1)

      # Verify exact table schema and cache key format in SQLite.
      with sqlite3.connect(str(cache_file)) as conn:
        rows = conn.execute(
            "SELECT cache_key, dim, length(vector) FROM embeddings"
        ).fetchall()
      self.assertEqual(rows, [("gemini-embedding-2:CLUSTERING:alpha", 2, 8)])

      # Second client with same model/task hits disk cache without SDK calls.
      models_api_2 = _FakeModelsApi({})
      with embeddings_lib.GenaiEmbeddingsClient(
          genai_client=_FakeGenaiClient(models_api_2),
          model_name="gemini-embedding-2",
          task_type="CLUSTERING",
          cache_path=cache_file,
      ) as client_2:
        vec_2 = client_2.embed_text("alpha")

      self.assertEqual(len(models_api_2.calls), 0)
      np.testing.assert_array_equal(vec_1, vec_2)

      # Client with different task_type does not collide with CLUSTERING key.
      models_api_3 = _FakeModelsApi({"alpha": [0.9, 0.1]})
      with embeddings_lib.GenaiEmbeddingsClient(
          genai_client=_FakeGenaiClient(models_api_3),
          model_name="gemini-embedding-2",
          task_type="SEMANTIC_SIMILARITY",
          cache_path=cache_file,
      ) as client_3:
        vec_3 = client_3.embed_text("alpha")

      self.assertEqual(len(models_api_3.calls), 1)
      np.testing.assert_array_equal(
          vec_3, np.array([0.9, 0.1], dtype=np.float32)
      )


class FakeEmbeddingsClientTest(unittest.TestCase):

  def test_returns_normalized_lookup_default_and_defensive_copies(self) -> None:
    client = embeddings_lib.FakeEmbeddingsClient(
        {" alpha ": [1.0, 0.0]},
        default_vector=[0.0, 1.0],
    )
    vec = client.embed_text("alpha")
    np.testing.assert_array_equal(vec, np.array([1.0, 0.0], dtype=np.float32))

    # Mutating the returned array must not corrupt stored fake vectors.
    vec[0] = 99.0
    np.testing.assert_array_equal(
        client.embed_text("alpha"), np.array([1.0, 0.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        client.embed_text("unseen"), np.array([0.0, 1.0], dtype=np.float32)
    )

  def test_raises_key_error_for_unmapped_text_without_default(self) -> None:
    client = embeddings_lib.FakeEmbeddingsClient({"alpha": [1.0, 0.0]})
    with self.assertRaises(KeyError):
      client.embed_text("missing")


if __name__ == "__main__":
  unittest.main()
