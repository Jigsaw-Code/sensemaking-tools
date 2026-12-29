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

"""Tests for model_factory."""

import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch
from src.models import model_factory
from src.models import systemone
from src.models.model_factory import get_model


class ModelFactoryTest(unittest.TestCase):

  @patch("os.getenv")
  @patch("src.models.model_factory.GenaiModel")
  def test_get_model_genai_default(self, mock_genai, mock_getenv):
    """Tests that GenaiModel is created by default (google_genai)."""
    mock_getenv.side_effect = lambda k, default=None: {}.get(k, default)

    get_model(model_name="gemini-2.5-flash")
    mock_genai.assert_called_once_with(model_name="gemini-2.5-flash")

  @patch.dict(os.environ, {}, clear=True)
  @patch("src.models.model_factory.GenaiModel")
  def test_get_model_forwards_vertexai_kwargs(self, mock_genai):
    """Tests that Vertex AI kwargs are forwarded to GenaiModel."""
    get_model(
        model_name="gemini-3.5-flash",
        vertexai=True,
        project="my-proj",
        location="us-central1",
    )
    mock_genai.assert_called_once_with(
        model_name="gemini-3.5-flash",
        vertexai=True,
        project="my-proj",
        location="us-central1",
    )

  @patch("os.getenv")
  @patch("src.models.model_factory.OpenAICompatibleModel")
  def test_get_model_openai(self, mock_openai, mock_getenv):
    """Tests that OpenAICompatibleModel is created when specified."""
    mock_getenv.side_effect = lambda k, default=None: {
        "MODEL_ENDPOINT_TYPE": "openai_api_compatible",
        "OPENAI_API_ENDPOINT_URL": "http://localhost:1234",
    }.get(k, default)

    get_model(model_name="gemma-4")
    mock_openai.assert_called_once_with(
        model_name="gemma-4", endpoint_url="http://localhost:1234", api_key=None
    )

  @patch("os.getenv")
  def test_get_model_missing_url_for_openai(self, mock_getenv):
    """Tests that ValueError is raised if URL is missing for OpenAI type."""
    mock_getenv.side_effect = lambda k, default=None: {
        "MODEL_ENDPOINT_TYPE": "openai_api_compatible",
    }.get(k, default)

    with self.assertRaises(ValueError) as context:
      get_model(model_name="gemma-4")
    self.assertIn("OPENAI_API_ENDPOINT_URL must be set", str(context.exception))

  @patch("os.getenv")
  def test_get_model_unknown_type(self, mock_getenv):
    """Tests that ValueError is raised for unknown model type."""
    mock_getenv.side_effect = lambda k, default=None: {
        "MODEL_ENDPOINT_TYPE": "unknown_type",
    }.get(k, default)

    with self.assertRaises(ValueError) as context:
      get_model(model_name="test_model")
    self.assertIn("Unknown MODEL_ENDPOINT_TYPE", str(context.exception))

  @patch("src.models.model_factory.OpenAICompatibleModel")
  @patch("src.models.model_factory.GenaiModel")
  def test_get_model_explicit_overrides_avoid_env_mutation(
      self, mock_genai, mock_openai
  ):
    """Tests explicit endpoint overrides take precedence without mutating env."""
    with patch.dict(
        os.environ,
        {
            "MODEL_ENDPOINT_TYPE": "openai_api_compatible",
            "OPENAI_API_ENDPOINT_URL": "http://env-host:11434/v1",
            "OPENAI_API_ENDPOINT_KEY": "env-key",
        },
        clear=True,
    ):
      get_model(
          model_name="gemini-3.5-flash",
          endpoint_type="google_genai",
      )
      mock_genai.assert_called_once_with(model_name="gemini-3.5-flash")

      get_model(
          model_name="gemma-4",
          endpoint_type="openai_api_compatible",
          endpoint_url="http://explicit:9999/v1",
          api_key="explicit-key",
      )
      mock_openai.assert_called_once_with(
          model_name="gemma-4",
          endpoint_url="http://explicit:9999/v1",
          api_key="explicit-key",
      )
      self.assertEqual(
          os.environ["OPENAI_API_ENDPOINT_URL"], "http://env-host:11434/v1"
      )

  @patch("src.models.model_factory.OpenAICompatibleModel")
  @patch("src.models.model_factory.GenaiModel")
  def test_get_model_auto_resolves_ollama_tag_without_leaking_env(
      self, mock_genai, mock_openai
  ):
    """Tests Ollama Gemma tag auto-routing does not affect subsequent Gemini calls."""
    with patch.dict(os.environ, {"OLLAMA_HOST": "10.128.0.5"}, clear=True):
      get_model(model_name="gemma4:31b")
      mock_openai.assert_called_once_with(
          model_name="gemma4:31b",
          endpoint_url="http://10.128.0.5:11434/v1",
          api_key="ollama",
      )
      get_model(model_name="gemini-3.5-flash")
      mock_genai.assert_called_once_with(model_name="gemini-3.5-flash")
      self.assertNotIn("MODEL_ENDPOINT_TYPE", os.environ)
      self.assertNotIn("OPENAI_API_ENDPOINT_URL", os.environ)

  def test_normalize_ollama_v1_url(self):
    """Tests Ollama URL normalization across bare hosts, ports, and paths."""
    self.assertEqual(
        model_factory.normalize_ollama_v1_url(""),
        "http://127.0.0.1:11434/v1",
    )
    self.assertEqual(
        model_factory.normalize_ollama_v1_url("10.128.0.5"),
        "http://10.128.0.5:11434/v1",
    )
    self.assertEqual(
        model_factory.normalize_ollama_v1_url("10.128.0.5:11435"),
        "http://10.128.0.5:11435/v1",
    )
    self.assertEqual(
        model_factory.normalize_ollama_v1_url("https://ollama.example.com/v1"),
        "https://ollama.example.com/v1",
    )

  def test_resolve_ollama_endpoint_url_opt_in_active_host_file(self):
    """Tests active-host file lookup is opt-in and tolerates bad paths."""
    with patch.object(
        pathlib.Path, "is_file", side_effect=AssertionError("unexpected read")
    ):
      self.assertEqual(
          model_factory.resolve_ollama_endpoint_url(env={}),
          "http://127.0.0.1:11434/v1",
      )

    with tempfile.TemporaryDirectory() as tmp_dir:
      host_file = pathlib.Path(tmp_dir) / "active_host"
      host_file.write_text("127.0.0.1:11435\n", encoding="utf-8")
      self.assertEqual(
          model_factory.resolve_ollama_endpoint_url(
              env={}, active_host_file=host_file
          ),
          "http://127.0.0.1:11435/v1",
      )
      self.assertEqual(
          model_factory.resolve_ollama_endpoint_url(
              env={"OLLAMA_HOST": "10.0.0.2"}, active_host_file=host_file
          ),
          "http://10.0.0.2:11434/v1",
      )
      # Directory, missing file, and read OSError all fall back to localhost.
      self.assertEqual(
          model_factory.resolve_ollama_endpoint_url(
              env={}, active_host_file=tmp_dir
          ),
          "http://127.0.0.1:11434/v1",
      )
      self.assertEqual(
          model_factory.resolve_ollama_endpoint_url(
              env={}, active_host_file=pathlib.Path(tmp_dir) / "missing"
          ),
          "http://127.0.0.1:11434/v1",
      )
      with patch.object(
          pathlib.Path, "read_text", side_effect=OSError("permission denied")
      ):
        self.assertEqual(
            model_factory.resolve_ollama_endpoint_url(
                env={}, active_host_file=host_file
            ),
            "http://127.0.0.1:11434/v1",
        )

  def test_is_ollama_model_tag(self):
    """Tests Ollama Gemma tag detection vs Gemini API Gemma IDs."""
    self.assertTrue(model_factory.is_ollama_model_tag("gemma4:31b"))
    self.assertFalse(model_factory.is_ollama_model_tag("gemma-4-31b-it"))
    self.assertFalse(model_factory.is_ollama_model_tag("gemini-3.5-flash"))

  @patch("src.models.model_factory.GenaiModel")
  def test_get_model_rejects_openai_endpoint_args_for_genai(self, mock_genai):
    """Tests explicit endpoint_url/api_key fail fast on google_genai models."""
    with patch.dict(
        os.environ,
        {
            "OPENAI_API_ENDPOINT_URL": "http://unused:11434/v1",
            "OPENAI_API_ENDPOINT_KEY": "unused-key",
        },
        clear=True,
    ):
      with self.assertRaisesRegex(ValueError, "gemini_api_key"):
        get_model(model_name="gemini-3.5-flash", api_key="wrong-param")
      with self.assertRaisesRegex(ValueError, "openai_api_compatible"):
        get_model(
            model_name="gemini-3.5-flash",
            endpoint_url="http://explicit:9999/v1",
        )
      # Unrelated OpenAI env vars do not trigger the explicit-arg error.
      get_model(model_name="gemini-3.5-flash", gemini_api_key="real-key")
      mock_genai.assert_called_once_with(
          model_name="gemini-3.5-flash", gemini_api_key="real-key"
      )

  @patch.dict(os.environ, {}, clear=True)
  def test_get_decision_model_is_none_when_unset(self):
    """Tests that the decision path is off by default."""
    self.assertIsNone(model_factory.get_decision_model())

  @patch.dict(os.environ, {"DECISION_ENDPOINT_TYPE": "chat"}, clear=True)
  def test_get_decision_model_unknown_type(self):
    """Tests that an unknown DECISION_ENDPOINT_TYPE is a config error."""
    with self.assertRaises(systemone.SystemOneError) as context:
      model_factory.get_decision_model()
    self.assertEqual(context.exception.kind, systemone.FailureKind.CONFIG)
    self.assertIn("Unknown DECISION_ENDPOINT_TYPE", str(context.exception))

  @patch.dict(os.environ, {"DECISION_ENDPOINT_TYPE": "systemone"}, clear=True)
  def test_get_decision_model_missing_model(self):
    """Tests that DECISION_MODEL is required when the path is on."""
    with self.assertRaises(systemone.SystemOneError) as context:
      model_factory.get_decision_model()
    self.assertEqual(context.exception.kind, systemone.FailureKind.CONFIG)
    self.assertIn("DECISION_MODEL must be set", str(context.exception))

  @patch.dict(
      os.environ,
      {"DECISION_ENDPOINT_TYPE": "systemone", "DECISION_MODEL": "clef"},
      clear=True,
  )
  def test_get_decision_model_defaults(self):
    """Tests the client defaults when only the required variables are set."""
    client = model_factory.get_decision_model()
    self.assertEqual(client.model, "clef")
    self.assertEqual(client.endpoint, "http://127.0.0.1:11434/v1/systemone")
    self.assertEqual(client._max_concurrent, 1)
    self.assertEqual(client._max_questions, 64)
    self.assertEqual(client._keep_alive, "30m")

  @patch.dict(
      os.environ,
      {
          "DECISION_ENDPOINT_TYPE": "systemone",
          "DECISION_MODEL": "clef",
          "DECISION_MODEL_HOST": "gpu-box",
          "DECISION_MAX_CONCURRENT": "2",
      },
      clear=True,
  )
  def test_get_decision_model_reads_host_and_concurrency(self):
    """Tests that a bare host is read like the Ollama CLI reads it."""
    client = model_factory.get_decision_model()
    self.assertEqual(client.endpoint, "http://gpu-box:11434/v1/systemone")
    self.assertEqual(client._max_concurrent, 2)

  @patch.dict(
      os.environ,
      {
          "DECISION_ENDPOINT_TYPE": "systemone",
          "DECISION_MODEL": "mercury-decide",
          "DECISION_MODEL_HOST": "https://api.inceptionlabs.ai/v1/decisions",
          "DECISION_MODEL_API_KEY": "secret",
          "DECISION_MAX_QUESTIONS": "16",
      },
      clear=True,
  )
  def test_get_decision_model_for_a_hosted_endpoint(self):
    """Tests a hosted endpoint: path kept, key used, no Ollama keep_alive."""
    client = model_factory.get_decision_model()
    self.assertEqual(
        client.endpoint, "https://api.inceptionlabs.ai/v1/decisions"
    )
    self.assertEqual(client._max_questions, 16)
    self.assertIsNone(client._keep_alive)

  def test_get_decision_model_keep_alive(self):
    """Tests that keep_alive defaults only for the default local Ollama."""
    base = {"DECISION_ENDPOINT_TYPE": "systemone", "DECISION_MODEL": "clef"}
    cases = (
        ({}, "30m"),
        ({"DECISION_MODEL_HOST": "127.0.0.1:11436"}, None),
        (
            {
                "DECISION_MODEL_HOST": "gpu-box",
                "DECISION_MODEL_KEEP_ALIVE": "10m",
            },
            "10m",
        ),
    )
    for extra, expected in cases:
      with self.subTest(extra=extra):
        with patch.dict(os.environ, {**base, **extra}, clear=True):
          client = model_factory.get_decision_model()
          self.assertEqual(client._keep_alive, expected)

  def test_get_decision_model_rejects_bad_question_limits(self):
    """Tests that DECISION_MAX_QUESTIONS must be a positive integer."""
    for raw in ("0", "lots"):
      env = {
          "DECISION_ENDPOINT_TYPE": "systemone",
          "DECISION_MODEL": "clef",
          "DECISION_MAX_QUESTIONS": raw,
      }
      with patch.dict(os.environ, env, clear=True):
        with self.assertRaises(systemone.SystemOneError) as context:
          model_factory.get_decision_model()
        self.assertEqual(context.exception.kind, systemone.FailureKind.CONFIG)

  @patch.dict(
      os.environ,
      {
          "DECISION_ENDPOINT_TYPE": "systemone",
          "DECISION_MODEL": "clef",
          "DECISION_MAX_CONCURRENT": "many",
      },
      clear=True,
  )
  def test_get_decision_model_bad_concurrency(self):
    """Tests that a non-integer DECISION_MAX_CONCURRENT is a config error."""
    with self.assertRaises(systemone.SystemOneError) as context:
      model_factory.get_decision_model()
    self.assertEqual(context.exception.kind, systemone.FailureKind.CONFIG)

  @patch.dict(os.environ, {}, clear=True)
  def test_get_decision_threshold_default(self):
    """Tests the default decision threshold."""
    self.assertEqual(model_factory.get_decision_threshold(), 0.5)

  def test_get_decision_threshold_validates(self):
    """Tests that the threshold must be a float in [0, 1]."""
    with patch.dict(os.environ, {"DECISION_THRESHOLD": "0.7"}, clear=True):
      self.assertEqual(model_factory.get_decision_threshold(), 0.7)
    for raw in ("high", "1.5"):
      with patch.dict(os.environ, {"DECISION_THRESHOLD": raw}, clear=True):
        with self.assertRaises(systemone.SystemOneError):
          model_factory.get_decision_threshold()


if __name__ == "__main__":
  unittest.main()
