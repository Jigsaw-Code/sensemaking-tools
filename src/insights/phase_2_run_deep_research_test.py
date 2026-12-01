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

import types
import unittest
from unittest import mock

from src.insights import phase_2_run_deep_research
import requests


def _make_interaction(steps, output_text=""):
  """Builds a mock interaction whose to_dict() returns the given steps."""
  interaction = mock.MagicMock()
  interaction.to_dict.return_value = {"steps": steps}
  interaction.output_text = output_text
  return interaction


class DeepResearchTest(unittest.TestCase):

  def test_resolve_redirect_url_success(self):
    mock_response = mock.MagicMock()
    mock_response.status_code = 302
    mock_response.headers = {"Location": "https://example.com/target_article"}

    with mock.patch("requests.get", return_value=mock_response):
      resolved = phase_2_run_deep_research.resolve_redirect_url(
          "https://vertexaisearch.cloud.google.com/grounding-api-redirect/123"
      )
      self.assertEqual(resolved, "https://example.com/target_article")

  def test_resolve_redirect_url_failure(self):
    with mock.patch(
        "requests.get", side_effect=requests.RequestException("Connection error")
    ):
      url = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/123"
      resolved = phase_2_run_deep_research.resolve_redirect_url(url)
      self.assertEqual(resolved, url)

  def test_unshorten_deep_research_urls(self):
    sample_text = (
        "1."
        " [news.example.com](https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc12345)\n2."
        " [paving.example.com](https://vertexaisearch.cloud.google.com/grounding-api-redirect/def67890)"
    )

    def mock_resolver(url, _timeout=5):
      if "abc12345" in url:
        return "https://news.example.com/article/1"
      if "def67890" in url:
        return "https://paving.example.com/services"
      return url

    with mock.patch(
        "src.insights.phase_2_run_deep_research.resolve_redirect_url",
        side_effect=mock_resolver,
    ):
      result = phase_2_run_deep_research.unshorten_deep_research_urls(sample_text)
      self.assertIn("1. https://news.example.com/article/1", result)
      self.assertIn("2. https://paving.example.com/services", result)

  def test_get_args_concurrency_flags(self):
    with mock.patch(
        "sys.argv",
        [
            "phase_2_run_deep_research.py",
            "--input_csv",
            "in.csv",
            "--output_csv",
            "out.csv",
            "--max_concurrency",
            "7",
        ],
    ):
      args = phase_2_run_deep_research.get_args()
      self.assertEqual(args.max_concurrency, 7)
      self.assertFalse(hasattr(args, "additional_context"))

  def test_extract_interaction_output_text_joins_all_model_output_steps(self):
    """A report split across model_output steps must be reassembled in full.

    Deep Research streams long reports back as several `model_output` steps.
    `interaction.output_text` exposes only the final step, which drops the
    earlier sections of the report.
    """
    steps = [
        {"type": "user_input", "content": [{"text": "the research prompt"}]},
        {"type": "model_output", "content": [{"text": "# Section 1\n"}]},
        {"type": "model_output", "content": [{"text": "## Section 2\n"}]},
        {"type": "model_output", "content": [{"text": "## Section 3\n"}]},
    ]
    interaction = _make_interaction(steps, output_text="## Section 3\n")

    result = phase_2_run_deep_research.extract_interaction_output_text(
        interaction
    )

    self.assertEqual(result, "# Section 1\n## Section 2\n## Section 3\n")

  def test_extract_interaction_output_text_ignores_non_text_content(self):
    """Generated charts and other non-text parts must not break extraction."""
    steps = [
        {
            "type": "model_output",
            "content": [
                {"type": "image", "data": "iVBORw0KGgo="},
                {"text": "## Section 4\n"},
            ],
        },
    ]
    interaction = _make_interaction(steps)

    result = phase_2_run_deep_research.extract_interaction_output_text(
        interaction
    )

    self.assertEqual(result, "## Section 4\n")

  def test_extract_interaction_output_text_excludes_user_input(self):
    """The prompt echoed back as a user_input step must not enter the report."""
    steps = [
        {"type": "user_input", "content": [{"text": "PROMPT TEXT"}]},
        {"type": "model_output", "content": [{"text": "REPORT TEXT"}]},
    ]
    interaction = _make_interaction(steps)

    result = phase_2_run_deep_research.extract_interaction_output_text(
        interaction
    )

    self.assertEqual(result, "REPORT TEXT")

  def test_extract_interaction_output_text_falls_back_to_output_text(self):
    """With no textual model_output step, fall back to the SDK property."""
    interaction = _make_interaction([], output_text="fallback report")

    result = phase_2_run_deep_research.extract_interaction_output_text(
        interaction
    )

    self.assertEqual(result, "fallback report")

  def test_failed_interaction_without_error_attr_returns_immediately(self):
    """A failed Interaction lacking `.error` must not spin until timeout."""
    client = mock.MagicMock()
    client.interactions.get.return_value = types.SimpleNamespace(
        id="inter-failed",
        status="failed",
    )

    result = phase_2_run_deep_research.process_single_deep_research_row(
        config=phase_2_run_deep_research.insights_prompts.Config(),
        index=0,
        prompt="Ideas",
        existing_interaction_id="inter-failed",
        client=client,
        dr_agent="deep-research-preview-04-2026",
    )

    client.interactions.get.assert_called_once_with("inter-failed")
    self.assertEqual(result[:4], (0, "inter-failed", "", "failed"))
    self.assertIn("failed", result[4])


if __name__ == "__main__":
  unittest.main()
