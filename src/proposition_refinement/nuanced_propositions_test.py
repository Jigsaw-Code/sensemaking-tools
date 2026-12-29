import asyncio
import unittest
from unittest import mock

import pandas as pd

from src.proposition_refinement import nuanced_propositions


class NuancedPropositionsTest(unittest.TestCase):

  def setUp(self):
    self.propositions_by_topic = {
        "Topic 1": ["Prop A", "Prop B"],
        "Topic 2": ["Prop C"],
    }

  def test_generate_combination_prompt_no_context(self):
    prompt = nuanced_propositions.generate_combination_prompt(
        self.propositions_by_topic, num_combinations=3, additional_context=None
    )
    self.assertNotIn("<additionalContext>", prompt)
    self.assertIn("**Topic: Topic 1**", prompt)
    self.assertIn("1. Prop A", prompt)
    self.assertIn("Generate 3 new propositions", prompt)

  def test_generate_combination_prompt_empty_context(self):
    prompt = nuanced_propositions.generate_combination_prompt(
        self.propositions_by_topic, num_combinations=3, additional_context=""
    )
    self.assertNotIn("<additionalContext>", prompt)
    self.assertIn("**Topic: Topic 1**", prompt)
    self.assertIn("1. Prop A", prompt)
    self.assertIn("Generate 3 new propositions", prompt)

  def test_generate_combination_prompt_with_context(self):
    prompt = nuanced_propositions.generate_combination_prompt(
        self.propositions_by_topic,
        num_combinations=5,
        additional_context="Background information.",
    )
    self.assertIn("<additionalContext>", prompt)
    self.assertIn("Background information.", prompt)
    self.assertIn("</additionalContext>", prompt)
    self.assertIn("**Topic: Topic 1**", prompt)
    self.assertIn("Generate 5 new propositions", prompt)

  def test_generate_combination_prompt_rejects_non_positive_count(self):
    with self.assertRaisesRegex(ValueError, "num_combinations must be >= 1"):
      nuanced_propositions.generate_combination_prompt(
          self.propositions_by_topic, num_combinations=0
      )

  def test_combine_propositions_forwards_num_combinations(self):
    mock_model = mock.MagicMock()
    mock_model.process_prompts_concurrently = mock.AsyncMock(
        return_value=([], [], 0.0, 1.0)
    )
    asyncio.run(
        nuanced_propositions.combine_propositions(
            self.propositions_by_topic,
            model=mock_model,
            additional_context="District context",
            num_combinations=8,
        )
    )
    mock_model.process_prompts_concurrently.assert_awaited_once()
    jobs = mock_model.process_prompts_concurrently.call_args.args[0]
    self.assertEqual(len(jobs), 1)
    self.assertIn("Generate 8 new propositions", jobs[0]["prompt"])
    self.assertIn("numbered list of 8 new propositions", jobs[0]["prompt"])
    self.assertIn("District context", jobs[0]["prompt"])

  def test_parse_nuanced_propositions(self):
    self.assertEqual(
        nuanced_propositions.parse_nuanced_propositions(
            {"text": "1. First prop\n\n  2.  Second prop  \n3. \n"}, {}
        ),
        ["First prop", "Second prop"],
    )
    self.assertEqual(
        nuanced_propositions.parse_nuanced_propositions({"text": ""}, {}),
        [],
    )

  def test_extract_nuanced_propositions_from_list(self):
    results_df = pd.DataFrame(
        [{"result": ["1. First prop", "  Second prop  ", ""]}]
    )
    self.assertEqual(
        nuanced_propositions.extract_nuanced_propositions(results_df),
        ["First prop", "Second prop"],
    )

  def test_extract_nuanced_propositions_from_numbered_string(self):
    results_df = pd.DataFrame(
        [{"result": "1. Alpha statement\n\n2. Beta statement\n  3. Gamma  "}]
    )
    self.assertEqual(
        nuanced_propositions.extract_nuanced_propositions(results_df),
        ["Alpha statement", "Beta statement", "Gamma"],
    )

  def test_extract_nuanced_propositions_empty_or_none_returns_empty_list(self):
    self.assertEqual(
        nuanced_propositions.extract_nuanced_propositions(None), []
    )
    self.assertEqual(
        nuanced_propositions.extract_nuanced_propositions(pd.DataFrame()), []
    )
    self.assertEqual(
        nuanced_propositions.extract_nuanced_propositions(
            pd.DataFrame([{"result": None}])
        ),
        [],
    )

  def test_extract_nuanced_propositions_raises_on_error_dict(self):
    results_df = pd.DataFrame(
        [{"result": {"error": "Failed after 3 attempts"}}]
    )
    with self.assertRaisesRegex(RuntimeError, "Failed after 3 attempts"):
      nuanced_propositions.extract_nuanced_propositions(results_df)

  def test_extract_nuanced_propositions_raises_on_complete_failure_stats(self):
    results_df = pd.DataFrame([{"result": ""}])
    stats_df = pd.DataFrame([{"is_complete_failure": True}])
    with self.assertRaisesRegex(RuntimeError, "is_complete_failure=True"):
      nuanced_propositions.extract_nuanced_propositions(results_df, stats_df)

  def test_extract_nuanced_propositions_raises_on_complete_failure_in_results(
      self,
  ):
    results_df = pd.DataFrame([{"result": [], "is_complete_failure": True}])
    with self.assertRaisesRegex(RuntimeError, "is_complete_failure=True"):
      nuanced_propositions.extract_nuanced_propositions(results_df)

  def test_extract_nuanced_propositions_raises_on_unexpected_type(self):
    results_df = pd.DataFrame([{"result": 42}])
    with self.assertRaisesRegex(ValueError, "Unexpected result type"):
      nuanced_propositions.extract_nuanced_propositions(results_df)


if __name__ == "__main__":
  unittest.main()
