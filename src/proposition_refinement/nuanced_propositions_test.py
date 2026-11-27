import asyncio
import unittest
from unittest import mock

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


if __name__ == "__main__":
  unittest.main()
