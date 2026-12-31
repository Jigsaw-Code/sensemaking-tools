import asyncio
import os
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd

from src.propositions import prompts_util
from src.propositions import proposition_generator


class WorldModelBuilderTest(unittest.TestCase):

  def setUp(self):
    self.temp_dir = tempfile.TemporaryDirectory()
    self.output_dir = self.temp_dir.name
    self.r1_file = os.path.join(self.output_dir, "r1.csv")
    self.r2_file = os.path.join(self.output_dir, "r2.csv")

    # Create dummy R1 data
    self.r1_data = {
        "participant_id": [1, 2, 3, 4, 5, 6],
        "topic": [
            "Topic A",
            "Topic A",
            "Topic B",
            "Topic B",
            "Topic C",
            "Other",
        ],
        "opinion": [
            "Opinion A1",
            "Opinion A2",
            "Opinion B1",
            "Other",
            "Opinion C1",
            "Some other opinion",
        ],
        "quote": [
            "text a1",
            "text a2",
            "text b1",
            "text b2",
            "text c1",
            "text other",
        ],
    }
    self.df_r1 = pd.DataFrame(self.r1_data)

    # Create dummy R2 data that mimics the structure of pilot_r2_processed.csv
    self.r2_data = {
        "participant_id": [1, 2, 3],
        "ranking_1_topic": ["Topic A", "Topic A", "Topic A"],
        "ranking_1_q_1": ["Opinion A1", "Opinion A1", "Opinion A1"],
        "ranking_1_a_1": [1, 2, 1],
        "ranking_1_q_2": ["Opinion A2", "Opinion A2", "Opinion A2"],
        "ranking_1_a_2": [2, 1, 2],
        "ranking_1_q_3": ["Opinion A3", "Opinion A3", "Opinion A3"],
        "ranking_1_a_3": [3, 3, 3],
        "ranking_1_q_4": ["Free text", "Free text", "Free text"],
        "ranking_1_a_4": ["reason 1", "reason 2", "reason 3"],
        "ranking_2_topic": ["Topic B", "Topic B", "Topic B"],
        "ranking_2_q_1": ["Opinion B1", "Opinion B1", "Opinion B1"],
        "ranking_2_a_1": [1, 1, 1],
        "ranking_2_q_2": ["Opinion B2", "Opinion B2", "Opinion B2"],
        "ranking_2_a_2": [2, 2, 2],
        "ranking_2_q_3": ["Opinion B3", "Opinion B3", "Opinion B3"],
        "ranking_2_a_3": [3, 3, 3],
        "ranking_2_q_4": ["Free text", "Free text", "Free text"],
        "ranking_2_a_4": ["reason b1", "reason b2", "reason b3"],
        "question_1_topic": ["Topic A", "Topic A", "Topic A"],
        "question_1_opinion": ["Opinion A1", "Opinion A1", "Opinion A1"],
        "question_1": [
            "Some question text for opinion A1",
            "Some question text for opinion A1",
            "Some question text for opinion A1",
        ],
        "answer_1": ["agree", "disagree", "agree"],
        "answer_1_agrees": [True, False, True],
        "question_2_topic": ["Topic B", "Topic B", "Topic B"],
        "question_2_opinion": ["Opinion B1", "Opinion B1", "Opinion B1"],
        "question_2": [
            "Some question text for opinion B1",
            "Some question text for opinion B1",
            "Some question text for opinion B1",
        ],
        "answer_2": ["agree", "agree", "agree"],
        "answer_2_agrees": [True, True, True],
    }
    self.df_r2 = pd.DataFrame(self.r2_data)
    self.mock_r1_df_content = pd.DataFrame({
        "participant_id": [1],
        "topic": ["Topic A"],
        "opinion": ["Opinion A1"],
        "quote": ["text a1"],
    })

  def tearDown(self):
    self.temp_dir.cleanup()

  def test_get_r2_data_by_opinion_found(self):
    """Tests that data is correctly extracted when the opinion exists."""
    result_df = asyncio.run(
        proposition_generator._get_r2_data_by_opinion(self.df_r2, "Opinion B1")
    )
    self.assertFalse(result_df.empty)
    self.assertIn("question_2", result_df.columns)
    self.assertIn("answer_2_agrees", result_df.columns)
    self.assertEqual(len(result_df), 3)

  def test_get_r2_data_by_opinion_not_found(self):
    """Tests that an empty DataFrame is returned for a non-existent opinion."""
    result_df = asyncio.run(
        proposition_generator._get_r2_data_by_opinion(self.df_r2, "Opinion Z")
    )
    self.assertTrue(result_df.empty)

  def test_get_r2_data_by_functions_without_agrees_column(self):
    """Tests that the _get_r2_data_by functions run without the _agrees column."""
    df_r2_no_agrees = self.df_r2.drop(
        columns=["answer_1_agrees", "answer_2_agrees"]
    )

    result_df_opinion = asyncio.run(
        proposition_generator._get_r2_data_by_opinion(
            df_r2_no_agrees, "Opinion B1"
        )
    )
    self.assertFalse(result_df_opinion.empty)
    self.assertNotIn("answer_2_agrees", result_df_opinion.columns)

  def test_get_r2_data_by_opinion_filters_empty_answers(self):
    """Tests that rows with all empty answers are filtered out for an opinion."""
    df_r2_with_empty = self.df_r2.copy()
    new_row_data = {
        "participant_id": [4],
        "ranking_1_topic": ["Topic A"],
        "ranking_1_q_1": ["Opinion A1"],
        "ranking_1_a_1": [1],
        "ranking_1_q_2": ["Opinion A2"],
        "ranking_1_a_2": [2],
        "ranking_1_q_3": ["Opinion A3"],
        "ranking_1_a_3": [3],
        "ranking_1_q_4": ["Free text"],
        "ranking_1_a_4": ["reason 4"],
        "ranking_2_topic": ["Topic B"],
        "ranking_2_q_1": ["Opinion B1"],
        "ranking_2_a_1": [1],
        "ranking_2_q_2": ["Opinion B2"],
        "ranking_2_a_2": [2],
        "ranking_2_q_3": ["Opinion B3"],
        "ranking_2_a_3": [3],
        "ranking_2_q_4": ["Free text"],
        "ranking_2_a_4": ["reason b4"],
        "question_1_topic": ["Topic A"],
        "question_1_opinion": ["Opinion A1"],
        "question_1": ["Some question text for opinion A1"],
        "answer_1": [None],
        "question_2_topic": ["Topic B"],
        "question_2_opinion": ["Opinion B1"],
        "question_2": ["Some question text for opinion B1"],
        "answer_2": ["agree"],
    }
    new_row = pd.DataFrame(new_row_data)
    df_r2_with_empty = pd.concat([df_r2_with_empty, new_row], ignore_index=True)

    # For Opinion A1, the new row (rid=4) has answer_1 as None, so it should be filtered out.
    result_df_A1 = asyncio.run(
        proposition_generator._get_r2_data_by_opinion(
            df_r2_with_empty, "Opinion A1"
        )
    )
    self.assertEqual(len(result_df_A1), 3)
    self.assertNotIn(4, result_df_A1["participant_id"].values)

    # For Opinion B1, the new row (rid=4) has a valid answer_2, so it should be included.
    result_df_B1 = asyncio.run(
        proposition_generator._get_r2_data_by_opinion(
            df_r2_with_empty, "Opinion B1"
        )
    )
    self.assertEqual(len(result_df_B1), 4)
    self.assertIn(4, result_df_B1["participant_id"].values)

  def test_analyze_and_allocate_by_opinion_weighted(self):
    """Tests weighted allocation by opinion."""
    result_df = asyncio.run(
        proposition_generator.analyze_and_allocate_by_opinion(
            self.df_r1, self.df_r2, "topic", "opinion", 10, False
        )
    )
    self.assertEqual(result_df["allocations"].sum(), 10)

  def test_analyze_and_allocate_by_opinion_uniform(self):
    """Tests uniform allocation by opinion."""
    result_df = asyncio.run(
        proposition_generator.analyze_and_allocate_by_opinion(
            self.df_r1, self.df_r2, "topic", "opinion", 5, True
        )
    )
    self.assertTrue((result_df["allocations"] == 5).all())
    self.assertEqual(len(result_df), 5)

  def test_analyze_and_allocate_by_opinion_missing_column(self):
    """Tests that a ValueError is raised if the opinion column is missing."""
    with self.assertRaises(ValueError):
      asyncio.run(
          proposition_generator.analyze_and_allocate_by_opinion(
              self.df_r1, self.df_r2, "topic", "non_existent_col", 5, True
          )
      )

  def test_analyze_and_allocate_by_opinion_missing_topic_column(self):
    """Tests that a ValueError is raised if the topic column is missing."""
    with self.assertRaises(ValueError):
      asyncio.run(
          proposition_generator.analyze_and_allocate_by_opinion(
              self.df_r1, self.df_r2, "non_existent_topic", "opinion", 5, True
          )
      )

  def test_analyze_and_allocate_by_opinion_keys_by_topic_and_opinion(self):
    """Tests identical opinion labels under different topics stay separate."""
    df_r1 = pd.DataFrame({
        "participant_id": [1, 2, 3, 4, 5],
        "topic": ["Topic A", "Topic A", "Topic A", "Topic B", "Topic B"],
        "opinion": [
            "Shared Opinion",
            "Shared Opinion",
            "Shared Opinion",
            "Shared Opinion",
            "Unique Opinion",
        ],
        "quote": ["a1", "a2", "a3", "b1", "b2"],
    })

    weighted_df = asyncio.run(
        proposition_generator.analyze_and_allocate_by_opinion(
            df_r1,
            pd.DataFrame(),
            "topic",
            "opinion",
            num_propositions_to_allocate=10,
            make_every_opinion_same=False,
        )
    )
    self.assertCountEqual(
        list(zip(weighted_df["topic"], weighted_df["opinion"])),
        [
            ("Topic A", "Shared Opinion"),
            ("Topic B", "Shared Opinion"),
            ("Topic B", "Unique Opinion"),
        ],
    )
    # Weighted allocations must sum to the requested total without colliding
    # identical opinion strings across topics.
    self.assertEqual(weighted_df["allocations"].sum(), 10)
    self.assertEqual(
        list(weighted_df.columns),
        [
            "topic",
            "opinion",
            "r1_df_length",
            "r2_df_length",
            "allocations",
            "r1_df",
            "r2_df",
        ],
    )

    topic_a_row = weighted_df[
        (weighted_df["topic"] == "Topic A")
        & (weighted_df["opinion"] == "Shared Opinion")
    ].iloc[0]
    topic_b_row = weighted_df[
        (weighted_df["topic"] == "Topic B")
        & (weighted_df["opinion"] == "Shared Opinion")
    ].iloc[0]
    self.assertEqual(topic_a_row["r1_df_length"], 3)
    self.assertCountEqual(
        topic_a_row["r1_df"]["quote"].tolist(), ["a1", "a2", "a3"]
    )
    self.assertEqual(topic_b_row["r1_df_length"], 1)
    self.assertCountEqual(topic_b_row["r1_df"]["quote"].tolist(), ["b1"])

  def test_analyze_and_allocate_excludes_other_and_nan_by_default(self):
    """Tests default filtering drops NaN opinions and case-insensitive Other."""
    df_r1 = pd.DataFrame({
        "participant_id": [1, 2, 3, 4, 5, 6, 7],
        "topic": [
            "Topic A",
            "Topic A",
            "Topic B",
            "Topic B",
            "Topic A",
            "Topic B",
            "Topic B",
        ],
        "opinion": [
            "Opinion A1",
            "Other",
            " other ",
            "OTHER",
            None,
            float("nan"),
            "Opinion B1",
        ],
        "quote": ["q1", "q2", "q3", "q4", "q5", "q6", "q7"],
    })

    result_df = asyncio.run(
        proposition_generator.analyze_and_allocate_by_opinion(
            df_r1,
            pd.DataFrame(),
            "topic",
            "opinion",
            num_propositions_to_allocate=5,
            make_every_opinion_same=True,
        )
    )
    self.assertCountEqual(
        list(zip(result_df["topic"], result_df["opinion"])),
        [("Topic A", "Opinion A1"), ("Topic B", "Opinion B1")],
    )

    all_nan_df = pd.DataFrame({
        "participant_id": [1, 2],
        "topic": ["Topic A", "Topic B"],
        "opinion": [float("nan"), float("nan")],
        "quote": ["q1", "q2"],
    })
    empty_result = asyncio.run(
        proposition_generator.analyze_and_allocate_by_opinion(
            all_nan_df, pd.DataFrame(), "topic", "opinion", 5, True
        )
    )
    self.assertTrue(empty_result.empty)

  def test_analyze_and_allocate_includes_other_opinions_per_topic(self):
    """Tests include_other_opinions=True keeps each topic's Other separately."""
    df_r1 = pd.DataFrame({
        "participant_id": [1, 2, 3, 4, 5],
        "topic": ["Topic A", "Topic A", "Topic B", "Topic A", "Topic B"],
        "opinion": ["Other", "Other", "Other", "Opinion A1", None],
        "quote": ["a_other_1", "a_other_2", "b_other_1", "a1", "missing"],
    })

    result_df = asyncio.run(
        proposition_generator.analyze_and_allocate_by_opinion(
            df_r1,
            pd.DataFrame(),
            "topic",
            "opinion",
            num_propositions_to_allocate=6,
            make_every_opinion_same=False,
            include_other_opinions=True,
        )
    )
    self.assertCountEqual(
        list(zip(result_df["topic"], result_df["opinion"])),
        [
            ("Topic A", "Other"),
            ("Topic B", "Other"),
            ("Topic A", "Opinion A1"),
        ],
    )
    self.assertEqual(result_df["allocations"].sum(), 6)

    topic_a_other = result_df[
        (result_df["topic"] == "Topic A") & (result_df["opinion"] == "Other")
    ].iloc[0]
    topic_b_other = result_df[
        (result_df["topic"] == "Topic B") & (result_df["opinion"] == "Other")
    ].iloc[0]
    self.assertEqual(topic_a_other["r1_df_length"], 2)
    self.assertCountEqual(
        topic_a_other["r1_df"]["quote"].tolist(), ["a_other_1", "a_other_2"]
    )
    self.assertEqual(topic_b_other["r1_df_length"], 1)
    self.assertCountEqual(
        topic_b_other["r1_df"]["quote"].tolist(), ["b_other_1"]
    )

  def test_is_other_opinion(self):
    """Tests _is_other_opinion matches case- and whitespace-insensitively."""
    opinions = pd.Series([
        "Other",
        " other ",
        "OTHER",
        "Other topic",
        "Opinion A1",
        None,
        float("nan"),
    ])
    mask = proposition_generator._is_other_opinion(opinions)
    self.assertEqual(
        mask.tolist(), [True, True, True, False, False, False, False]
    )
    empty_mask = proposition_generator._is_other_opinion(
        pd.Series([], dtype=object)
    )
    self.assertTrue(empty_mask.empty)

  def test_analyze_and_allocate_stable_order_and_zero_allocations(self):
    """Tests stable within-topic ordering and zero weighted allocations."""
    df_r1 = pd.DataFrame({
        "participant_id": [1, 2, 3, 4, 5],
        "topic": ["Topic A", "Topic A", "Topic A", "Topic B", "Topic B"],
        "opinion": ["First", "Second", "Third", "B First", "B Second"],
        "quote": ["q1", "q2", "q3", "q4", "q5"],
    })
    result_df = asyncio.run(
        proposition_generator.analyze_and_allocate_by_opinion(
            df_r1,
            pd.DataFrame(),
            "topic",
            "opinion",
            num_propositions_to_allocate=0,
            make_every_opinion_same=False,
        )
    )
    self.assertEqual(
        list(zip(result_df["topic"], result_df["opinion"])),
        [
            ("Topic B", "B First"),
            ("Topic B", "B Second"),
            ("Topic A", "First"),
            ("Topic A", "Second"),
            ("Topic A", "Third"),
        ],
    )
    self.assertTrue((result_df["allocations"] == 0).all())

  def _setup_main_mocks(
      self,
      mock_genai_model,
      mock_analyze,
      with_reasoning=True,
  ):
    """Helper function to set up common mocks for main tests."""
    mock_analyze.return_value = pd.DataFrame({
        "topic": ["Topic A", "Topic A", "Topic B", "Topic C", "Other"],
        "opinion": [
            "Opinion A1",
            "Opinion A2",
            "Opinion B1",
            "Opinion C1",
            "Some other opinion",
        ],
        "r1_df": [self.mock_r1_df_content] * 5,
        "r2_df": [pd.DataFrame()] * 5,
        "allocations": [5] * 5,
    })

    mock_model_instance = mock.MagicMock()

    async def mock_async_function(*args, **kwargs):
      # args[0] is all_prompts
      # args[1] is the parser function
      parser = args[1]
      if parser == prompts_util.parse_proposition_response_json_reasoning:
        propositions = [
            pd.DataFrame(
                {"proposition": [f"prop {i}"], "reasoning": [f"reason {i}"]}
            )
            for i in range(len(args[0]))
        ]
      else:
        propositions = [
            pd.DataFrame({"proposition": [f"prop {i}"]})
            for i in range(len(args[0]))
        ]

      response_df = pd.DataFrame({
          "topic": mock_analyze.return_value["topic"],
          "opinion": mock_analyze.return_value["opinion"],
          "propositions": propositions,
          "total_token_used": [100] * len(args[0]),
          "prompt_token_count": [90] * len(args[0]),
          "candidates_token_count": [1] * len(args[0]),
          "tool_use_prompt_token_count": [7] * len(args[0]),
          "thoughts_token_count": [2] * len(args[0]),
      })
      stats_df = pd.DataFrame({"combined_tokens": [100 * len(args[0])]})
      return (response_df, stats_df, 0.0, 1.0)

    mock_model_instance.process_prompts_concurrently.side_effect = (
        mock_async_function
    )
    mock_model_instance.estimate_token_count_needed.return_value = 100
    mock_genai_model.return_value = mock_model_instance
    return mock_model_instance

  @mock.patch(
      "src.propositions.proposition_generator.analyze_and_allocate_by_opinion"
  )
  @mock.patch("src.propositions.proposition_generator.model_factory.get_model")
  @mock.patch("src.propositions.world_model_util.save_dataframe_to_pickle")
  @mock.patch("src.propositions.world_model_util.save_propositions_as_csv")
  @mock.patch("src.propositions.world_model_util.read_csv_to_dataframe")
  @mock.patch(
      "src.propositions.input_csv_validation.is_r1_df_missing_required_column",
      return_value=None,
  )
  @mock.patch(
      "src.propositions.input_csv_validation.is_r2_df_missing_required_column",
      return_value=None,
  )
  def test_main_split_by_opinion_no_reasoning(
      self,
      mock_is_r2_valid,
      mock_is_r1_valid,
      mock_read_csv,
      mock_save_csv,
      mock_save_pickle,
      mock_genai_model,
      mock_analyze_opinion,
  ):
    """Tests the main function with split_by='opinion' and no reasoning."""
    mock_read_csv.side_effect = [self.df_r1, self.df_r2]
    mock_model_instance = self._setup_main_mocks(
        mock_genai_model,
        mock_analyze_opinion,
        with_reasoning=False,
    )

    test_args = [
        "proposition_generator.py",
        "--r1_input_file",
        self.r1_file,
        "--r2_input_file",
        self.r2_file,
        "--output_dir",
        self.output_dir,
        "--gemini_api_key",
        "test_key",
    ]
    with mock.patch.object(sys, "argv", test_args):
      asyncio.run(proposition_generator.main())

    self.assertEqual(mock_read_csv.call_count, 2)
    mock_analyze_opinion.assert_called_once()
    mock_genai_model.assert_called_once_with(
        gemini_api_key="test_key", model_name="gemini-3.5-flash"
    )
    self.assertEqual(
        mock_model_instance.estimate_token_count_needed.call_count, 5
    )
    mock_model_instance.process_prompts_concurrently.assert_called_once()
    # Check that the correct parser was passed
    parser_arg = mock_model_instance.process_prompts_concurrently.call_args[0][
        1
    ]
    self.assertEqual(parser_arg, prompts_util.parse_proposition_response_json)
    mock_save_pickle.assert_called_once()
    mock_save_csv.assert_called_with(
        df=mock.ANY,
        file_path=mock.ANY,
        reasoning=False,
        has_eval_data=False,
    )
    final_df = mock_save_pickle.call_args[0][0]
    self.assertNotIn("reasoning", final_df["propositions"].iloc[0].columns)
    # Check that "Opinion A1" was added to the propositions for that row
    opinion_a1_props = final_df[final_df["opinion"] == "Opinion A1"][
        "propositions"
    ].iloc[0]
    self.assertIn("Opinion A1", opinion_a1_props["proposition"].values)

  @mock.patch(
      "src.propositions.proposition_generator.analyze_and_allocate_by_opinion"
  )
  @mock.patch("src.propositions.proposition_generator.model_factory.get_model")
  @mock.patch("src.propositions.world_model_util.save_dataframe_to_pickle")
  @mock.patch("src.propositions.world_model_util.save_propositions_as_csv")
  @mock.patch("src.propositions.world_model_util.read_csv_to_dataframe")
  @mock.patch(
      "src.propositions.input_csv_validation.is_r1_df_missing_required_column",
      return_value=None,
  )
  @mock.patch(
      "src.propositions.input_csv_validation.is_r2_df_missing_required_column",
      return_value=None,
  )
  def test_main_no_r2_file(
      self,
      mock_is_r2_valid,
      mock_is_r1_valid,
      mock_read_csv,
      mock_save_csv,
      mock_save_pickle,
      mock_genai_model,
      mock_analyze_opinion,
  ):
    """Tests the main function when no r2 file is provided."""
    mock_read_csv.return_value = self.df_r1
    self._setup_main_mocks(mock_genai_model, mock_analyze_opinion)

    test_args = [
        "proposition_generator.py",
        "--r1_input_file",
        self.r1_file,
        "--output_dir",
        self.output_dir,
        "--gemini_api_key",
        "test_key",
        "--reasoning",
    ]
    with mock.patch.object(sys, "argv", test_args):
      asyncio.run(proposition_generator.main())

    mock_read_csv.assert_called_once_with(self.r1_file)
    mock_is_r1_valid.assert_called_once()
    mock_is_r2_valid.assert_not_called()
    mock_analyze_opinion.assert_called_once()
    mock_save_pickle.assert_called_once()

  @mock.patch(
      "src.propositions.proposition_generator.analyze_and_allocate_by_opinion"
  )
  @mock.patch("src.propositions.proposition_generator.model_factory.get_model")
  @mock.patch("src.propositions.world_model_util.save_dataframe_to_pickle")
  @mock.patch("src.propositions.world_model_util.save_propositions_as_csv")
  @mock.patch("src.propositions.world_model_util.read_csv_to_dataframe")
  @mock.patch(
      "src.propositions.input_csv_validation.is_r1_df_missing_required_column",
      return_value=None,
  )
  @mock.patch(
      "src.propositions.input_csv_validation.is_r2_df_missing_required_column",
      return_value=None,
  )
  def test_main_optimization_prop_count_0(
      self,
      mock_is_r2_valid,
      mock_is_r1_valid,
      mock_read_csv,
      mock_save_csv,
      mock_save_pickle,
      mock_genai_model,
      mock_analyze_opinion,
  ):
    """Tests the optimization when prop_count=0 and include_opinion=True."""
    del mock_is_r2_valid, mock_is_r1_valid, mock_save_csv
    mock_read_csv.return_value = self.df_r1
    mock_model_instance = self._setup_main_mocks(
        mock_genai_model, mock_analyze_opinion
    )

    test_args = [
        "proposition_generator.py",
        "--r1_input_file",
        self.r1_file,
        "--output_dir",
        self.output_dir,
        "--gemini_api_key",
        "test_key",
        "--prop_count=0",
        "--include_opinion",  # Default is True, but being explicit
    ]
    with mock.patch.object(sys, "argv", test_args):
      asyncio.run(proposition_generator.main())

    # Verify model was NOT called
    mock_model_instance.process_prompts_concurrently.assert_not_called()

    # Verify results still saved (programmatically generated)
    mock_save_pickle.assert_called_once()
    final_df = mock_save_pickle.call_args[0][0]

    # Verify original opinion is in the output
    opinion_val = "Opinion A1"
    opinion_props = final_df[final_df["opinion"] == opinion_val][
        "propositions"
    ].iloc[0]
    self.assertIn(opinion_val, opinion_props["proposition"].values)

  @mock.patch(
      "src.propositions.proposition_generator.analyze_and_allocate_by_opinion"
  )
  @mock.patch("src.propositions.proposition_generator.model_factory.get_model")
  @mock.patch("src.propositions.world_model_util.save_dataframe_to_pickle")
  @mock.patch("src.propositions.world_model_util.save_propositions_as_csv")
  @mock.patch("src.propositions.world_model_util.read_csv_to_dataframe")
  @mock.patch(
      "src.propositions.input_csv_validation.is_r1_df_missing_required_column",
      return_value=None,
  )
  @mock.patch(
      "src.propositions.input_csv_validation.is_r2_df_missing_required_column",
      return_value=None,
  )
  def test_main_include_opinion_false(
      self,
      mock_is_r2_valid,
      mock_is_r1_valid,
      mock_read_csv,
      mock_save_csv,
      mock_save_pickle,
      mock_genai_model,
      mock_analyze_opinion,
  ):
    """Tests that opinion is NOT enforced when include_opinion=False."""
    mock_read_csv.return_value = self.df_r1
    mock_model_instance = self._setup_main_mocks(
        mock_genai_model, mock_analyze_opinion
    )

    # Setup the mock to return propositions that DO NOT include the original opinion
    # _setup_main_mocks puts "prop 0" .. into results, which won't match "Opinion A1" etc.
    # So we don't need to change the mock return value, just assert on it.

    test_args = [
        "proposition_generator.py",
        "--r1_input_file",
        self.r1_file,
        "--output_dir",
        self.output_dir,
        "--gemini_api_key",
        "test_key",
        "--no-include_opinion",
    ]
    with mock.patch.object(sys, "argv", test_args):
      asyncio.run(proposition_generator.main())

    # Verify model WAS called
    mock_model_instance.process_prompts_concurrently.assert_called_once()

    mock_save_pickle.assert_called_once()
    final_df = mock_save_pickle.call_args[0][0]

    # Verify original opinion (Opinion A1) was NOT added to the propositions
    opinion_val = "Opinion A1"
    opinion_props = final_df[final_df["opinion"] == opinion_val][
        "propositions"
    ].iloc[0]
    self.assertNotIn(opinion_val, opinion_props["proposition"].values)

  @mock.patch(
      "src.propositions.proposition_generator.analyze_and_allocate_by_opinion"
  )
  @mock.patch("src.propositions.proposition_generator.model_factory.get_model")
  @mock.patch("src.propositions.world_model_util.save_dataframe_to_pickle")
  @mock.patch("src.propositions.world_model_util.save_propositions_as_csv")
  @mock.patch("src.propositions.world_model_util.read_csv_to_dataframe")
  @mock.patch(
      "src.propositions.input_csv_validation.is_r1_df_missing_required_column",
      return_value=None,
  )
  @mock.patch(
      "src.propositions.input_csv_validation.is_r2_df_missing_required_column",
      return_value=None,
  )
  def test_main_populates_propositions_from_result_column(
      self,
      mock_is_r2_valid,
      mock_is_r1_valid,
      mock_read_csv,
      mock_save_csv,
      mock_save_pickle,
      mock_get_model,
      mock_analyze_opinion,
  ):
    """Tests deriving propositions from 'result' when model omits 'propositions'."""
    mock_read_csv.return_value = self.df_r1
    mock_model_instance = self._setup_main_mocks(
        mock_get_model, mock_analyze_opinion
    )

    async def mock_result_only_response(prompts, parser, *args, **kwargs):
      del parser, args, kwargs
      results = [
          pd.DataFrame({"proposition": [f"prop {i}"]})
          if i > 0
          else {"error": "Failed after 3 attempts"}
          for i in range(len(prompts))
      ]
      response_df = pd.DataFrame({
          "topic": [p["topic"] for p in prompts],
          "opinion": [p["opinion"] for p in prompts],
          "allocations": [p["allocations"] for p in prompts],
          "result": results,
          "total_token_used": [100] * len(prompts),
          "prompt_token_count": [90] * len(prompts),
          "candidates_token_count": [1] * len(prompts),
          "tool_use_prompt_token_count": [0] * len(prompts),
          "thoughts_token_count": [0] * len(prompts),
      })
      stats_df = pd.DataFrame({"combined_tokens": [100 * len(prompts)]})
      return (response_df, stats_df, 0.0, 1.0)

    mock_model_instance.process_prompts_concurrently.side_effect = (
        mock_result_only_response
    )

    test_args = [
        "proposition_generator.py",
        "--r1_input_file",
        self.r1_file,
        "--output_dir",
        self.output_dir,
        "--gemini_api_key",
        "test_key",
    ]
    with mock.patch.object(sys, "argv", test_args):
      asyncio.run(proposition_generator.main())

    final_df = mock_save_pickle.call_args[0][0]
    self.assertIn("propositions", final_df.columns)
    for props_df in final_df["propositions"]:
      self.assertIsInstance(props_df, pd.DataFrame)
      self.assertIn("proposition", props_df.columns)

  @mock.patch("src.propositions.proposition_generator.model_factory.get_model")
  @mock.patch("src.propositions.world_model_util.save_dataframe_to_pickle")
  @mock.patch("src.propositions.world_model_util.save_propositions_as_csv")
  @mock.patch("src.propositions.world_model_util.read_csv_to_dataframe")
  @mock.patch(
      "src.propositions.input_csv_validation.is_r1_df_missing_required_column",
      return_value=None,
  )
  def test_main_merges_shared_opinions_by_topic_and_opinion(
      self,
      mock_is_r1_valid,
      mock_read_csv,
      mock_save_csv,
      mock_save_pickle,
      mock_get_model,
  ):
    """Tests main merges identical opinions across topics without colliding."""
    del mock_is_r1_valid, mock_save_csv
    mock_read_csv.return_value = pd.DataFrame({
        "participant_id": [1, 2, 3, 4],
        "topic": ["Topic A", "Topic B", "Topic A", "Topic B"],
        "opinion": ["Other", "Other", "Shared Label", "Shared Label"],
        "quote": ["a_other", "b_other", "a_shared", "b_shared"],
    })

    mock_model_instance = mock.MagicMock()
    mock_model_instance.estimate_token_count_needed.return_value = 50

    async def mock_process(prompts, parser, *args, **kwargs):
      del parser, args, kwargs
      response_df = pd.DataFrame({
          "topic": [p["topic"] for p in prompts],
          "opinion": [p["opinion"] for p in prompts],
          "propositions": [
              pd.DataFrame(
                  {"proposition": [f"Prop for {p['topic']}::{p['opinion']}"]}
              )
              for p in prompts
          ],
          "total_token_used": [10] * len(prompts),
          "prompt_token_count": [8] * len(prompts),
          "candidates_token_count": [2] * len(prompts),
          "tool_use_prompt_token_count": [0] * len(prompts),
          "thoughts_token_count": [0] * len(prompts),
      })
      stats_df = pd.DataFrame({"combined_tokens": [50 * len(prompts)]})
      return (response_df, stats_df, 0.0, 1.0)

    mock_model_instance.process_prompts_concurrently.side_effect = mock_process
    mock_get_model.return_value = mock_model_instance

    test_args = [
        "proposition_generator.py",
        "--r1_input_file",
        self.r1_file,
        "--output_dir",
        self.output_dir,
        "--gemini_api_key",
        "test_key",
        "--include_other_opinions",
        "--no-include_opinion",
    ]
    with mock.patch.object(sys, "argv", test_args):
      asyncio.run(proposition_generator.main())

    final_df = mock_save_pickle.call_args[0][0]
    self.assertEqual(len(final_df), 4)
    expected_pairs = [
        ("Topic A", "Other"),
        ("Topic B", "Other"),
        ("Topic A", "Shared Label"),
        ("Topic B", "Shared Label"),
    ]
    self.assertCountEqual(
        list(zip(final_df["topic"], final_df["opinion"])), expected_pairs
    )
    for topic, opinion in expected_pairs:
      row = final_df[
          (final_df["topic"] == topic) & (final_df["opinion"] == opinion)
      ].iloc[0]
      self.assertEqual(
          row["propositions"]["proposition"].tolist(),
          [f"Prop for {topic}::{opinion}"],
      )

  @mock.patch("src.propositions.proposition_generator.model_factory.get_model")
  @mock.patch("src.propositions.world_model_util.save_dataframe_to_pickle")
  @mock.patch("src.propositions.world_model_util.save_propositions_as_csv")
  @mock.patch("src.propositions.world_model_util.read_csv_to_dataframe")
  @mock.patch(
      "src.propositions.input_csv_validation.is_r1_df_missing_required_column",
      return_value=None,
  )
  def test_main_optimization_prop_count_0_preserves_topic(
      self,
      mock_is_r1_valid,
      mock_read_csv,
      mock_save_csv,
      mock_save_pickle,
      mock_get_model,
  ):
    """Tests prop_count=0 fast path preserves topic without merge collision."""
    del mock_is_r1_valid, mock_save_csv
    mock_read_csv.return_value = pd.DataFrame({
        "participant_id": [1, 2, 3],
        "topic": ["Topic A", "Topic B", "Topic A"],
        "opinion": ["Other", "Other", "Opinion A1"],
        "quote": ["a_other", "b_other", "a1"],
    })

    test_args = [
        "proposition_generator.py",
        "--r1_input_file",
        self.r1_file,
        "--output_dir",
        self.output_dir,
        "--gemini_api_key",
        "test_key",
        "--prop_count=0",
        "--include_opinion",
        "--include_other_opinions",
    ]
    with mock.patch.object(sys, "argv", test_args):
      asyncio.run(proposition_generator.main())

    mock_get_model.assert_not_called()
    final_df = mock_save_pickle.call_args[0][0]
    self.assertEqual(len(final_df), 3)
    expected_pairs = [
        ("Topic A", "Other"),
        ("Topic B", "Other"),
        ("Topic A", "Opinion A1"),
    ]
    self.assertCountEqual(
        list(zip(final_df["topic"], final_df["opinion"])), expected_pairs
    )
    for topic, opinion in expected_pairs:
      row = final_df[
          (final_df["topic"] == topic) & (final_df["opinion"] == opinion)
      ].iloc[0]
      self.assertEqual(row["propositions"]["proposition"].tolist(), [opinion])
      self.assertEqual(row["r1_df"]["topic"].unique().tolist(), [topic])

  @mock.patch("src.propositions.proposition_generator.model_factory.get_model")
  @mock.patch("src.propositions.world_model_util.save_dataframe_to_pickle")
  @mock.patch("src.propositions.world_model_util.save_propositions_as_csv")
  @mock.patch("src.propositions.world_model_util.read_csv_to_dataframe")
  @mock.patch(
      "src.propositions.input_csv_validation.is_r1_df_missing_required_column",
      return_value=None,
  )
  def test_main_uses_env_api_key_and_max_concurrent_calls(
      self,
      mock_is_r1_valid,
      mock_read_csv,
      mock_save_csv,
      mock_save_pickle,
      mock_get_model,
  ):
    """Tests env GEMINI_API_KEY fallback and --max_concurrent_calls."""
    del mock_is_r1_valid, mock_save_csv, mock_save_pickle
    mock_read_csv.return_value = self.df_r1
    mock_model_instance = mock.MagicMock()
    mock_model_instance.estimate_token_count_needed.return_value = 50
    mock_model_instance.process_prompts_concurrently = mock.AsyncMock(
        return_value=(
            pd.DataFrame({
                "topic": ["Topic A"],
                "opinion": ["Opinion 1"],
                "propositions": [pd.DataFrame({"proposition": ["P1"]})],
                "total_token_used": [10],
                "prompt_token_count": [8],
                "candidates_token_count": [2],
                "tool_use_prompt_token_count": [0],
                "thoughts_token_count": [0],
            }),
            pd.DataFrame({"combined_tokens": [50]}),
            0.0,
            1.0,
        )
    )
    mock_get_model.return_value = mock_model_instance

    test_args = [
        "proposition_generator.py",
        "--r1_input_file",
        self.r1_file,
        "--output_dir",
        self.output_dir,
        "--max_concurrent_calls",
        "2",
    ]
    with mock.patch.dict(
        os.environ,
        {"GEMINI_API_KEY": "env_key", "MODEL_ENDPOINT_TYPE": "google_genai"},
        clear=False,
    ), mock.patch.object(sys, "argv", test_args):
      asyncio.run(proposition_generator.main())

    mock_get_model.assert_called_once_with(
        gemini_api_key="env_key", model_name="gemini-3.5-flash"
    )
    self.assertEqual(
        mock_model_instance.process_prompts_concurrently.call_args.args[2], 2
    )

  @mock.patch("src.propositions.proposition_generator.model_factory.get_model")
  @mock.patch("src.propositions.world_model_util.save_dataframe_to_pickle")
  @mock.patch("src.propositions.world_model_util.save_propositions_as_csv")
  @mock.patch("src.propositions.world_model_util.read_csv_to_dataframe")
  @mock.patch(
      "src.propositions.input_csv_validation.is_r1_df_missing_required_column",
      return_value=None,
  )
  def test_main_allows_missing_api_key_for_openai_compatible_endpoint(
      self,
      mock_is_r1_valid,
      mock_read_csv,
      mock_save_csv,
      mock_save_pickle,
      mock_get_model,
  ):
    """Tests open-model endpoints run without GEMINI_API_KEY."""
    del mock_is_r1_valid, mock_save_csv, mock_save_pickle
    mock_read_csv.return_value = self.df_r1
    mock_model_instance = mock.MagicMock()
    mock_model_instance.estimate_token_count_needed.return_value = 50
    mock_model_instance.process_prompts_concurrently = mock.AsyncMock(
        return_value=(
            pd.DataFrame({
                "topic": ["Topic A"],
                "opinion": ["Opinion 1"],
                "propositions": [pd.DataFrame({"proposition": ["P1"]})],
                "total_token_used": [10],
                "prompt_token_count": [8],
                "candidates_token_count": [2],
                "tool_use_prompt_token_count": [0],
                "thoughts_token_count": [0],
            }),
            pd.DataFrame({"combined_tokens": [50]}),
            0.0,
            1.0,
        )
    )
    mock_get_model.return_value = mock_model_instance

    test_args = [
        "proposition_generator.py",
        "--r1_input_file",
        self.r1_file,
        "--output_dir",
        self.output_dir,
        "--model_name",
        "gemma4:26b",
    ]
    env_without_key = {
        k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"
    }
    env_without_key["MODEL_ENDPOINT_TYPE"] = "openai_api_compatible"
    with mock.patch.dict(
        os.environ, env_without_key, clear=True
    ), mock.patch.object(sys, "argv", test_args):
      asyncio.run(proposition_generator.main())

    mock_get_model.assert_called_once_with(
        gemini_api_key=None, model_name="gemma4:26b"
    )

  @mock.patch("src.propositions.world_model_util.read_csv_to_dataframe")
  @mock.patch(
      "src.propositions.input_csv_validation.is_r1_df_missing_required_column",
      return_value=None,
  )
  def test_main_raises_when_google_genai_api_key_missing(
      self, mock_is_r1_valid, mock_read_csv
  ):
    """Tests ValueError when GEMINI_API_KEY is missing for google_genai."""
    del mock_is_r1_valid
    mock_read_csv.return_value = self.df_r1
    test_args = [
        "proposition_generator.py",
        "--r1_input_file",
        self.r1_file,
        "--output_dir",
        self.output_dir,
    ]
    env_without_key = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "GEMINI_API_KEY",
            "MODEL_ENDPOINT_TYPE",
            "GOOGLE_GENAI_USE_VERTEXAI",
        )
    }
    with mock.patch.dict(
        os.environ, env_without_key, clear=True
    ), mock.patch.object(sys, "argv", test_args):
      with self.assertRaisesRegex(ValueError, "Gemini API key not provided"):
        asyncio.run(proposition_generator.main())

  @mock.patch("src.propositions.proposition_generator.model_factory.get_model")
  @mock.patch("src.propositions.world_model_util.save_dataframe_to_pickle")
  @mock.patch("src.propositions.world_model_util.save_propositions_as_csv")
  @mock.patch("src.propositions.world_model_util.read_csv_to_dataframe")
  @mock.patch(
      "src.propositions.input_csv_validation.is_r1_df_missing_required_column",
      return_value=None,
  )
  def test_main_allows_missing_api_key_for_vertexai_adc(
      self,
      mock_is_r1_valid,
      mock_read_csv,
      mock_save_csv,
      mock_save_pickle,
      mock_get_model,
  ):
    """Tests google_genai allows missing API key when Vertex AI is enabled."""
    del mock_is_r1_valid, mock_save_csv, mock_save_pickle
    mock_read_csv.return_value = self.df_r1
    mock_model_instance = mock.MagicMock()
    mock_model_instance.estimate_token_count_needed.return_value = 50
    mock_model_instance.process_prompts_concurrently = mock.AsyncMock(
        return_value=(
            pd.DataFrame({
                "topic": ["Topic A"],
                "opinion": ["Opinion 1"],
                "propositions": [pd.DataFrame({"proposition": ["P1"]})],
                "total_token_used": [10],
                "prompt_token_count": [8],
                "candidates_token_count": [2],
                "tool_use_prompt_token_count": [0],
                "thoughts_token_count": [0],
            }),
            pd.DataFrame({"combined_tokens": [50]}),
            0.0,
            1.0,
        )
    )
    mock_get_model.return_value = mock_model_instance

    test_args = [
        "proposition_generator.py",
        "--r1_input_file",
        self.r1_file,
        "--output_dir",
        self.output_dir,
    ]
    with mock.patch.dict(
        os.environ, {"GOOGLE_GENAI_USE_VERTEXAI": "true"}, clear=True
    ), mock.patch.object(sys, "argv", test_args):
      asyncio.run(proposition_generator.main())

    mock_get_model.assert_called_once_with(
        gemini_api_key=None, model_name="gemini-3.5-flash"
    )

  @mock.patch(
      "src.propositions.proposition_generator.analyze_and_allocate_by_opinion"
  )
  @mock.patch("src.propositions.proposition_generator.model_factory.get_model")
  @mock.patch("src.propositions.world_model_util.save_dataframe_to_pickle")
  @mock.patch("src.propositions.world_model_util.save_propositions_as_csv")
  @mock.patch("src.propositions.world_model_util.read_csv_to_dataframe")
  @mock.patch(
      "src.propositions.input_csv_validation.is_r1_df_missing_required_column",
      return_value=None,
  )
  def test_main_prop_count_1_include_opinion_calls_model(
      self,
      mock_is_r1_valid,
      mock_read_csv,
      mock_save_csv,
      mock_save_pickle,
      mock_get_model,
      mock_analyze_opinion,
  ):
    """Tests prop_count=1 with include_opinion=True requests 1 new statement."""
    del mock_is_r1_valid, mock_save_csv, mock_save_pickle
    mock_read_csv.return_value = self.df_r1
    mock_model_instance = self._setup_main_mocks(
        mock_get_model, mock_analyze_opinion
    )

    test_args = [
        "proposition_generator.py",
        "--r1_input_file",
        self.r1_file,
        "--output_dir",
        self.output_dir,
        "--gemini_api_key",
        "test_key",
        "--prop_count=1",
        "--include_opinion",
    ]
    with mock.patch.object(sys, "argv", test_args):
      asyncio.run(proposition_generator.main())

    mock_model_instance.process_prompts_concurrently.assert_called_once()
    all_prompts = mock_model_instance.process_prompts_concurrently.call_args[0][
        0
    ]
    self.assertTrue(all_prompts)
    for item in all_prompts:
      self.assertIn("maximum of `1` **new** statements", item["prompt"])

  def test_main_rejects_invalid_prop_count(self):
    """Tests negative prop_count or 0 without include_opinion raises."""
    cases = [
        ["--prop_count=-1", "--include_opinion"],
        ["--prop_count=0", "--no-include_opinion"],
    ]
    for extra_args in cases:
      with self.subTest(extra_args=extra_args):
        test_args = [
            "proposition_generator.py",
            "--r1_input_file",
            self.r1_file,
            "--output_dir",
            self.output_dir,
            *extra_args,
        ]
        with mock.patch.object(sys, "argv", test_args):
          with self.assertRaisesRegex(ValueError, "--prop_count"):
            asyncio.run(proposition_generator.main())

  def test_generate_propositions_requires_model_when_not_verbatim_only(self):
    """Tests generate_propositions validates prop_count and model."""
    r1_df = pd.DataFrame([
        {
            "participant_id": "p01",
            "topic": "Topic A",
            "opinion": "Opinion A1",
            "quote": "Quote 1",
        },
        {
            "participant_id": "p02",
            "topic": "Topic B",
            "opinion": "Opinion B1",
            "quote": "Quote 2",
        },
    ])
    with self.assertRaisesRegex(ValueError, "model must be provided"):
      asyncio.run(
          proposition_generator.generate_propositions(
              r1_df, model=None, prop_count=1, include_opinion=True
          )
      )
    with self.assertRaisesRegex(ValueError, "prop_count"):
      asyncio.run(
          proposition_generator.generate_propositions(
              r1_df, model=None, prop_count=0, include_opinion=False
          )
      )

  def test_generate_propositions_tracks_pre_backfill_parsed_output(self):
    """Tests has_parsed_llm_output distinguishes LLM parses from backfill."""
    r1_df = pd.DataFrame([
        {
            "participant_id": "p01",
            "topic": "Topic A",
            "opinion": "Opinion A1",
            "quote": "Quote 1",
        },
        {
            "participant_id": "p02",
            "topic": "Topic B",
            "opinion": "Opinion B1",
            "quote": "Quote 2",
        },
    ])
    mock_model = mock.MagicMock()
    mock_model.estimate_token_count_needed.return_value = 40

    async def _mock_process(prompts, parser, *args, **kwargs):
      del parser, args, kwargs
      # First group returns valid verbatim-only output; second fails/empty.
      response_df = pd.DataFrame({
          "topic": [p["topic"] for p in prompts],
          "opinion": [p["opinion"] for p in prompts],
          "propositions": [
              pd.DataFrame({"proposition": [prompts[0]["opinion"]]}),
              pd.DataFrame(columns=["proposition"]),
          ],
          "total_token_used": [10, 0],
          "prompt_token_count": [8, 0],
          "candidates_token_count": [2, 0],
          "tool_use_prompt_token_count": [0, 0],
          "thoughts_token_count": [0, 0],
      })
      stats_df = pd.DataFrame({
          "combined_tokens": [40, 40],
          "is_success": [True, False],
      })
      return response_df, stats_df, 0.0, 1.0

    mock_model.process_prompts_concurrently.side_effect = _mock_process
    merged_df, _ = asyncio.run(
        proposition_generator.generate_propositions(
            r1_df, model=mock_model, prop_count=2, include_opinion=True
        )
    )
    by_opinion = dict(
        zip(merged_df["opinion"], merged_df["has_parsed_llm_output"])
    )
    # Topic B is sorted before Topic A in analyze_and_allocate_by_opinion.
    first_op = merged_df.iloc[0]["opinion"]
    second_op = merged_df.iloc[1]["opinion"]
    self.assertTrue(by_opinion[first_op])
    self.assertFalse(by_opinion[second_op])
    # include_opinion=True still backfilled the failed group's verbatim opinion.
    failed_props = merged_df[merged_df["opinion"] == second_op][
        "propositions"
    ].iloc[0]
    self.assertEqual(failed_props["proposition"].tolist(), [second_op])

    # Fast path (prop_count=0, include_opinion=True) sets True without LLM.
    fast_df, _ = asyncio.run(
        proposition_generator.generate_propositions(
            r1_df, model=None, prop_count=0, include_opinion=True
        )
    )
    self.assertTrue(fast_df["has_parsed_llm_output"].all())

  def test_generate_propositions_treats_null_only_rows_as_unparsed(self):
    """Tests None/NaN propositions do not count as parsed LLM output."""
    r1_df = pd.DataFrame([
        {
            "participant_id": "p01",
            "topic": "Topic A",
            "opinion": "Opinion A1",
            "quote": "Quote 1",
        },
        {
            "participant_id": "p02",
            "topic": "Topic B",
            "opinion": "Opinion B1",
            "quote": "Quote 2",
        },
    ])
    mock_model = mock.MagicMock()
    mock_model.estimate_token_count_needed.return_value = 40

    async def _mock_process(prompts, parser, *args, **kwargs):
      del parser, args, kwargs
      response_df = pd.DataFrame({
          "topic": [p["topic"] for p in prompts],
          "opinion": [p["opinion"] for p in prompts],
          "propositions": [
              pd.DataFrame({"proposition": [None, float("nan"), "   "]}),
              pd.DataFrame({"proposition": [None, "Valid statement."]}),
          ],
          "total_token_used": [10, 10],
          "prompt_token_count": [8, 8],
          "candidates_token_count": [2, 2],
          "tool_use_prompt_token_count": [0, 0],
          "thoughts_token_count": [0, 0],
      })
      stats_df = pd.DataFrame({
          "combined_tokens": [40, 40],
          "is_success": [True, True],
      })
      return response_df, stats_df, 0.0, 1.0

    mock_model.process_prompts_concurrently.side_effect = _mock_process
    merged_df, _ = asyncio.run(
        proposition_generator.generate_propositions(
            r1_df, model=mock_model, prop_count=2, include_opinion=True
        )
    )
    by_opinion = dict(
        zip(merged_df["opinion"], merged_df["has_parsed_llm_output"])
    )
    first_op = merged_df.iloc[0]["opinion"]
    second_op = merged_df.iloc[1]["opinion"]
    self.assertFalse(by_opinion[first_op])
    self.assertTrue(by_opinion[second_op])


if __name__ == "__main__":
  unittest.main()
