"""Tests for src.simulated_jury.main."""

import logging
import os
import tempfile
import unittest
from unittest import mock

import pandas as pd

from src.models import fake_base_model
from src.simulated_jury import main
from src.simulated_jury import simulated_jury
from src.social_choice import bridging


class ArgParsingAndConfigTest(unittest.TestCase):
  """Tests non-trivial CLI argument parsing and config normalization."""

  def setUp(self):
    super().setUp()
    self.temp_dir = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp_dir.cleanup)

  def test_config_from_args_resolves_batch_size_context_and_bridging(self):
    context_file = os.path.join(self.temp_dir.name, "context.txt")
    with open(context_file, "w") as context_fp:
      context_fp.write("  Evaluate as municipal proposals.  \n")

    args = main.build_arg_parser().parse_args([
        "--participants_csv",
        "participants.csv",
        "--statements_csv",
        "statements.csv",
        "--output_csv",
        "output.csv",
        "--cached_approval_matrix",
        "cached_matrix.csv",
        "--output_approval_matrix_csv",
        "approval_matrix.csv",
        "--batch_size",
        "7",
        "--max_concurrent_calls",
        "42",
        "--additional_context_file",
        context_file,
        "--segment_columns",
        "seg_a,seg_b",
        "--bridging_metric",
        "gic_geomean",
        "--min_segment_size",
        "5",
        "--include_segment_rates",
        "--percent",
    ])
    config = main.config_from_args(args)

    self.assertEqual(args.model_name, main.DEFAULT_MODEL_NAME)
    self.assertEqual(args.cached_approval_matrix, "cached_matrix.csv")
    self.assertEqual(args.output_approval_matrix_csv, "approval_matrix.csv")
    self.assertIsNone(config.approval_scale)
    self.assertEqual(config.approval_batch_size, 7)
    self.assertEqual(config.max_concurrent_calls, 42)
    self.assertEqual(
        config.additional_context, "Evaluate as municipal proposals."
    )
    self.assertEqual(
        config.bridging_config,
        bridging.BridgingConfig(
            segment_column=None,
            segment_columns=("seg_a", "seg_b"),
            metric="gic_geomean",
            min_segment_size=5,
        ),
    )
    self.assertTrue(config.include_segment_rates)
    self.assertTrue(config.percent)
    self.assertFalse(main.SimulatedJuryConfig().include_segment_rates)

  def test_config_from_args_excludes_output_language(self):
    parser = main.build_arg_parser()
    with self.assertRaises(SystemExit):
      parser.parse_args([
          "--participants_csv",
          "participants.csv",
          "--statements_csv",
          "statements.csv",
          "--output_csv",
          "output.csv",
          "--output_language",
          "Spanish",
      ])

    args = parser.parse_args([
        "--participants_csv",
        "participants.csv",
        "--statements_csv",
        "statements.csv",
        "--output_csv",
        "output.csv",
        "--additional_context",
        "City budget framing.",
    ])
    with mock.patch.dict(os.environ, {"OUTPUT_LANGUAGE": "Spanish"}):
      config = main.config_from_args(args)
    self.assertEqual(config.additional_context, "City budget framing.")


class RunAnalysisTest(unittest.IsolatedAsyncioTestCase):
  """Tests `main.run_analysis` and `main.run_from_csv` with `FakeBaseModel`."""

  def setUp(self):
    super().setUp()
    # Other test modules disable logging at import time; assertLogs needs it.
    previous_disable = logging.root.manager.disable
    logging.disable(logging.NOTSET)
    self.addCleanup(logging.disable, previous_disable)
    self.participants_df = pd.DataFrame({"participant_id": ["p1", "p2"]})
    self.statements_df = pd.DataFrame({"statement": ["A", "B"]})
    self.fake_model = fake_base_model.FakeBaseModel()

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_analysis_approval(self, mock_run):
    mock_run.return_value = (
        pd.DataFrame([
            {
                "data_row": {"participant_id": "p1"},
                "result": {"A": True, "B": False},
            },
            {
                "data_row": {"participant_id": "p2"},
                "result": {"A": True, "B": True},
            },
        ]),
        {},
    )

    df = await main.run_analysis(
        self.participants_df,
        self.statements_df,
        model=self.fake_model,
        config=main.SimulatedJuryConfig(percent=True),
    )

    _, kwargs = mock_run.call_args
    self.assertIs(kwargs["model"], self.fake_model)
    self.assertEqual(kwargs["batch_size"], 5)
    self.assertIsNone(kwargs["approval_scale"])
    self.assertIsNone(kwargs["max_concurrent_calls"])

    self.assertEqual(df.shape[0], 2)
    self.assertIn("agree_rate", df.columns)
    self.assertNotIn("agree_rate", self.statements_df.columns)

    row_a = df[df["statement"] == "A"].iloc[0]
    row_b = df[df["statement"] == "B"].iloc[0]
    self.assertEqual(row_a["agree_rate"], "100.0%")
    self.assertEqual(row_b["agree_rate"], "50.0%")

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_analysis_ranking(self, mock_run):
    statements_df = pd.DataFrame(
        {"statement": ["A", "B"], "topic": ["t1", "t1"]}
    )
    mock_run.return_value = (
        pd.DataFrame([
            {
                "data_row": {"participant_id": "p1"},
                "result": {"ranking": ["A", "B"]},
            },
            {
                "data_row": {"participant_id": "p2"},
                "result": {"ranking": ["A", "B"]},
            },
        ]),
        {},
    )

    df = await main.run_analysis(
        self.participants_df,
        statements_df,
        model=self.fake_model,
        config=main.SimulatedJuryConfig(
            voting_mode="ranking", group_by="topic"
        ),
    )

    _, kwargs = mock_run.call_args
    self.assertIsNone(kwargs["max_concurrent_calls"])

    self.assertIn("schulze_rank", df.columns)
    self.assertNotIn("pav_rank", df.columns)
    self.assertNotIn("agree_rate", df.columns)

    row_a = df[df["statement"] == "A"].iloc[0]
    row_b = df[df["statement"] == "B"].iloc[0]
    self.assertEqual(row_a["schulze_rank"], 1.0)
    self.assertEqual(row_b["schulze_rank"], 2.0)

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_analysis_schulze_pav(self, mock_run):
    statements_df = pd.DataFrame(
        {"statement": ["A", "B"], "topic": ["t1", "t1"]}
    )

    def mock_run_side_effect(*args, **kwargs):
      del args
      voting_mode = kwargs.get("voting_mode")
      if voting_mode == simulated_jury.VotingMode.APPROVAL:
        return (
            pd.DataFrame([
                {
                    "data_row": {"participant_id": "p1"},
                    "result": {"A": True, "B": False},
                },
                {
                    "data_row": {"participant_id": "p2"},
                    "result": {"A": True, "B": True},
                },
            ]),
            {},
        )
      return (
          pd.DataFrame([
              {
                  "data_row": {"participant_id": "p1"},
                  "result": {"ranking": ["A", "B"]},
              },
              {
                  "data_row": {"participant_id": "p2"},
                  "result": {"ranking": ["A", "B"]},
              },
          ]),
          {},
      )

    mock_run.side_effect = mock_run_side_effect

    df = await main.run_analysis(
        self.participants_df,
        statements_df,
        model=self.fake_model,
        config=main.SimulatedJuryConfig(
            voting_mode="schulze_pav", group_by="topic"
        ),
    )

    self.assertIn("schulze_rank", df.columns)
    self.assertIn("pav_rank", df.columns)
    self.assertIn("agree_rate", df.columns)

    row_a = df[df["statement"] == "A"].iloc[0]
    self.assertEqual(row_a["schulze_rank"], 1.0)
    self.assertEqual(row_a["pav_rank"], 1.0)

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_analysis_forwards_concurrency_and_context(self, mock_run):
    mock_run.return_value = (
        pd.DataFrame([
            {
                "data_row": {"participant_id": "p1"},
                "result": {"A": True, "B": False},
            },
            {
                "data_row": {"participant_id": "p2"},
                "result": {"A": True, "B": True},
            },
        ]),
        {},
    )

    await main.run_analysis(
        self.participants_df,
        self.statements_df,
        model=self.fake_model,
        config=main.SimulatedJuryConfig(
            max_concurrent_calls=42,
            additional_context="Evaluate as municipal proposals.",
        ),
    )

    _, kwargs = mock_run.call_args
    self.assertEqual(kwargs["max_concurrent_calls"], 42)
    self.assertEqual(
        kwargs["additional_context"], "Evaluate as municipal proposals."
    )

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_from_csv_preserves_none_in_participants_csv(
      self, mock_run
  ):
    with tempfile.TemporaryDirectory() as temp_dir:
      participants_csv = os.path.join(temp_dir, "participants.csv")
      statements_csv = os.path.join(temp_dir, "statements.csv")
      output_csv = os.path.join(temp_dir, "output.csv")
      with open(participants_csv, "w") as f:
        f.write("participant_id,survey_text\np1,None\np2,N/A\n")
      self.statements_df.to_csv(statements_csv, index=False)

      mock_run.return_value = (
          pd.DataFrame([
              {
                  "data_row": {"participant_id": "p1"},
                  "result": {"A": True, "B": False},
              },
              {
                  "data_row": {"participant_id": "p2"},
                  "result": {"A": True, "B": True},
              },
          ]),
          {},
      )

      await main.run_from_csv(
          participants_csv,
          statements_csv,
          output_csv,
          model=self.fake_model,
          config=main.SimulatedJuryConfig(),
      )

      _, kwargs = mock_run.call_args
      passed_df = kwargs["participants_df"]
      self.assertEqual(passed_df["survey_text"].tolist(), ["None", "N/A"])
      self.assertTrue(os.path.exists(output_csv))

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_analysis_approval_with_segment_column(self, mock_run):
    participants_df = pd.DataFrame({
        "participant_id": ["p1", "p2", "p3", "p4"],
        "region": ["North", "North", "South", "South"],
    })

    # Statement A: North=100%, South=0% -> overall=0.5, minmax=0.0, rank=2.
    # Statement B: North=50%, South=50% -> overall=0.5, minmax=0.5, rank=1.
    mock_run.return_value = (
        pd.DataFrame([
            {
                "data_row": {"participant_id": "p1"},
                "result": {"A": True, "B": True},
            },
            {
                "data_row": {"participant_id": "p2"},
                "result": {"A": True, "B": False},
            },
            {
                "data_row": {"participant_id": "p3"},
                "result": {"A": False, "B": True},
            },
            {
                "data_row": {"participant_id": "p4"},
                "result": {"A": False, "B": False},
            },
        ]),
        {},
    )

    df = await main.run_analysis(
        participants_df,
        self.statements_df,
        model=self.fake_model,
        config=main.SimulatedJuryConfig(
            bridging_config=bridging.BridgingConfig(
                segment_column="region",
                segment_columns=None,
                metric=bridging.DEFAULT_BRIDGING_METRIC,
                min_segment_size=1,
            )
        ),
    )

    row_a = df[df["statement"] == "A"].iloc[0]
    row_b = df[df["statement"] == "B"].iloc[0]
    self.assertAlmostEqual(row_a["minmax_approval"], 0.0)
    self.assertEqual(row_a["bottleneck_segment"], "South")
    self.assertAlmostEqual(row_a["gic_product"], 0.0)
    self.assertAlmostEqual(row_a["gic_geomean"], 0.0)
    self.assertEqual(row_a["bridging_rank"], 2)

    self.assertAlmostEqual(row_b["minmax_approval"], 0.5)
    self.assertEqual(row_b["bottleneck_segment"], "North")
    self.assertAlmostEqual(row_b["gic_product"], 0.25)
    self.assertAlmostEqual(row_b["gic_geomean"], 0.5)
    self.assertEqual(row_b["bridging_rank"], 1)
    # Default include_segment_rates=False preserves only standard columns.
    self.assertEqual(
        list(df.columns),
        ["statement", "agree_rate", *bridging.BRIDGING_OUTPUT_COLUMNS],
    )

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_analysis_approval_with_overlapping_segments_and_percent(
      self, mock_run
  ):
    participants_df = pd.DataFrame({
        "participant_id": ["p1", "p2", "p3", "p4"],
        "seg_a": [1, 1, 0, 0],
        "seg_b": [1, 0, 1, 0],
    })

    # Statement A: seg_a=1.0 (p1,p2), seg_b=0.5 (p1=1,p3=0) -> minmax=0.5.
    # Statement B: seg_a=0.5 (p1=1,p2=0), seg_b=1.0 (p1,p3) -> minmax=0.5.
    # Overall: A=0.5 (2/4), B=0.75 (3/4) -> B wins tie-break on gic_geomean.
    mock_run.return_value = (
        pd.DataFrame([
            {
                "data_row": {"participant_id": "p1"},
                "result": {"A": True, "B": True},
            },
            {
                "data_row": {"participant_id": "p2"},
                "result": {"A": True, "B": False},
            },
            {
                "data_row": {"participant_id": "p3"},
                "result": {"A": False, "B": True},
            },
            {
                "data_row": {"participant_id": "p4"},
                "result": {"A": False, "B": True},
            },
        ]),
        {},
    )

    df = await main.run_analysis(
        participants_df,
        self.statements_df,
        model=self.fake_model,
        config=main.SimulatedJuryConfig(
            bridging_config=bridging.BridgingConfig(
                segment_column=None,
                segment_columns=("seg_a", "seg_b"),
                metric="gic_geomean",
                min_segment_size=1,
            ),
            percent=True,
        ),
    )

    row_a = df[df["statement"] == "A"].iloc[0]
    row_b = df[df["statement"] == "B"].iloc[0]
    self.assertEqual(row_a["minmax_approval"], "50.0%")
    self.assertEqual(row_a["gic_geomean"], "70.7%")
    self.assertAlmostEqual(row_a["gic_product"], 0.5)
    self.assertEqual(row_a["bottleneck_segment"], "seg_b")
    self.assertEqual(row_a["bridging_rank"], 2)

    self.assertEqual(row_b["minmax_approval"], "50.0%")
    self.assertEqual(row_b["gic_geomean"], "70.7%")
    self.assertAlmostEqual(row_b["gic_product"], 0.5)
    self.assertEqual(row_b["bottleneck_segment"], "seg_a")
    self.assertEqual(row_b["bridging_rank"], 1)

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_analysis_schulze_pav_with_group_by_and_bridging(
      self, mock_run
  ):
    participants_df = pd.DataFrame({
        "participant_id": ["p1", "p2"],
        "seg_a": [1, 0],
        "seg_b": [0, 1],
    })
    statements_df = pd.DataFrame({
        "statement": ["A", "B", "C", "D"],
        "topic": ["t1", "t1", "t2", "t2"],
    })

    def mock_run_side_effect(*args, **kwargs):
      del args
      voting_mode = kwargs.get("voting_mode")
      if voting_mode == simulated_jury.VotingMode.APPROVAL:
        return (
            pd.DataFrame([
                {
                    "data_row": {"participant_id": "p1"},
                    "result": {"A": True, "B": True, "C": False, "D": True},
                },
                {
                    "data_row": {"participant_id": "p2"},
                    "result": {"A": False, "B": True, "C": True, "D": True},
                },
            ]),
            {},
        )
      topic_name = kwargs.get("topic_name")
      ranking = ["A", "B"] if topic_name == "t1" else ["C", "D"]
      return (
          pd.DataFrame([
              {
                  "data_row": {"participant_id": "p1"},
                  "result": {"ranking": ranking},
              },
              {
                  "data_row": {"participant_id": "p2"},
                  "result": {"ranking": ranking},
              },
          ]),
          {},
      )

    mock_run.side_effect = mock_run_side_effect

    df = await main.run_analysis(
        participants_df,
        statements_df,
        model=self.fake_model,
        config=main.SimulatedJuryConfig(
            voting_mode="schulze_pav",
            group_by="topic",
            bridging_config=bridging.BridgingConfig(
                segment_column=None,
                segment_columns=("seg_a", "seg_b"),
                metric=bridging.DEFAULT_BRIDGING_METRIC,
                min_segment_size=1,
            ),
        ),
    )

    by_stmt = df.set_index("statement")
    # Within t1, B bridges both segments (rank 1) while A has minmax=0 (rank 2).
    self.assertEqual(by_stmt.loc["B", "bridging_rank"], 1)
    self.assertEqual(by_stmt.loc["A", "bridging_rank"], 2)
    # Within t2, D bridges both segments (rank 1) while C has minmax=0 (rank 2).
    self.assertEqual(by_stmt.loc["D", "bridging_rank"], 1)
    self.assertEqual(by_stmt.loc["C", "bridging_rank"], 2)
    self.assertIn("schulze_rank", df.columns)
    self.assertIn("pav_rank", df.columns)

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_analysis_bridging_fails_fast_on_missing_segment_column(
      self, mock_run
  ):
    with self.assertRaisesRegex(ValueError, "missing_col"):
      await main.run_analysis(
          self.participants_df,
          self.statements_df,
          model=self.fake_model,
          config=main.SimulatedJuryConfig(
              bridging_config=bridging.BridgingConfig(
                  segment_column="missing_col",
                  segment_columns=None,
                  metric=bridging.DEFAULT_BRIDGING_METRIC,
                  min_segment_size=1,
              )
          ),
      )

    mock_run.assert_not_called()

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_analysis_fails_fast_on_missing_statement_column(
      self, mock_run
  ):
    with self.assertRaisesRegex(ValueError, "statement_column"):
      await main.run_analysis(
          self.participants_df,
          pd.DataFrame({"other_col": ["A", "B"]}),
          model=self.fake_model,
          config=main.SimulatedJuryConfig(),
      )

    mock_run.assert_not_called()

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_analysis_approval_with_include_segment_rates(
      self, mock_run
  ):
    participants_df = pd.DataFrame({
        "participant_id": ["p1", "p2", "p3", "p4"],
        "region": ["North", "North", "South", "South"],
    })
    # Include a pre-existing colliding segment_North column and an unrelated
    # segment_notes column to verify only computed segment rates are replaced.
    statements_df = pd.DataFrame({
        "statement": ["A", "B"],
        "segment_North": [0.123, 0.456],
        "segment_notes": ["note_a", "note_b"],
    })
    mock_run.return_value = (
        pd.DataFrame([
            {
                "data_row": {"participant_id": "p1"},
                "result": {"A": True, "B": True},
            },
            {
                "data_row": {"participant_id": "p2"},
                "result": {"A": True, "B": False},
            },
            {
                "data_row": {"participant_id": "p3"},
                "result": {"A": False, "B": True},
            },
            {
                "data_row": {"participant_id": "p4"},
                "result": {"A": False, "B": False},
            },
        ]),
        {},
    )

    with self.assertLogs(level="WARNING") as logs:
      df = await main.run_analysis(
          participants_df,
          statements_df,
          model=self.fake_model,
          config=main.SimulatedJuryConfig(
              bridging_config=bridging.BridgingConfig(
                  segment_column="region",
                  segment_columns=None,
                  metric=bridging.DEFAULT_BRIDGING_METRIC,
                  min_segment_size=1,
              ),
              include_segment_rates=True,
          ),
      )

    self.assertTrue(any("segment_North" in msg for msg in logs.output))
    self.assertNotIn("segment_North_x", df.columns)
    self.assertNotIn("segment_North_y", df.columns)
    by_stmt = df.set_index("statement")
    self.assertAlmostEqual(by_stmt.loc["A", "segment_North"], 1.0)
    self.assertAlmostEqual(by_stmt.loc["A", "segment_South"], 0.0)
    self.assertAlmostEqual(by_stmt.loc["B", "segment_North"], 0.5)
    self.assertAlmostEqual(by_stmt.loc["B", "segment_South"], 0.5)
    self.assertEqual(by_stmt.loc["A", "segment_notes"], "note_a")
    self.assertEqual(by_stmt.loc["B", "segment_notes"], "note_b")

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_analysis_include_segment_rates_with_percent(
      self, mock_run
  ):
    participants_df = pd.DataFrame({
        "participant_id": ["p1", "p2", "p3", "p4", "p5"],
        "region": ["North", "North", "South", "South", "Small"],
    })
    statements_df = pd.DataFrame({
        "statement": ["A", "B"],
        "segment_notes": ["keep_a", "keep_b"],
    })
    mock_run.return_value = (
        pd.DataFrame([
            {
                "data_row": {"participant_id": "p1"},
                "result": {"A": True, "B": True},
            },
            {
                "data_row": {"participant_id": "p2"},
                "result": {"A": True, "B": False},
            },
            {
                "data_row": {"participant_id": "p3"},
                "result": {"A": False, "B": True},
            },
            {
                "data_row": {"participant_id": "p4"},
                "result": {"A": False, "B": False},
            },
            {
                "data_row": {"participant_id": "p5"},
                "result": {"A": True, "B": True},
            },
        ]),
        {},
    )

    df = await main.run_analysis(
        participants_df,
        statements_df,
        model=self.fake_model,
        config=main.SimulatedJuryConfig(
            bridging_config=bridging.BridgingConfig(
                segment_column="region",
                segment_columns=None,
                metric=bridging.DEFAULT_BRIDGING_METRIC,
                min_segment_size=2,
            ),
            include_segment_rates=True,
            percent=True,
        ),
    )

    by_stmt = df.set_index("statement")
    self.assertEqual(by_stmt.loc["A", "segment_North"], "100.0%")
    self.assertEqual(by_stmt.loc["A", "segment_South"], "0.0%")
    self.assertTrue(pd.isna(by_stmt.loc["A", "segment_Small"]))
    self.assertEqual(by_stmt.loc["B", "segment_North"], "50.0%")
    self.assertEqual(by_stmt.loc["B", "segment_South"], "50.0%")
    self.assertTrue(pd.isna(by_stmt.loc["B", "segment_Small"]))
    # Unrelated string columns starting with segment_ must remain untouched.
    self.assertEqual(by_stmt.loc["A", "segment_notes"], "keep_a")
    self.assertEqual(by_stmt.loc["B", "segment_notes"], "keep_b")

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_analysis_group_by_with_include_segment_rates(
      self, mock_run
  ):
    participants_df = pd.DataFrame({
        "participant_id": ["p1", "p2"],
        "seg_a": [1, 0],
        "seg_b": [0, 1],
    })
    statements_df = pd.DataFrame({
        "statement": ["A", "B", "C", "D"],
        "topic": ["t1", "t1", "t2", "t2"],
        "segment_seg_a": [9.9, 9.9, 9.9, 9.9],
    })
    mock_run.return_value = (
        pd.DataFrame([
            {
                "data_row": {"participant_id": "p1"},
                "result": {"A": True, "B": True, "C": False, "D": True},
            },
            {
                "data_row": {"participant_id": "p2"},
                "result": {"A": False, "B": True, "C": True, "D": True},
            },
        ]),
        {},
    )

    with self.assertLogs(level="WARNING") as logs:
      df = await main.run_analysis(
          participants_df,
          statements_df,
          model=self.fake_model,
          config=main.SimulatedJuryConfig(
              group_by="topic",
              bridging_config=bridging.BridgingConfig(
                  segment_column=None,
                  segment_columns=("seg_a", "seg_b"),
                  metric=bridging.DEFAULT_BRIDGING_METRIC,
                  min_segment_size=1,
              ),
              include_segment_rates=True,
          ),
      )

    self.assertTrue(any("segment_seg_a" in msg for msg in logs.output))
    by_stmt = df.set_index("statement")
    self.assertAlmostEqual(by_stmt.loc["A", "segment_seg_a"], 1.0)
    self.assertAlmostEqual(by_stmt.loc["A", "segment_seg_b"], 0.0)
    self.assertAlmostEqual(by_stmt.loc["B", "segment_seg_a"], 1.0)
    self.assertAlmostEqual(by_stmt.loc["B", "segment_seg_b"], 1.0)
    self.assertAlmostEqual(by_stmt.loc["C", "segment_seg_a"], 0.0)
    self.assertAlmostEqual(by_stmt.loc["C", "segment_seg_b"], 1.0)
    self.assertAlmostEqual(by_stmt.loc["D", "segment_seg_a"], 1.0)
    self.assertAlmostEqual(by_stmt.loc["D", "segment_seg_b"], 1.0)
    self.assertEqual(by_stmt.loc["B", "bridging_rank"], 1)
    self.assertEqual(by_stmt.loc["D", "bridging_rank"], 1)

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_from_csv_writes_approval_matrix_csv(self, mock_run):
    with tempfile.TemporaryDirectory() as temp_dir:
      participants_csv = os.path.join(temp_dir, "participants.csv")
      statements_csv = os.path.join(temp_dir, "statements.csv")
      output_csv = os.path.join(temp_dir, "output.csv")
      matrix_csv = os.path.join(temp_dir, "approval_matrix.csv")
      self.participants_df.to_csv(participants_csv, index=False)
      self.statements_df.to_csv(statements_csv, index=False)

      mock_run.return_value = (
          pd.DataFrame([
              {
                  "data_row": {"participant_id": "p1"},
                  "result": {
                      "A": "Agree",
                      "B": "Neither Agree nor Disagree",
                  },
              },
              {
                  "data_row": {"participant_id": "p2"},
                  "result": {"A": "Strongly Agree"},
              },
          ]),
          {},
      )

      results_df = await main.run_from_csv(
          participants_csv,
          statements_csv,
          output_csv,
          model=self.fake_model,
          config=main.SimulatedJuryConfig(),
          output_approval_matrix_csv=matrix_csv,
      )

      self.assertTrue(os.path.exists(matrix_csv))
      matrix_df = pd.read_csv(matrix_csv, keep_default_na=False, na_values=[""])
      self.assertEqual(list(matrix_df.columns), ["participant_id", "A", "B"])
      by_pid = matrix_df.set_index("participant_id")
      self.assertEqual(by_pid.loc["p1", "A"], "Agree")
      self.assertEqual(by_pid.loc["p1", "B"], "Neither Agree nor Disagree")
      self.assertEqual(by_pid.loc["p2", "A"], "Strongly Agree")
      self.assertTrue(pd.isna(by_pid.loc["p2", "B"]))
      rates = results_df.set_index("statement")["agree_rate"]
      self.assertAlmostEqual(rates.loc["A"], 1.0)
      self.assertAlmostEqual(rates.loc["B"], 0.0)

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_run_from_csv_ranking_mode_warns_without_writing_matrix(
      self, mock_run
  ):
    with tempfile.TemporaryDirectory() as temp_dir:
      participants_csv = os.path.join(temp_dir, "participants.csv")
      statements_csv = os.path.join(temp_dir, "statements.csv")
      output_csv = os.path.join(temp_dir, "output.csv")
      matrix_csv = os.path.join(temp_dir, "approval_matrix.csv")
      self.participants_df.to_csv(participants_csv, index=False)
      self.statements_df.to_csv(statements_csv, index=False)

      mock_run.return_value = (
          pd.DataFrame([
              {
                  "data_row": {"participant_id": "p1"},
                  "result": {"ranking": ["A", "B"]},
              },
              {
                  "data_row": {"participant_id": "p2"},
                  "result": {"ranking": ["A", "B"]},
              },
          ]),
          {},
      )

      with self.assertLogs(level="WARNING") as logs:
        await main.run_from_csv(
            participants_csv,
            statements_csv,
            output_csv,
            model=self.fake_model,
            config=main.SimulatedJuryConfig(voting_mode="ranking"),
            output_approval_matrix_csv=matrix_csv,
        )

      self.assertTrue(
          any("ranking" in msg.lower() for msg in logs.output),
          f"Expected ranking warning, got: {logs.output}",
      )
      self.assertTrue(os.path.exists(output_csv))
      self.assertFalse(os.path.exists(matrix_csv))

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_cached_approval_matrix_full_hit_skips_model_init(
      self, mock_run
  ):
    cached = pd.DataFrame(
        {
            "A": ["Agree", "Strongly Agree"],
            "B": ["Neither Agree nor Disagree", "Disagree"],
            "Unused": ["Agree", "Agree"],
        },
        index=pd.Index(["p1", "p2"], name="participant_id"),
    )
    get_model = mock.Mock(side_effect=AssertionError("Model must not init"))

    df = await main.run_analysis(
        self.participants_df,
        self.statements_df,
        get_model=get_model,
        config=main.SimulatedJuryConfig(),
        cached_approval_matrix=cached,
    )

    mock_run.assert_not_called()
    get_model.assert_not_called()
    rates = df.set_index("statement")["agree_rate"]
    self.assertAlmostEqual(rates.loc["A"], 1.0)
    self.assertAlmostEqual(rates.loc["B"], 0.0)

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_cached_approval_matrix_cell_level_backfill_and_csv_roundtrip(
      self, mock_run
  ):
    # p1 has A cached, B missing (blank); p2 has A and B cached;
    # p3 is a new participant missing both; C is a new statement for everyone.
    participants_df = pd.DataFrame({"participant_id": ["1", "2", "3"]})
    statements_df = pd.DataFrame({"statement": ["A", "B", "C"]})
    with tempfile.TemporaryDirectory() as temp_dir:
      p_csv = os.path.join(temp_dir, "participants.csv")
      s_csv = os.path.join(temp_dir, "statements.csv")
      out_csv = os.path.join(temp_dir, "results.csv")
      cache_csv = os.path.join(temp_dir, "approval_matrix.csv")
      participants_df.to_csv(p_csv, index=False)
      statements_df.to_csv(s_csv, index=False)
      # Use string IDs with whitespace and a blank cell plus a legacy extra row.
      with open(cache_csv, "w") as f:
        f.write(
            "participant_id,A,B\n"
            " 1 ,Agree,\n"
            "2,Disagree,Neither Agree nor Disagree\n"
            "999,Agree,Agree\n"
        )

      async def fake_run(*, participants_df, statements, **kwargs):
        del kwargs
        vote_map = {
            ("1", "B"): "Strongly Agree",
            ("1", "C"): "Disagree",
            ("2", "C"): "Agree",
            ("3", "A"): "Agree",
            ("3", "B"): "Disagree",
            ("3", "C"): "Neither Agree nor Disagree",
        }
        rows = [
            {
                "data_row": {"participant_id": pid},
                "result": {
                    stmt: vote_map[(str(pid), stmt)] for stmt in statements
                },
            }
            for pid in participants_df["participant_id"]
        ]
        return pd.DataFrame(rows), {}

      mock_run.side_effect = fake_run
      get_model = mock.Mock(return_value=self.fake_model)

      results_df = await main.run_from_csv(
          p_csv,
          s_csv,
          out_csv,
          get_model=get_model,
          config=main.SimulatedJuryConfig(),
          cached_approval_matrix_csv=cache_csv,
          output_approval_matrix_csv=cache_csv,
      )

      # Model initialized once despite 3 distinct missing-statement groups.
      get_model.assert_called_once()
      called_groups = {
          (
              tuple(
                  call.kwargs["participants_df"]["participant_id"].astype(str)
              ),
              tuple(call.kwargs["statements"]),
          )
          for call in mock_run.call_args_list
      }
      self.assertEqual(
          called_groups,
          {
              (("1",), ("B", "C")),
              (("2",), ("C",)),
              (("3",), ("A", "B", "C")),
          },
      )
      rates = results_df.set_index("statement")["agree_rate"]
      self.assertAlmostEqual(rates.loc["A"], 2.0 / 3.0)
      self.assertAlmostEqual(rates.loc["B"], 1.0 / 3.0)
      self.assertAlmostEqual(rates.loc["C"], 1.0 / 3.0)

      saved = pd.read_csv(
          cache_csv, index_col=0, keep_default_na=False, na_values=[""]
      )
      self.assertEqual(list(saved.columns), ["A", "B", "C"])
      self.assertCountEqual(saved.index.astype(str).tolist(), ["1", "2", "3"])
      self.assertEqual(
          saved.loc[saved.index.astype(str) == "1", "A"].iloc[0], "Agree"
      )
      self.assertEqual(
          saved.loc[saved.index.astype(str) == "2", "B"].iloc[0],
          "Neither Agree nor Disagree",
      )
      self.assertEqual(
          saved.loc[saved.index.astype(str) == "1", "B"].iloc[0],
          "Strongly Agree",
      )

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_cached_approval_matrix_batches_shared_missing_statements(
      self, mock_run
  ):
    cached = pd.DataFrame(
        {"A": ["Agree", "Disagree"]},
        index=pd.Index(["p1", "p2"], name="participant_id"),
    )
    mock_run.return_value = (
        pd.DataFrame([
            {"data_row": {"participant_id": "p1"}, "result": {"B": "Agree"}},
            {"data_row": {"participant_id": "p2"}, "result": {"B": "Agree"}},
        ]),
        {},
    )
    df = await main.run_analysis(
        self.participants_df,
        self.statements_df,
        model=self.fake_model,
        config=main.SimulatedJuryConfig(),
        cached_approval_matrix=cached,
    )
    mock_run.assert_called_once()
    self.assertEqual(mock_run.call_args.kwargs["statements"], ["B"])
    self.assertEqual(df.set_index("statement").loc["B", "agree_rate"], 1.0)

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_cached_approval_matrix_ignored_in_ranking_mode(self, mock_run):
    with tempfile.TemporaryDirectory() as temp_dir:
      p_csv = os.path.join(temp_dir, "participants.csv")
      s_csv = os.path.join(temp_dir, "statements.csv")
      out_csv = os.path.join(temp_dir, "results.csv")
      self.participants_df.to_csv(p_csv, index=False)
      self.statements_df.to_csv(s_csv, index=False)
      mock_run.return_value = (
          pd.DataFrame([
              {
                  "data_row": {"participant_id": "p1"},
                  "result": {"ranking": ["A", "B"]},
              },
              {
                  "data_row": {"participant_id": "p2"},
                  "result": {"ranking": ["A", "B"]},
              },
          ]),
          {},
      )
      with self.assertLogs(level="WARNING") as logs:
        await main.run_from_csv(
            p_csv,
            s_csv,
            out_csv,
            model=self.fake_model,
            config=main.SimulatedJuryConfig(voting_mode="ranking"),
            cached_approval_matrix_csv=os.path.join(temp_dir, "missing.csv"),
        )
      self.assertTrue(any("caching" in msg.lower() for msg in logs.output))

  @mock.patch.object(
      simulated_jury,
      "run_simulated_jury",
      new_callable=mock.AsyncMock,
  )
  async def test_cached_approval_matrix_mixed_legacy_binary_and_failed_backfill(
      self, mock_run
  ):
    cached = pd.DataFrame(
        {"A": [1.0, float("nan")], "B": [0.0, 1.0]},
        index=pd.Index(["p1", "p2"], name="participant_id"),
    )
    # Backfill for (p2, A) fails again; existing valid cells must be preserved.
    mock_run.return_value = (
        pd.DataFrame(
            [{"data_row": {"participant_id": "p2"}, "result": {"error": "503"}}]
        ),
        {},
    )
    df = await main.run_analysis(
        self.participants_df,
        self.statements_df,
        model=self.fake_model,
        config=main.SimulatedJuryConfig(),
        cached_approval_matrix=cached,
    )
    mock_run.assert_called_once()
    self.assertEqual(mock_run.call_args.kwargs["statements"], ["A"])
    self.assertEqual(
        mock_run.call_args.kwargs["participants_df"]["participant_id"].tolist(),
        ["p2"],
    )
    rates = df.set_index("statement")["agree_rate"]
    self.assertAlmostEqual(rates.loc["A"], 1.0)
    self.assertAlmostEqual(rates.loc["B"], 0.5)


if __name__ == "__main__":
  unittest.main()
