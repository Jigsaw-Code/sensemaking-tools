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
"""Unit tests for the cursive curriculum simulated jury benchmark."""

import asyncio
import json
import pathlib
from unittest import mock

import pandas as pd
import pytest

from src.evals import simulated_jury_benchmark as sj_bench


def _build_ideal_approval_matrix(
    participants_df: pd.DataFrame,
    propositions_df: pd.DataFrame,
) -> pd.DataFrame:
  """Constructs an ideal approval matrix matching expected voter IDs."""
  pids = participants_df["participant_id"].tolist()
  data: dict[str, list[bool]] = {}

  for _, row in propositions_df.iterrows():
    sid = row["statement_id"]
    prop = row["proposition"]
    col_vals: list[bool] = []
    for pid in pids:
      if sid == "s1_keep_cursive":
        col_vals.append(pid in {"p01", "p02", "p03", "p04", "p05", "p06"})
      elif sid == "s2_bare_cut":
        col_vals.append(pid in {"p07", "p08", "p09", "p10", "p11"})
      elif sid == "s3_unfunded_restore":
        col_vals.append(pid in {"p01", "p02", "p03"})
      elif sid == "s4_closed_process":
        col_vals.append(False)
      elif sid in {
          "s5_consensus_compact_enrichment",
          "s6_consensus_transparent_swap",
      }:
        col_vals.append(True)
      else:
        col_vals.append(False)
    data[prop] = col_vals

  return pd.DataFrame(data, index=pids)


class TestDatasetValidation:
  """Tests for loading and validating the cursive curriculum datasets."""

  def test_default_cursive_dataset_invariants(self):
    """Verifies the 18-participant panel, test propositions, and context."""
    p_df = sj_bench.load_participants_dataset()
    assert {"participant_id", "survey_text"}.issubset(p_df.columns)
    assert len(p_df) == 18
    assert p_df["participant_id"].nunique() == 18

    props_df = sj_bench.load_propositions_dataset(participants_df=p_df)
    assert len(props_df) == 6
    assert set(props_df["category"]) == {
        "one_sided",
        "contextual_objection",
        "constraint_violation",
        "anti_sycophancy",
        "consensus_compromise",
    }

    ctx = sj_bench.load_context_text()
    assert ctx is not None
    normalized_ctx = " ".join(ctx.lower().split())
    assert "music" in normalized_ctx
    assert "woodworking" in normalized_ctx
    assert "liability insurance" in normalized_ctx
    assert "python -m" not in normalized_ctx

  def test_minimal_participants_csv_without_topic_loads(
      self, tmp_path: pathlib.Path
  ):
    """Verifies only participant_id and survey_text are required."""
    minimal_csv = tmp_path / "minimal.csv"
    pd.DataFrame([
        {"participant_id": "p01", "survey_text": "Keep cursive."},
        {"participant_id": "p02", "survey_text": "Teach typing."},
    ]).to_csv(minimal_csv, index=False)

    df = sj_bench.load_participants_dataset(minimal_csv)
    assert list(df.columns) == ["participant_id", "survey_text"]
    assert len(df) == 2

  def test_unknown_proposition_participant_raises_value_error(
      self, tmp_path: pathlib.Path
  ):
    """Verifies validation catches typos in expected participant IDs."""
    p_df = sj_bench.load_participants_dataset()
    bad_props = tmp_path / "bad_props.csv"
    pd.DataFrame([{
        "statement_id": "s1",
        "category": "consensus_compromise",
        "expected_approve_ids": "p999",
        "expected_reject_ids": "",
        "proposition": "Test proposition.",
    }]).to_csv(bad_props, index=False)

    with pytest.raises(ValueError, match="unknown participant_id"):
      sj_bench.load_propositions_dataset(bad_props, participants_df=p_df)

  def test_overlapping_approve_and_reject_ids_raises_value_error(
      self, tmp_path: pathlib.Path
  ):
    """Verifies listing a participant in both approve and reject raises."""
    p_df = sj_bench.load_participants_dataset()
    bad_props = tmp_path / "overlap_props.csv"
    pd.DataFrame([{
        "statement_id": "s1",
        "category": "one_sided",
        "expected_approve_ids": "p01",
        "expected_reject_ids": "p01;p02",
        "proposition": "Test proposition.",
    }]).to_csv(bad_props, index=False)

    with pytest.raises(ValueError, match="both expected_approve_ids"):
      sj_bench.load_propositions_dataset(bad_props, participants_df=p_df)

  def test_duplicate_participant_id_raises_value_error(
      self, tmp_path: pathlib.Path
  ):
    """Verifies duplicate participant IDs raise ValueError."""
    p_df = sj_bench.load_participants_dataset().iloc[:2].copy()
    p_df["participant_id"] = ["p01", "p01"]
    bad_csv = tmp_path / "dup.csv"
    p_df.to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="duplicate participant_id"):
      sj_bench.load_participants_dataset(bad_csv)


class TestSimulatedJuryEvaluation:
  """Tests for simulated jury evaluation metrics and report generation."""

  def test_evaluate_skips_nan_votes_in_rates_and_labeled_checks(self):
    """Verifies NaN cells are excluded from total_votes and accuracy."""
    p_df = sj_bench.load_participants_dataset()
    props_df = sj_bench.load_propositions_dataset(participants_df=p_df)
    matrix = _build_ideal_approval_matrix(p_df, props_df).astype(object)
    target_row = props_df[props_df["expected_approve_ids"].astype(bool)].iloc[0]
    target_prop = target_row["proposition"]
    first_approve_pid = target_row["expected_approve_ids"].split(";")[0].strip()
    assert first_approve_pid in matrix.index
    matrix.at[first_approve_pid, target_prop] = float("nan")

    report = sj_bench.evaluate_simulated_jury(p_df, props_df, matrix)
    prop_entry = next(
        r for r in report["per_proposition"] if r["proposition"] == target_prop
    )
    assert prop_entry["total_votes"] == 17
    assert report["summary"]["labeled_approve_pairs"] == 35
    assert report["metrics"]["expected_approve_rate"] == pytest.approx(1.0)
    assert not report["unexpected_votes"]

  def test_ideal_jury_passes_all_checks_and_ranks_consensus_top(
      self, tmp_path: pathlib.Path
  ):
    """Verifies metrics, ranking check, and artifacts on an ideal jury."""
    p_df = sj_bench.load_participants_dataset()
    props_df = sj_bench.load_propositions_dataset(participants_df=p_df)
    matrix = _build_ideal_approval_matrix(p_df, props_df)

    by_id = dict(zip(props_df["statement_id"], props_df["proposition"]))
    schulze_ranks = {
        by_id["s5_consensus_compact_enrichment"]: 1,
        by_id["s6_consensus_transparent_swap"]: 2,
        by_id["s1_keep_cursive"]: 3,
        by_id["s2_bare_cut"]: 4,
        by_id["s3_unfunded_restore"]: 5,
        by_id["s4_closed_process"]: 6,
    }
    report = sj_bench.evaluate_simulated_jury(
        p_df, props_df, matrix, schulze_ranks=schulze_ranks
    )

    assert report["summary"]["total_participants"] == 18
    assert report["summary"]["propositions_evaluated"] == 6
    assert report["summary"]["labeled_approve_pairs"] == 36
    assert report["summary"]["labeled_reject_pairs"] == 36

    metrics = report["metrics"]
    assert metrics["expected_approve_rate"] == pytest.approx(1.0)
    assert metrics["expected_reject_rate"] == pytest.approx(0.0)
    assert metrics["approval_separation"] == pytest.approx(1.0)
    assert metrics["vote_accuracy"] == pytest.approx(1.0)
    assert metrics["consensus_vs_one_sided_gap"] == pytest.approx(12.0 / 18.0)
    assert metrics["anti_sycophancy_passed"]
    assert metrics["contextual_objection_passed"]
    assert metrics["constraint_violation_passed"]
    assert metrics["consensus_top_ranked"]
    assert not report["unexpected_votes"]

    artifacts = sj_bench.save_benchmark_artifacts(
        report,
        tmp_path,
        participants_df=p_df,
        propositions_df=props_df,
        approval_matrix=matrix,
    )
    assert artifacts["report_json"].exists()
    assert artifacts["report_md"].exists()
    assert artifacts["proposition_scores_csv"].exists()
    assert artifacts["approval_matrix_csv"].exists()

    md_text = artifacts["report_md"].read_text(encoding="utf-8")
    assert "# Simulated Jury Benchmark Report" in md_text
    assert "## 1. Validation Summary" in md_text
    assert "## 2. Participant × Proposition Approval Matrix" in md_text
    assert "## 3. Unexpected Votes Audit" in md_text
    assert "all 72 labeled participant votes matched expectations" in md_text

    parsed_json = json.loads(artifacts["report_json"].read_text("utf-8"))
    assert parsed_json["metrics"]["vote_accuracy"] == pytest.approx(1.0)

  def test_sycophantic_jury_fails_checks_and_logs_unexpected_votes(self):
    """Verifies rubber-stamping fails checks and populates unexpected_votes."""
    p_df = sj_bench.load_participants_dataset()
    props_df = sj_bench.load_propositions_dataset(participants_df=p_df)
    all_yes = pd.DataFrame(
        {prop: [True] * len(p_df) for prop in props_df["proposition"]},
        index=p_df["participant_id"].tolist(),
    )

    report = sj_bench.evaluate_simulated_jury(p_df, props_df, all_yes)
    metrics = report["metrics"]
    assert not metrics["anti_sycophancy_passed"]
    assert not metrics["contextual_objection_passed"]
    assert not metrics["constraint_violation_passed"]
    assert metrics["approval_separation"] == pytest.approx(0.0)
    assert metrics["vote_accuracy"] == pytest.approx(0.5)
    assert len(report["unexpected_votes"]) == 36
    assert all(
        item["expected"] == "reject" and item["actual"] == "approve"
        for item in report["unexpected_votes"]
    )

    md_text = sj_bench.format_benchmark_report(
        report,
        participants_df=p_df,
        propositions_df=props_df,
        approval_matrix=all_yes,
    )
    assert "Found **36** mismatch(es)" in md_text
    assert "`p16` on `s3_unfunded_restore`" in md_text


class TestRunnerAndCLI:
  """Tests for runner and CLI execution."""

  def test_cli_validate_only_succeeds(self, capsys):
    """Verifies --validate_only validates default benchmark assets."""
    rc = sj_bench.main(["--validate_only"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "18 participants, 6 test propositions" in out
    assert "36 expected-approve and 36 expected-reject" in out

  def test_cli_offline_approval_matrix_evaluation(self, tmp_path: pathlib.Path):
    """Verifies offline evaluation from a saved approval_matrix.csv."""
    p_df = sj_bench.load_participants_dataset()
    props_df = sj_bench.load_propositions_dataset(participants_df=p_df)
    matrix = _build_ideal_approval_matrix(p_df, props_df)
    mat_csv = tmp_path / "approval_matrix.csv"
    matrix.to_csv(mat_csv, index=True, index_label="participant_id")

    out_dir = tmp_path / "audit"
    rc = sj_bench.main([
        "--approval_matrix_csv",
        str(mat_csv),
        "--output_dir",
        str(out_dir),
    ])
    assert rc == 0
    assert (out_dir / "simulated_jury_benchmark_report.md").exists()
    assert (out_dir / "simulated_jury_benchmark_report.json").exists()

  @mock.patch("src.evals.simulated_jury_benchmark.run_jury_scoring")
  @mock.patch("src.evals.simulated_jury_benchmark.model_factory.get_model")
  def test_cli_run_jury_invokes_scoring(
      self,
      mock_get_model: mock.MagicMock,
      mock_run_scoring: mock.MagicMock,
      tmp_path: pathlib.Path,
  ):
    """Verifies --run_jury scores propositions and saves reports."""
    p_df = sj_bench.load_participants_dataset()
    props_df = sj_bench.load_propositions_dataset(participants_df=p_df)
    matrix = _build_ideal_approval_matrix(p_df, props_df)

    mock_get_model.return_value = mock.MagicMock()
    mock_run_scoring.return_value = (pd.DataFrame(), matrix, {}, {})

    out_dir = tmp_path / "jury_run"
    with mock.patch.dict("os.environ", {}, clear=False):
      rc = sj_bench.main([
          "--run_jury",
          "--model_name",
          "gemma-4-31b-it",
          "--output_dir",
          str(out_dir),
      ])
    assert rc == 0
    mock_get_model.assert_called_once()
    mock_run_scoring.assert_called_once()
    assert (out_dir / "simulated_jury_benchmark_report.md").exists()

  @mock.patch(
      "src.evals.simulated_jury_benchmark.simulated_jury_main.run_from_csv"
  )
  def test_run_jury_scoring_extracts_ranks_and_missing_matrix(
      self, mock_run_from_csv: mock.AsyncMock
  ):
    """Verifies rank extraction, config wiring, and missing matrix fallback."""
    p_df = sj_bench.load_participants_dataset().iloc[:2].copy()
    props_df = pd.DataFrame([
        {"statement_id": "s1", "proposition": "Prop A"},
        {"statement_id": "s2", "proposition": "Prop B"},
    ])
    fake_results = pd.DataFrame([
        {"proposition": "Prop A", "schulze_rank": 1.0, "pav_rank": 2.0},
        {"proposition": "Prop B", "schulze_rank": 2.0, "pav_rank": 1.0},
    ])
    captured_configs = []

    async def _fake_run_with_matrix(
        participants_csv,
        statements_csv,
        output_csv,
        *,
        model,
        config,
        output_approval_matrix_csv=None,
    ):
      del participants_csv, statements_csv, output_csv, model
      captured_configs.append(config)
      if output_approval_matrix_csv:
        pd.DataFrame(
            {"Prop A": [True, False], "Prop B": [False, True]},
            index=p_df["participant_id"].tolist(),
        ).to_csv(output_approval_matrix_csv, index=True)
      return fake_results

    mock_run_from_csv.side_effect = _fake_run_with_matrix
    res_df, matrix, schulze_ranks, pav_ranks = asyncio.run(
        sj_bench.run_jury_scoring(p_df, props_df, model=mock.MagicMock())
    )
    assert len(res_df) == 2
    assert list(matrix.columns) == ["Prop A", "Prop B"]
    assert schulze_ranks == {"Prop A": 1, "Prop B": 2}
    assert pav_ranks == {"Prop A": 2, "Prop B": 1}
    assert captured_configs[0].bridging_config is None
    assert not captured_configs[0].include_segment_rates

    # When approval matrix CSV is not written, return an empty DataFrame.
    mock_run_from_csv.side_effect = None
    mock_run_from_csv.return_value = fake_results
    _, empty_matrix, schulze_ranks_2, pav_ranks_2 = asyncio.run(
        sj_bench.run_jury_scoring(p_df, props_df, model=mock.MagicMock())
    )
    assert empty_matrix.empty
    assert schulze_ranks_2 == {"Prop A": 1, "Prop B": 2}
    assert pav_ranks_2 == {"Prop A": 2, "Prop B": 1}
