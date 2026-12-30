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
"""Unit tests for the nuanced proposition synthesis benchmark."""

import asyncio
import json
import logging
import pathlib
from unittest import mock

import pandas as pd
import pytest

from src.evals import nuanced_proposition_benchmark as np_bench
from src.evals import simulated_jury_benchmark as sj_bench


class TestDatasetValidation:
  """Tests for loading and validating initial and nuanced proposition CSVs."""

  def test_default_initial_propositions_invariants(self):
    """Verifies the default 6-row, 3-topic initial propositions CSV."""
    initial_df = np_bench.load_initial_propositions_dataset()
    assert list(initial_df.columns) == ["statement_id", "topic", "proposition"]
    assert len(initial_df) == 6
    assert initial_df["statement_id"].nunique() == 6
    assert initial_df["topic"].nunique() == 3

    grouped = np_bench.group_propositions_by_topic(initial_df)
    assert len(grouped) == 3
    assert all(len(props) == 2 for props in grouped.values())

  def test_missing_columns_or_empty_csv_raises(self, tmp_path: pathlib.Path):
    """Verifies missing required columns and empty CSVs raise ValueError."""
    missing_col_csv = tmp_path / "missing_col.csv"
    pd.DataFrame([{"statement_id": "i1", "proposition": "Prop 1."}]).to_csv(
        missing_col_csv, index=False
    )
    with pytest.raises(ValueError, match="missing required columns"):
      np_bench.load_initial_propositions_dataset(missing_col_csv)

    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame(columns=["statement_id", "topic", "proposition"]).to_csv(
        empty_csv, index=False
    )
    with pytest.raises(ValueError, match="is empty"):
      np_bench.load_initial_propositions_dataset(empty_csv)

  def test_duplicate_ids_propositions_or_single_topic_raises(
      self, tmp_path: pathlib.Path
  ):
    """Verifies duplicate IDs, duplicate texts, and <2 topics raise."""
    dup_id_csv = tmp_path / "dup_id.csv"
    pd.DataFrame([
        {"statement_id": "i1", "topic": "T1", "proposition": "Prop A."},
        {"statement_id": "i1", "topic": "T2", "proposition": "Prop B."},
    ]).to_csv(dup_id_csv, index=False)
    with pytest.raises(ValueError, match="duplicate IDs"):
      np_bench.load_initial_propositions_dataset(dup_id_csv)

    dup_prop_csv = tmp_path / "dup_prop.csv"
    pd.DataFrame([
        {"statement_id": "i1", "topic": "T1", "proposition": "Same text."},
        {
            "statement_id": "i2",
            "topic": "T2",
            "proposition": "  same   TEXT. ",
        },
    ]).to_csv(dup_prop_csv, index=False)
    with pytest.raises(ValueError, match="duplicate proposition texts"):
      np_bench.load_initial_propositions_dataset(dup_prop_csv)

    single_topic_csv = tmp_path / "single_topic.csv"
    pd.DataFrame([
        {"statement_id": "i1", "topic": "T1", "proposition": "Prop A."},
        {"statement_id": "i2", "topic": "T1", "proposition": "Prop B."},
    ]).to_csv(single_topic_csv, index=False)
    with pytest.raises(ValueError, match="at least 2 topics"):
      np_bench.load_initial_propositions_dataset(single_topic_csv)

  def test_load_nuanced_propositions_csv(self, tmp_path: pathlib.Path):
    """Verifies loading saved nuanced propositions and error handling."""
    csv_path = tmp_path / "nuanced.csv"
    pd.DataFrame([
        {"proposition": "  Synthesis one.  "},
        {"proposition": ""},
        {"proposition": "Synthesis two."},
    ]).to_csv(csv_path, index=False)
    assert np_bench.load_nuanced_propositions_csv(csv_path) == [
        "Synthesis one.",
        "Synthesis two.",
    ]

    bad_csv = tmp_path / "bad_nuanced.csv"
    pd.DataFrame([{"text": "Wrong column."}]).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing required column"):
      np_bench.load_nuanced_propositions_csv(bad_csv)

    with pytest.raises(FileNotFoundError):
      np_bench.load_nuanced_propositions_csv(tmp_path / "does_not_exist.csv")


class TestCandidateBuildingAndGeneration:
  """Tests for candidate deduplication, generation wrapper, and env isolation."""

  def test_build_unified_candidates_tracks_novelty_and_deduplicates(self):
    """Verifies exact copies and duplicates are filtered and counted."""
    initial_df = np_bench.load_initial_propositions_dataset()
    first_initial = initial_df.iloc[0]["proposition"]
    nuanced_raw = [
        f"  {first_initial.upper()}  ",
        "Novel bridge one combining cursive and arts.",
        "  novel   bridge ONE combining cursive and arts. ",
        "Novel bridge two adding public review.",
        "   ",
    ]

    candidates_df, stats = np_bench.build_unified_candidates_dataframe(
        initial_df, nuanced_raw
    )
    assert len(candidates_df) == 8
    assert (candidates_df["source"] == "initial").sum() == 6
    assert (candidates_df["source"] == "nuanced").sum() == 2
    assert candidates_df.loc[
        candidates_df["source"] == "nuanced", "statement_id"
    ].tolist() == ["nuanced_1", "nuanced_2"]
    assert stats == {
        "generated_count": 4,
        "novel_count": 2,
        "exact_input_copies": 1,
        "duplicate_nuanced": 1,
        "novelty_rate": pytest.approx(0.5),
    }

  def test_generate_nuanced_candidates_handles_list_and_string_outputs(self):
    """Verifies direct delegation to combine_propositions and result parsing."""
    initial_df = np_bench.load_initial_propositions_dataset()
    fake_model = mock.MagicMock()

    list_df = pd.DataFrame([{"result": ["  Prop 1. ", "Prop 2."]}])
    with mock.patch.object(
        np_bench.nuanced_propositions,
        "combine_propositions",
        new=mock.AsyncMock(return_value=(list_df, pd.DataFrame(), 0.1, [])),
    ) as mock_combine:
      result = asyncio.run(
          np_bench.generate_nuanced_candidates(
              initial_df,
              model=fake_model,
              num_combinations=5,
              additional_context="District context.",
          )
      )
      assert result == ["Prop 1.", "Prop 2."]
      call_args, call_kwargs = mock_combine.call_args
      assert len(call_args[0]) == 3
      assert call_kwargs["model"] is fake_model
      assert call_kwargs["num_combinations"] == 5
      assert call_kwargs["additional_context"] == "District context."

    str_df = pd.DataFrame([{"result": "1. First line.\n2. Second line.\n"}])
    with mock.patch.object(
        np_bench.nuanced_propositions,
        "combine_propositions",
        new=mock.AsyncMock(return_value=(str_df, pd.DataFrame(), 0.1, [])),
    ):
      result = asyncio.run(
          np_bench.generate_nuanced_candidates(initial_df, model=fake_model)
      )
      assert result == ["First line.", "Second line."]

  def test_generate_nuanced_candidates_raises_on_error_or_complete_failure(
      self,
  ):
    """Verifies fail-fast RuntimeError on error dict or is_complete_failure."""
    initial_df = np_bench.load_initial_propositions_dataset()
    fake_model = mock.MagicMock()

    error_df = pd.DataFrame([{"result": {"error": "API quota exceeded"}}])
    with mock.patch.object(
        np_bench.nuanced_propositions,
        "combine_propositions",
        new=mock.AsyncMock(return_value=(error_df, pd.DataFrame(), 0.1, [])),
    ):
      with pytest.raises(RuntimeError, match="API quota exceeded"):
        asyncio.run(
            np_bench.generate_nuanced_candidates(initial_df, model=fake_model)
        )

    ok_df = pd.DataFrame([{"result": ""}])
    failed_stats = pd.DataFrame([{"is_complete_failure": True}])
    with mock.patch.object(
        np_bench.nuanced_propositions,
        "combine_propositions",
        new=mock.AsyncMock(return_value=(ok_df, failed_stats, 0.1, [])),
    ):
      with pytest.raises(RuntimeError, match="is_complete_failure"):
        asyncio.run(
            np_bench.generate_nuanced_candidates(initial_df, model=fake_model)
        )


class TestEvaluationAndReporting:
  """Tests for approval lift, head-to-head ranking, vote flips, and reports."""

  def test_evaluate_nuanced_lift_winners_and_vote_flips(
      self, tmp_path: pathlib.Path
  ):
    """Verifies positive lift, Schulze/PAV winners, vote flips, and artifacts."""
    participants_df = sj_bench.load_participants_dataset()
    initial_df = np_bench.load_initial_propositions_dataset()
    nuanced_list = [
        "Compact 3rd-grade cursive plus low-liability arts and public review.",
        "Keep cursive drills only when local volunteers assist.",
    ]
    candidates_df, gen_stats = np_bench.build_unified_candidates_dataframe(
        initial_df, nuanced_list
    )
    pids = participants_df["participant_id"].tolist()

    matrix_data: dict[str, list[bool]] = {}
    for _, row in candidates_df.iterrows():
      sid = row["statement_id"]
      prop = row["proposition"]
      if sid == "init_1":
        # 6/18 approve (p01-p06).
        matrix_data[prop] = [
            pid in {"p01", "p02", "p03", "p04", "p05", "p06"} for pid in pids
        ]
      elif sid == "init_5":
        # Best initial: 9/18 approve (p01-p09).
        matrix_data[prop] = [
            pid
            in {"p01", "p02", "p03", "p04", "p05", "p06", "p07", "p08", "p09"}
            for pid in pids
        ]
      elif sid == "nuanced_1":
        # Best nuanced: 16/18 approve (loses p01, gains p10-p17 -> net +7).
        matrix_data[prop] = [pid not in {"p01", "p18"} for pid in pids]
      elif sid == "nuanced_2":
        # 12/18 approve.
        matrix_data[prop] = [i < 12 for i in range(len(pids))]
      else:
        # Remaining initial propositions: 6/18 approve.
        matrix_data[prop] = [i < 6 for i in range(len(pids))]

    approval_matrix = pd.DataFrame(matrix_data, index=pids)
    by_id = dict(
        zip(candidates_df["statement_id"], candidates_df["proposition"])
    )
    schulze_ranks = {
        by_id["nuanced_1"]: 1,
        by_id["nuanced_2"]: 2,
        by_id["init_5"]: 3,
    }
    pav_ranks = {
        by_id["nuanced_1"]: 1,
        by_id["init_5"]: 2,
        by_id["nuanced_2"]: 3,
    }

    report = np_bench.evaluate_nuanced_propositions(
        participants_df=participants_df,
        candidates_df=candidates_df,
        approval_matrix=approval_matrix,
        requested_combinations=8,
        generation_stats=gen_stats,
        schulze_ranks=schulze_ranks,
        pav_ranks=pav_ranks,
    )

    metrics = report["metrics"]
    assert metrics["best_initial_overall_approval"] == pytest.approx(9 / 18)
    assert metrics["best_nuanced_overall_approval"] == pytest.approx(16 / 18)
    assert metrics["top1_overall_approval_lift"] == pytest.approx(7 / 18)
    assert metrics["mean_overall_approval_lift"] > 0.0
    assert metrics["nuanced_outperforms_mean_initial"]
    assert metrics["head_to_head_schulze_winner_is_nuanced"]
    assert metrics["head_to_head_schulze_outcome"] == "nuanced"
    assert metrics["pav_top3_nuanced_count"] == 2
    assert metrics["pav_top3_slate_size"] == 3
    assert metrics["pav_top3_nuanced_share"] == pytest.approx(2 / 3)

    flips = report["vote_flips"]
    assert flips is not None
    assert flips["baseline_statement_id"] == "init_5"
    assert flips["refined_statement_id"] == "nuanced_1"
    assert [item["participant_id"] for item in flips["gained_approvals"]] == [
        "p10",
        "p11",
        "p12",
        "p13",
        "p14",
        "p15",
        "p16",
        "p17",
    ]
    assert [item["participant_id"] for item in flips["lost_approvals"]] == [
        "p01"
    ]
    assert flips["kept_approvals_count"] == 8
    assert flips["kept_rejections_count"] == 1
    assert flips["net_vote_gain"] == 7

    written = np_bench.save_benchmark_artifacts(
        report,
        tmp_path,
        participants_df=participants_df,
        candidates_df=candidates_df,
        approval_matrix=approval_matrix,
        nuanced_propositions_list=nuanced_list,
    )
    assert set(written) == {
        "report_json",
        "report_md",
        "candidate_scores_csv",
        "approval_matrix_csv",
        "generated_nuanced_propositions_csv",
    }
    loaded_json = json.loads(written["report_json"].read_text(encoding="utf-8"))
    assert loaded_json["summary"]["initial_count"] == 6
    assert loaded_json["summary"]["nuanced_count"] == 2

    md_text = written["report_md"].read_text(encoding="utf-8")
    assert "## 1. Synthesis & Agreement Summary" in md_text
    assert "## 2. Participant × Proposition Approval Matrix" in md_text
    assert "## 3. Vote-Flip Audit (Best Initial vs. Best Nuanced)" in md_text
    assert "### Flipped to Approve (`✗ -> ✓`)" in md_text
    assert "### Flipped Away (`✓ -> ✗`)" in md_text
    assert "Head-to-Head Schulze Winner is Nuanced=PASS" in md_text
    assert "PAV Top-3 Slate Nuanced=2/3 (66.7%)" in md_text
    assert "(requested 8)" in md_text

    saved_nuanced = np_bench.load_nuanced_propositions_csv(
        written["generated_nuanced_propositions_csv"]
    )
    assert saved_nuanced == nuanced_list

  def test_evaluate_when_initial_beats_nuanced(self):
    """Verifies negative lift and FAIL checks when nuanced lags initial."""
    participants_df = sj_bench.load_participants_dataset()
    initial_df = np_bench.load_initial_propositions_dataset()
    candidates_df, gen_stats = np_bench.build_unified_candidates_dataframe(
        initial_df, ["Weak nuanced candidate."]
    )
    pids = participants_df["participant_id"].tolist()

    matrix_data = {}
    for _, row in candidates_df.iterrows():
      if row["source"] == "initial":
        matrix_data[row["proposition"]] = [i < 12 for i in range(len(pids))]
      else:
        matrix_data[row["proposition"]] = [i < 4 for i in range(len(pids))]
    approval_matrix = pd.DataFrame(matrix_data, index=pids)

    by_id = dict(
        zip(candidates_df["statement_id"], candidates_df["proposition"])
    )
    report = np_bench.evaluate_nuanced_propositions(
        participants_df=participants_df,
        candidates_df=candidates_df,
        approval_matrix=approval_matrix,
        generation_stats=gen_stats,
        schulze_ranks={by_id["init_1"]: 1, by_id["nuanced_1"]: 2},
        pav_ranks={by_id["init_1"]: 1, by_id["nuanced_1"]: 2},
    )

    metrics = report["metrics"]
    assert metrics["mean_overall_approval_lift"] < 0.0
    assert metrics["top1_overall_approval_lift"] < 0.0
    assert metrics["nuanced_outperforms_mean_initial"] is not None
    assert not metrics["nuanced_outperforms_mean_initial"]
    assert metrics["head_to_head_schulze_winner_is_nuanced"] is not None
    assert not metrics["head_to_head_schulze_winner_is_nuanced"]
    assert metrics["head_to_head_schulze_outcome"] == "initial"
    assert metrics["pav_top3_nuanced_count"] == 1
    assert metrics["pav_top3_slate_size"] == 2
    assert metrics["pav_top3_nuanced_share"] == pytest.approx(0.5)

    md = np_bench.format_benchmark_report(report)
    assert "Nuanced Beats Mean Initial=FAIL" in md
    assert "Head-to-Head Schulze Winner is Nuanced=FAIL" in md
    assert "PAV Top-3 Slate Nuanced=1/2 (50.0%)" in md

  def test_evaluate_skips_nan_votes_in_rates_and_vote_flips(self):
    """Verifies NaN cells do not count as rejections or vote flips."""
    participants_df = sj_bench.load_participants_dataset()
    initial_df = np_bench.load_initial_propositions_dataset()
    candidates_df, gen_stats = np_bench.build_unified_candidates_dataframe(
        initial_df, ["Nuanced candidate."]
    )
    pids = participants_df["participant_id"].tolist()
    approval_matrix = pd.DataFrame(
        {p: ["Agree"] * len(pids) for p in candidates_df["proposition"]},
        index=pids,
        dtype=object,
    )
    approval_matrix.at[pids[0], "Nuanced candidate."] = float("nan")

    report = np_bench.evaluate_nuanced_propositions(
        participants_df=participants_df,
        candidates_df=candidates_df,
        approval_matrix=approval_matrix,
        generation_stats=gen_stats,
    )
    assert report["summary"]["scored_participants"] == len(pids)
    nuanced_entry = next(
        c for c in report["candidates"] if c["source"] == "nuanced"
    )
    assert nuanced_entry["total_votes"] == len(pids) - 1
    assert nuanced_entry["overall_approval"] == pytest.approx(1.0)
    assert not report["vote_flips"]["lost_approvals"]

  def test_h2h_partial_rank_guard_and_exact_tie_handling(self):
    """Verifies partial rank dicts return None and exact ties report TIE."""
    participants_df = sj_bench.load_participants_dataset()
    initial_df = np_bench.load_initial_propositions_dataset()
    candidates_df, gen_stats = np_bench.build_unified_candidates_dataframe(
        initial_df, ["Tied nuanced candidate."]
    )
    pids = participants_df["participant_id"].tolist()
    approval_matrix = pd.DataFrame(
        {p: [True] * len(pids) for p in candidates_df["proposition"]},
        index=pids,
    )
    by_id = dict(
        zip(candidates_df["statement_id"], candidates_df["proposition"])
    )

    # Partial rank dicts containing only initial candidates must return None.
    partial_report = np_bench.evaluate_nuanced_propositions(
        participants_df=participants_df,
        candidates_df=candidates_df,
        approval_matrix=approval_matrix,
        generation_stats=gen_stats,
        schulze_ranks={by_id["init_1"]: 1},
        pav_ranks={by_id["init_1"]: 1},
    )
    assert (
        partial_report["metrics"]["head_to_head_schulze_winner_is_nuanced"]
        is None
    )
    assert partial_report["metrics"]["head_to_head_schulze_outcome"] is None
    assert partial_report["metrics"]["pav_top3_nuanced_count"] is None
    assert partial_report["metrics"]["pav_top3_slate_size"] is None
    assert partial_report["metrics"]["pav_top3_nuanced_share"] is None

    # Exact Schulze rank tie between initial and nuanced must report TIE.
    tie_report = np_bench.evaluate_nuanced_propositions(
        participants_df=participants_df,
        candidates_df=candidates_df,
        approval_matrix=approval_matrix,
        generation_stats=gen_stats,
        schulze_ranks={by_id["init_1"]: 1, by_id["nuanced_1"]: 1},
    )
    assert (
        tie_report["metrics"]["head_to_head_schulze_winner_is_nuanced"] is None
    )
    assert tie_report["metrics"]["head_to_head_schulze_outcome"] == "tie"
    tie_md = np_bench.format_benchmark_report(tie_report)
    assert "Head-to-Head Schulze Winner is Nuanced=TIE" in tie_md

  def test_save_empty_nuanced_csv_preserves_header_and_multiline_md_escaped(
      self, tmp_path: pathlib.Path
  ):
    """Verifies empty nuanced CSV has header and multiline cells stay single-line."""
    participants_df = sj_bench.load_participants_dataset()
    initial_df = np_bench.load_initial_propositions_dataset()
    candidates_df, gen_stats = np_bench.build_unified_candidates_dataframe(
        initial_df, ["Line one\nLine two | pipe"]
    )
    pids = participants_df["participant_id"].tolist()
    approval_matrix = pd.DataFrame(
        {p: [True] * len(pids) for p in candidates_df["proposition"]},
        index=pids,
    )
    report = np_bench.evaluate_nuanced_propositions(
        participants_df=participants_df,
        candidates_df=candidates_df,
        approval_matrix=approval_matrix,
        generation_stats=gen_stats,
    )
    written = np_bench.save_benchmark_artifacts(
        report,
        tmp_path,
        nuanced_propositions_list=[],
    )
    assert (
        np_bench.load_nuanced_propositions_csv(
            written["generated_nuanced_propositions_csv"]
        )
        == []
    )
    md = written["report_md"].read_text(encoding="utf-8")
    table_lines = [line for line in md.splitlines() if "`nuanced_1`" in line]
    assert any("Line one Line two / pipe |" in line for line in table_lines)


class TestCLI:
  """Tests for the nuanced proposition benchmark CLI modes."""

  def test_cli_validate_only(self, capsys):
    """Verifies --validate_only checks default files without network calls."""
    rc = np_bench.main(["--validate_only"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "18 participants and 6 initial propositions across 3 topics" in (
        captured.out
    )

  def test_cli_run_benchmark(self, tmp_path: pathlib.Path):
    """Verifies --run_benchmark generates, scores, and writes all artifacts."""
    participants_df = sj_bench.load_participants_dataset()
    pids = participants_df["participant_id"].tolist()
    nuanced = ["Synthesized proposition combining cursive, arts, and review."]
    observed_batch_sizes: list[int] = []

    async def _fake_score(
        *, participants_df, propositions_df, approval_batch_size=15, **_kwargs
    ):  # pylint: disable=redefined-outer-name
      del participants_df
      observed_batch_sizes.append(approval_batch_size)
      props = propositions_df["proposition"].tolist()
      mat = pd.DataFrame({p: [True] * len(pids) for p in props}, index=pids)
      ranks = {p: idx + 1 for idx, p in enumerate(props)}
      return pd.DataFrame(), mat, ranks, ranks

    out_dir = tmp_path / "run_out"
    with (
        mock.patch.object(
            np_bench.model_factory, "get_model", return_value=mock.MagicMock()
        ),
        mock.patch.object(
            np_bench,
            "generate_nuanced_candidates",
            new=mock.AsyncMock(return_value=nuanced),
        ),
        mock.patch.object(
            np_bench.sj_bench,
            "run_jury_scoring",
            new=mock.AsyncMock(side_effect=_fake_score),
        ),
    ):
      rc = np_bench.main([
          "--run_benchmark",
          "--generation_model_name",
          "gemini-3.5-flash",
          "--jury_model_name",
          "gemini-3.5-flash-lite",
          "--output_dir",
          str(out_dir),
      ])

    assert rc == 0
    assert observed_batch_sizes == [1]
    assert (out_dir / "nuanced_proposition_benchmark_report.json").exists()
    assert (out_dir / "nuanced_proposition_benchmark_report.md").exists()
    assert (out_dir / "generated_nuanced_propositions.csv").exists()
    assert (out_dir / "approval_matrix.csv").exists()

    report = json.loads(
        (out_dir / "nuanced_proposition_benchmark_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["run_metadata"]["generation_model_name"] == "gemini-3.5-flash"
    assert report["run_metadata"]["jury_model_name"] == "gemini-3.5-flash-lite"
    assert report["run_metadata"]["approval_batch_size"] == 1
    assert report["run_metadata"]["requested_combinations"] == 8

    md = (out_dir / "nuanced_proposition_benchmark_report.md").read_text(
        encoding="utf-8"
    )
    assert "**Approval Batch Size:** 1" in md
    assert "**Requested Combinations:** 8" in md

  def test_cli_run_benchmark_fails_fast_on_empty_nuanced_list(self):
    """Verifies main() aborts before jury scoring when generation returns []."""
    with (
        mock.patch.object(
            np_bench.model_factory, "get_model", return_value=mock.MagicMock()
        ),
        mock.patch.object(
            np_bench,
            "generate_nuanced_candidates",
            new=mock.AsyncMock(return_value=[]),
        ),
        mock.patch.object(
            np_bench.sj_bench,
            "run_jury_scoring",
            new=mock.AsyncMock(
                side_effect=AssertionError("Jury should not run on empty list")
            ),
        ),
    ):
      with pytest.raises(RuntimeError, match="no nuanced propositions"):
        np_bench.main(["--run_benchmark"])

  def test_cli_score_only_skips_generation(self, tmp_path: pathlib.Path):
    """Verifies --score_only scores saved --nuanced_csv without generating."""
    participants_df = sj_bench.load_participants_dataset()
    pids = participants_df["participant_id"].tolist()
    nuanced_csv = tmp_path / "saved_nuanced.csv"
    pd.DataFrame(
        [{"proposition": "Saved nuanced proposal for cross-judge scoring."}]
    ).to_csv(nuanced_csv, index=False)
    observed_batch_sizes: list[int] = []

    async def _fake_score(
        *, propositions_df, approval_batch_size=15, **_kwargs
    ):
      observed_batch_sizes.append(approval_batch_size)
      props = propositions_df["proposition"].tolist()
      mat = pd.DataFrame({p: [True] * len(pids) for p in props}, index=pids)
      ranks = {p: idx + 1 for idx, p in enumerate(props)}
      return pd.DataFrame(), mat, ranks, ranks

    out_dir = tmp_path / "score_only_out"
    with (
        mock.patch.object(
            np_bench.model_factory, "get_model", return_value=mock.MagicMock()
        ),
        mock.patch.object(
            np_bench,
            "generate_nuanced_candidates",
            new=mock.AsyncMock(
                side_effect=AssertionError("Should not generate in score_only")
            ),
        ),
        mock.patch.object(
            np_bench.sj_bench,
            "run_jury_scoring",
            new=mock.AsyncMock(side_effect=_fake_score),
        ),
    ):
      rc = np_bench.main([
          "--score_only",
          "--nuanced_csv",
          str(nuanced_csv),
          "--jury_model_name",
          "gemini-3.5-flash-lite",
          "--approval_batch_size",
          "5",
          "--output_dir",
          str(out_dir),
      ])

    assert rc == 0
    assert observed_batch_sizes == [5]
    report = json.loads(
        (out_dir / "nuanced_proposition_benchmark_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["summary"]["nuanced_count"] == 1
    assert report["run_metadata"]["approval_batch_size"] == 5

  def test_cli_offline_approval_matrix_mode(
      self, tmp_path: pathlib.Path, caplog
  ):
    """Verifies offline evaluation handles whitespace, NaN, and missing cols."""
    participants_df = sj_bench.load_participants_dataset()
    initial_df = np_bench.load_initial_propositions_dataset()
    nuanced = ["Offline nuanced proposal."]
    candidates_df, _ = np_bench.build_unified_candidates_dataframe(
        initial_df, nuanced
    )
    pids = participants_df["participant_id"].tolist()

    nuanced_csv = tmp_path / "nuanced.csv"
    pd.DataFrame([{"proposition": p} for p in nuanced]).to_csv(
        nuanced_csv, index=False
    )
    matrix_csv = tmp_path / "approval_matrix.csv"
    # Include whitespace around index IDs, a Likert string, an empty cell
    # (NaN), omit one participant row, and omit one initial column to verify
    # warning and partial-participant header reporting.
    cols_to_include = candidates_df["proposition"].tolist()[1:]
    included_pids = pids[:-1]
    mat_data: dict[str, list[object]] = {}
    for p in cols_to_include:
      if p == nuanced[0]:
        mat_data[p] = ["Strongly Agree"] * (len(included_pids) - 1) + [""]
      else:
        mat_data[p] = [
            "+1" if i < 6 else "Disagree" for i in range(len(included_pids))
        ]
    mat = pd.DataFrame(mat_data, index=[f" {pid} " for pid in included_pids])
    mat.to_csv(matrix_csv, index=True, index_label="participant_id")

    out_dir = tmp_path / "offline_out"
    with caplog.at_level(logging.WARNING):
      rc = np_bench.main([
          "--approval_matrix_csv",
          str(matrix_csv),
          "--nuanced_csv",
          str(nuanced_csv),
          "--output_dir",
          str(out_dir),
      ])
    assert rc == 0
    assert "missing 1 of" in caplog.text
    assert "Missing/NaN approval cell" in caplog.text
    report = json.loads(
        (out_dir / "nuanced_proposition_benchmark_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["summary"]["total_participants"] == 18
    assert report["summary"]["scored_participants"] == 17
    assert report["metrics"]["best_nuanced_overall_approval"] == pytest.approx(
        1.0
    )
    assert report["metrics"]["nuanced_outperforms_mean_initial"]
    md = (out_dir / "nuanced_proposition_benchmark_report.md").read_text(
        encoding="utf-8"
    )
    assert "**Participants:** 18 (17 scored)" in md

  def test_cli_missing_conflicting_or_invalid_flags_raises(self):
    """Verifies mode exclusivity, missing flags, and >=1 int validation."""
    with pytest.raises(ValueError, match="Provide one of"):
      np_bench.main([])
    with pytest.raises(ValueError, match="--nuanced_csv is required"):
      np_bench.main(["--score_only"])
    with pytest.raises(ValueError, match="--nuanced_csv is required"):
      np_bench.main(["--approval_matrix_csv", "/tmp/matrix.csv"])

    with pytest.raises(SystemExit):
      np_bench.parse_args(["--validate_only", "--run_benchmark"])
    with pytest.raises(SystemExit):
      np_bench.parse_args(["--score_only", "--approval_matrix_csv", "m.csv"])
    with pytest.raises(SystemExit):
      np_bench.parse_args(["--run_benchmark", "--num_combinations", "0"])
    with pytest.raises(SystemExit):
      np_bench.parse_args(["--run_benchmark", "--approval_batch_size", "0"])
    with pytest.raises(SystemExit):
      np_bench.parse_args(["--run_benchmark", "--max_concurrent_calls", "0"])
