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
"""Unit tests for the initial proposition generation benchmark."""

import asyncio
import json
import pathlib
from unittest import mock

import pandas as pd
import pytest

from src.evals import proposition_generation_benchmark as pg_bench


class TestDatasetValidation:
  """Tests for loading and validating categorized survey and generated CSVs."""

  def test_default_categorized_dataset_invariants(self):
    """Verifies cursive_curriculum_18.csv has 18 rows, 3 topics, 6 opinions."""
    df = pg_bench.load_categorized_dataset()
    assert len(df) == 18
    assert df["topic"].nunique() == 3
    assert df["opinion"].nunique() == 6

    groups = pg_bench.extract_opinion_groups(df)
    assert len(groups) == 6
    assert [g["opinion_id"] for g in groups] == [
        "op_1",
        "op_2",
        "op_3",
        "op_4",
        "op_5",
        "op_6",
    ]
    all_pids: list[str] = []
    for grp in groups:
      all_pids.extend(grp["participant_ids"])
    assert len(all_pids) == 18
    assert len(set(all_pids)) == 18

  def test_invalid_categorized_csv_raises(self, tmp_path: pathlib.Path):
    """Verifies missing columns, empty CSV, duplicates, and <2 groups raise."""
    missing_quote = tmp_path / "missing_quote.csv"
    pd.DataFrame([{
        "participant_id": "p01",
        "topic": "T1",
        "opinion": "Op1",
        "survey_text": "Text",
    }]).to_csv(missing_quote, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
      pg_bench.load_categorized_dataset(missing_quote)

    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame(
        columns=["participant_id", "topic", "opinion", "quote", "survey_text"]
    ).to_csv(empty_csv, index=False)
    with pytest.raises(ValueError, match="is empty"):
      pg_bench.load_categorized_dataset(empty_csv)

    dup_pid = tmp_path / "dup_pid.csv"
    pd.DataFrame([
        {
            "participant_id": "p01",
            "topic": "T1",
            "opinion": "Op1",
            "quote": "Q1",
            "survey_text": "S1",
        },
        {
            "participant_id": "p01",
            "topic": "T2",
            "opinion": "Op2",
            "quote": "Q2",
            "survey_text": "S2",
        },
    ]).to_csv(dup_pid, index=False)
    with pytest.raises(ValueError, match="duplicate participant_id"):
      pg_bench.load_categorized_dataset(dup_pid)

    one_group = tmp_path / "one_group.csv"
    pd.DataFrame([
        {
            "participant_id": "p01",
            "topic": "T1",
            "opinion": "Op1",
            "quote": "Q1",
            "survey_text": "S1",
        },
        {
            "participant_id": "p02",
            "topic": "T1",
            "opinion": "Op1",
            "quote": "Q2",
            "survey_text": "S2",
        },
    ]).to_csv(one_group, index=False)
    with pytest.raises(ValueError, match="at least 2 distinct"):
      pg_bench.load_categorized_dataset(one_group)

    dup_opinion_across_topics = tmp_path / "dup_opinion_across_topics.csv"
    pd.DataFrame([
        {
            "participant_id": "p01",
            "topic": "T1",
            "opinion": "Shared Opinion",
            "quote": "Q1",
            "survey_text": "S1",
        },
        {
            "participant_id": "p02",
            "topic": "T2",
            "opinion": " shared   opinion ",
            "quote": "Q2",
            "survey_text": "S2",
        },
    ]).to_csv(dup_opinion_across_topics, index=False)
    with pytest.raises(ValueError, match="duplicate normalized opinion"):
      pg_bench.load_categorized_dataset(dup_opinion_across_topics)

    only_one_non_other = tmp_path / "only_one_non_other.csv"
    pd.DataFrame([
        {
            "participant_id": "p01",
            "topic": "T1",
            "opinion": "Op1",
            "quote": "Q1",
            "survey_text": "S1",
        },
        {
            "participant_id": "p02",
            "topic": "T2",
            "opinion": "Other",
            "quote": "Q2",
            "survey_text": "S2",
        },
    ]).to_csv(only_one_non_other, index=False)
    with pytest.raises(ValueError, match="at least 2 distinct non-Other"):
      pg_bench.load_categorized_dataset(only_one_non_other)

  def test_extract_opinion_groups_skips_other_normalizes_and_strips_ids(
      self, tmp_path: pathlib.Path
  ):
    """Verifies Other exclusion, normalized grouping, and stripped IDs."""
    # Direct DataFrame caller with case/whitespace variants, unstripped IDs,
    # and Other rows across two topics.
    df = pd.DataFrame([
        {
            "participant_id": " p01 ",
            "topic": "Topic A",
            "opinion": "Keep cursive",
            "quote": "Q1",
            "survey_text": "S1",
        },
        {
            "participant_id": "p02",
            "topic": " topic  a ",
            "opinion": "keep   cursive",
            "quote": "Q2",
            "survey_text": "S2",
        },
        {
            "participant_id": "p03",
            "topic": "Topic B",
            "opinion": "Focus on typing",
            "quote": "Q3",
            "survey_text": "S3",
        },
        {
            "participant_id": "p04",
            "topic": "Topic A",
            "opinion": "Other",
            "quote": "Q4",
            "survey_text": "S4",
        },
        {
            "participant_id": "p05",
            "topic": "Topic B",
            "opinion": " other ",
            "quote": "Q5",
            "survey_text": "S5",
        },
    ])
    groups = pg_bench.extract_opinion_groups(df)
    assert len(groups) == 2
    assert groups[0]["topic"] == "Topic A"
    assert groups[0]["opinion"] == "Keep cursive"
    assert groups[0]["participant_ids"] == ["p01", "p02"]
    assert groups[1]["opinion"] == "Focus on typing"
    assert groups[1]["participant_ids"] == ["p03"]

    # CSV with Other across multiple topics still loads cleanly when >=2
    # non-Other opinions exist, and coverage reaches 100% while Other
    # participants remain in the jury pool.
    csv_path = tmp_path / "with_other.csv"
    df_csv = df.copy()
    df_csv.loc[1, "topic"] = "Topic A"
    df_csv.loc[1, "opinion"] = "Keep cursive"
    df_csv.to_csv(csv_path, index=False)
    loaded = pg_bench.load_categorized_dataset(csv_path)
    csv_groups = pg_bench.extract_opinion_groups(loaded)
    assert len(csv_groups) == 2

    gen_df = pd.DataFrame([
        {
            "topic": g["topic"],
            "opinion": g["opinion"],
            "proposition": f"Clean statement for {g['opinion_id']}.",
        }
        for g in csv_groups
    ])
    cands, gen_stats, violations = pg_bench.build_unified_candidates_dataframe(
        csv_groups, gen_df, prop_count=2
    )
    assert gen_stats["opinion_coverage_rate"] == pytest.approx(1.0)
    all_pids = loaded["participant_id"].tolist()
    mat = pd.DataFrame(
        {p: [True] * len(all_pids) for p in cands["proposition"]},
        index=all_pids,
    )
    report = pg_bench.evaluate_proposition_generation(
        dataset_df=loaded,
        opinion_groups=csv_groups,
        candidates_df=cands,
        approval_matrix=mat,
        generation_stats=gen_stats,
        style_violations=violations,
    )
    assert report["summary"]["total_participants"] == 5
    assert report["summary"]["scored_participants"] == 5
    op1_gen = next(
        r for r in report["candidates"] if r["statement_id"] == "op_1_gen_1"
    )
    assert op1_gen["in_group_total"] == 2
    assert op1_gen["out_group_total"] == 3

  def test_load_generated_propositions_csv(self, tmp_path: pathlib.Path):
    """Verifies loading generated propositions CSV and missing-column errors."""
    csv_path = tmp_path / "gen.csv"
    pd.DataFrame([
        {
            "topic": "T1",
            "opinion": "Op1",
            "proposition": "  Clean statement. ",
            "reasoning": "Because quotes say so.",
        },
        {
            "topic": "T1",
            "opinion": "Op1",
            "proposition": "   ",
            "reasoning": "",
        },
    ]).to_csv(csv_path, index=False)
    loaded = pg_bench.load_generated_propositions_csv(csv_path)
    assert len(loaded) == 1
    assert loaded.iloc[0]["proposition"] == "Clean statement."
    assert loaded.iloc[0]["reasoning"] == "Because quotes say so."

    bad_csv = tmp_path / "bad_gen.csv"
    pd.DataFrame([{"topic": "T1", "proposition": "Missing opinion."}]).to_csv(
        bad_csv, index=False
    )
    with pytest.raises(ValueError, match="missing required columns"):
      pg_bench.load_generated_propositions_csv(bad_csv)

    with pytest.raises(FileNotFoundError):
      pg_bench.load_generated_propositions_csv(tmp_path / "missing.csv")


class TestStyleAndCandidateBuilding:
  """Tests for style checks, candidate deduplication, and generation wrapper."""

  def test_style_helpers(self):
    """Verifies single-sentence and declarative-framing heuristics."""
    assert pg_bench.is_single_sentence(
        "Brief U.S. history reading builds cursive skills."
    )
    assert pg_bench.is_single_sentence(
        "U.S.A. schools should balance cursive and typing."
    )
    assert pg_bench.is_single_sentence(
        "Hands-on projects, e.g. art, support student creativity."
    )
    assert not pg_bench.is_single_sentence(".")
    assert not pg_bench.is_single_sentence("...")
    assert not pg_bench.is_single_sentence("!?")
    assert not pg_bench.is_single_sentence(
        "First sentence here. Second sentence follows."
    )
    assert not pg_bench.is_single_sentence("Line one\nLine two")
    assert not pg_bench.is_single_sentence("- Bulleted proposition.")
    assert not pg_bench.is_single_sentence("1. Numbered proposition.")

    assert pg_bench.is_declarative_framing(
        "Hands-on arts enrichment supports student creativity."
    )
    assert not pg_bench.is_declarative_framing(
        "Should schools keep cursive handwriting?"
    )
    assert not pg_bench.is_declarative_framing(
        "We believe hands-on arts matter for every child."
    )
    assert not pg_bench.is_declarative_framing(
        "I think cursive helps with reading."
    )

  def test_build_unified_candidates_tracks_coverage_novelty_style_and_budget(
      self,
  ):
    """Verifies coverage, copies, duplicates, style issues, and budget check."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    g1, g2 = groups[0], groups[1]

    gen_df = pd.DataFrame([
        # Verbatim baseline for op_1 (counts toward coverage, not novel).
        {
            "topic": g1["topic"],
            "opinion": g1["opinion"],
            "proposition": g1["opinion"],
        },
        # Clean novel proposition for op_1.
        {
            "topic": g1["topic"],
            "opinion": g1["opinion"],
            "proposition": "Cursive instruction helps kids sign their names.",
        },
        # Duplicate of above (case/whitespace variant).
        {
            "topic": g1["topic"],
            "opinion": g1["opinion"],
            "proposition": "  cursive instruction helps kids sign their names.",
        },
        # Copy of op_2 under op_1 (cross-opinion copy).
        {
            "topic": g1["topic"],
            "opinion": g1["opinion"],
            "proposition": g2["opinion"],
        },
        # Style violation: multi-sentence + first-person framing (2nd novel).
        {
            "topic": g1["topic"],
            "opinion": g1["opinion"],
            "proposition": "We believe cursive matters. It helps reading.",
        },
        # 3rd novel for op_1 -> exceeds prop_count=2 budget.
        {
            "topic": g1["topic"],
            "opinion": g1["opinion"],
            "proposition": "Reading handwritten letters connects generations.",
        },
        # Unmatched group row.
        {
            "topic": "Unknown Topic",
            "opinion": "Unknown Opinion",
            "proposition": "Ignored row.",
        },
    ])

    candidates_df, stats, violations = (
        pg_bench.build_unified_candidates_dataframe(
            groups, gen_df, prop_count=2
        )
    )
    assert (candidates_df["source"] == "opinion_baseline").sum() == 6
    assert (candidates_df["source"] == "generated").sum() == 3
    assert stats["opinions_with_valid_output"] == 1
    assert stats["opinion_coverage_rate"] == pytest.approx(1 / 6)
    assert stats["opinions_with_novel_refinements"] == 1
    assert stats["verbatim_assigned_opinion_rows"] == 1
    assert stats["novel_count"] == 3
    assert stats["exact_other_opinion_copies"] == 1
    assert stats["duplicate_generated"] == 1
    assert stats["unmatched_group_rows"] == 1
    assert stats["within_budget_opinions"] == 5
    assert stats["within_budget_rate"] == pytest.approx(5 / 6)
    assert stats["single_sentence_rate"] == pytest.approx(2 / 3)
    assert stats["declarative_framing_rate"] == pytest.approx(2 / 3)

    issue_types = {v["issue"] for v in violations}
    assert "cross_opinion_copy" in issue_types
    assert "not_single_sentence" in issue_types
    assert "non_declarative_framing" in issue_types
    assert "exceeded_prop_count (3>2)" in issue_types

  def test_run_proposition_generation_delegates_and_flattens(self):
    """Verifies direct delegation to proposition_generator.generate_propositions."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    fake_model = mock.MagicMock()

    merged_df = pd.DataFrame([
        {
            "topic": groups[0]["topic"],
            "opinion": groups[0]["opinion"],
            "has_parsed_llm_output": True,
            "propositions": pd.DataFrame([
                {"proposition": "Prop A.", "reasoning": "Reason A."},
                {"proposition": "Prop B.", "reasoning": "Reason B."},
            ]),
        },
        {
            "topic": groups[1]["topic"],
            "opinion": groups[1]["opinion"],
            "has_parsed_llm_output": False,
            "propositions": pd.DataFrame(columns=["proposition", "reasoning"]),
        },
    ])
    fake_stats = pd.DataFrame(
        {"combined_tokens": [100, 100], "is_success": [True, False]}
    )

    with mock.patch.object(
        pg_bench.proposition_generator,
        "generate_propositions",
        new=mock.AsyncMock(return_value=(merged_df, fake_stats)),
    ) as mock_gen:
      flat, stats = asyncio.run(
          pg_bench.run_proposition_generation(
              df,
              model=fake_model,
              prop_count=3,
              include_opinion=False,
              reasoning=True,
              additional_context="District context.",
              max_concurrent_calls=4,
          )
      )

    assert len(flat) == 2
    assert list(flat["proposition"]) == ["Prop A.", "Prop B."]
    assert list(flat["reasoning"]) == ["Reason A.", "Reason B."]
    assert list(flat["has_parsed_llm_output"]) == [True, True]
    assert len(stats) == 2
    assert pg_bench._count_llm_api_failures(stats) == 1
    _, call_kwargs = mock_gen.call_args
    assert call_kwargs["model"] is fake_model
    assert call_kwargs["prop_count"] == 3
    assert not call_kwargs["include_opinion"]
    assert call_kwargs["reasoning"]
    assert call_kwargs["additional_context"] == "District context."
    assert call_kwargs["max_concurrent_calls"] == 4

  def test_backfilled_failed_parses_do_not_mask_coverage(
      self, tmp_path: pathlib.Path
  ):
    """Verifies include_opinion backfill does not inflate opinion coverage."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)

    # 1 group parsed cleanly with a novel proposition; 5 groups failed and were
    # backfilled with their verbatim opinion (has_parsed_llm_output=False).
    gen_rows = [
        {
            "topic": groups[0]["topic"],
            "opinion": groups[0]["opinion"],
            "proposition": "Clean novel statement for op_1.",
            "has_parsed_llm_output": True,
        },
    ]
    for grp in groups[1:]:
      gen_rows.append({
          "topic": grp["topic"],
          "opinion": grp["opinion"],
          "proposition": grp["opinion"],
          "has_parsed_llm_output": False,
      })
    gen_df = pd.DataFrame(gen_rows)
    stats_df = pd.DataFrame({"is_success": [True] + [False] * 5})

    _, stats, _ = pg_bench.build_unified_candidates_dataframe(
        groups, gen_df, prop_count=2, llm_response_stats=stats_df
    )
    assert stats["opinions_with_valid_output"] == 1
    assert stats["opinion_coverage_rate"] == pytest.approx(1 / 6)
    assert stats["llm_api_failures"] == 5

    # Round-trip through generated_propositions.csv preserves the column.
    csv_path = tmp_path / "gen.csv"
    gen_df.to_csv(csv_path, index=False)
    reloaded = pg_bench.load_generated_propositions_csv(csv_path)
    assert reloaded["has_parsed_llm_output"].tolist() == [True] + [False] * 5
    _, csv_stats, _ = pg_bench.build_unified_candidates_dataframe(
        groups, reloaded, prop_count=2
    )
    assert csv_stats["opinions_with_valid_output"] == 1
    assert csv_stats["opinion_coverage_rate"] == pytest.approx(1 / 6)

  def test_style_compliance_includes_budget_and_excludes_dups(self):
    """Verifies within_budget_rate gates style_compliance_passed."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    g1 = groups[0]

    # Exceeds prop_count=1 budget -> style_compliance_passed must be False.
    over_budget_df = pd.DataFrame([
        {
            "topic": g1["topic"],
            "opinion": g1["opinion"],
            "proposition": "First clean declarative statement.",
        },
        {
            "topic": g1["topic"],
            "opinion": g1["opinion"],
            "proposition": "Second clean declarative statement.",
        },
    ])
    cands, gen_stats, violations = pg_bench.build_unified_candidates_dataframe(
        groups, over_budget_df, prop_count=1
    )
    report = pg_bench.evaluate_proposition_generation(
        dataset_df=df,
        opinion_groups=groups,
        candidates_df=cands,
        generation_stats=gen_stats,
        style_violations=violations,
    )
    assert report["generation"]["within_budget_rate"] == pytest.approx(5 / 6)
    assert report["metrics"]["style_compliance_passed"] is False

    # Within budget, with duplicate + unmatched row -> still passes style check.
    dup_df = pd.DataFrame([
        {
            "topic": g1["topic"],
            "opinion": g1["opinion"],
            "proposition": "Clean declarative statement.",
        },
        {
            "topic": g1["topic"],
            "opinion": g1["opinion"],
            "proposition": "clean declarative statement.",
        },
        {
            "topic": "Unknown",
            "opinion": "Unknown",
            "proposition": "Ignored row.",
        },
    ])
    cands2, gen_stats2, violations2 = (
        pg_bench.build_unified_candidates_dataframe(
            groups, dup_df, prop_count=1
        )
    )
    report2 = pg_bench.evaluate_proposition_generation(
        dataset_df=df,
        opinion_groups=groups,
        candidates_df=cands2,
        generation_stats=gen_stats2,
        style_violations=violations2,
    )
    assert report2["metrics"]["style_compliance_passed"] is True

  def test_null_and_nan_values_are_not_stringified_into_candidates(self):
    """Verifies None/NaN cells do not become literal 'None'/'nan' candidates."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    g1 = groups[0]
    cfg = pg_bench.PropositionGenerationBenchmarkConfig()

    merged_df = pd.DataFrame([{
        "topic": g1["topic"],
        "opinion": g1["opinion"],
        "has_parsed_llm_output": True,
        "propositions": pd.DataFrame([
            {"proposition": None, "reasoning": None},
            {"proposition": float("nan"), "reasoning": float("nan")},
            {"proposition": "Valid statement.", "reasoning": None},
        ]),
    }])
    flattened = pg_bench._flatten_world_model_df(merged_df, cfg)
    assert len(flattened) == 1
    assert flattened.iloc[0]["proposition"] == "Valid statement."
    assert flattened.iloc[0]["reasoning"] == ""

    direct_gen = pd.DataFrame([
        {
            "topic": g1["topic"],
            "opinion": g1["opinion"],
            "proposition": None,
        },
        {
            "topic": g1["topic"],
            "opinion": g1["opinion"],
            "proposition": float("nan"),
        },
        {
            "topic": g1["topic"],
            "opinion": g1["opinion"],
            "proposition": "Clean direct statement.",
        },
    ])
    cands, stats, _ = pg_bench.build_unified_candidates_dataframe(
        groups, direct_gen, prop_count=2
    )
    gen_props = cands.loc[
        cands["source"] == "generated", "proposition"
    ].tolist()
    assert gen_props == ["Clean direct statement."]
    assert stats["novel_count"] == 1


class TestEvaluationAndReporting:
  """Tests for jury evaluation, in-group faithfulness, reporting, and saving."""

  def test_evaluate_with_jury_faithfulness_lift_and_artifacts(
      self, tmp_path: pathlib.Path
  ):
    """Verifies in-group faithfulness, per-opinion lift, warnings, and outputs."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    pids = df["participant_id"].tolist()

    # Create 1 clean generated proposition per opinion + 1 unfaithful on op_1.
    gen_rows = []
    for grp in groups:
      gen_rows.append({
          "topic": grp["topic"],
          "opinion": grp["opinion"],
          "proposition": grp["opinion"],
      })
      gen_rows.append({
          "topic": grp["topic"],
          "opinion": grp["opinion"],
          "proposition": (
              f"Refined declarative statement for {grp['opinion_id']}."
          ),
      })
    gen_rows.append({
        "topic": groups[0]["topic"],
        "opinion": groups[0]["opinion"],
        "proposition": "Unfaithful drifted statement for op_1.",
    })
    gen_df = pd.DataFrame(gen_rows)
    candidates_df, gen_stats, violations = (
        pg_bench.build_unified_candidates_dataframe(
            groups, gen_df, prop_count=2
        )
    )

    group_pids = {g["opinion_id"]: set(g["participant_ids"]) for g in groups}
    matrix_data: dict[str, list[bool]] = {}
    for _, row in candidates_df.iterrows():
      sid = row["statement_id"]
      op_id = row["opinion_id"]
      prop = row["proposition"]
      in_set = group_pids[op_id]
      if row["source"] == "opinion_baseline":
        # Baseline approved only by its in-group participants.
        matrix_data[prop] = [pid in in_set for pid in pids]
      elif sid == "op_1_gen_2":
        # Unfaithful generated proposition: rejected by all op_1 participants.
        matrix_data[prop] = [pid not in in_set for pid in pids]
      else:
        # Strong faithful refinement: approved by in-group + 10 others.
        matrix_data[prop] = [
            (pid in in_set) or (idx < 10) for idx, pid in enumerate(pids)
        ]

    approval_matrix = pd.DataFrame(matrix_data, index=pids)
    by_id = dict(
        zip(candidates_df["statement_id"], candidates_df["proposition"])
    )
    schulze_ranks = {by_id["op_1_gen_1"]: 1, by_id["op_1"]: 2}
    pav_ranks = {by_id["op_1_gen_1"]: 1, by_id["op_1"]: 2}

    report = pg_bench.evaluate_proposition_generation(
        dataset_df=df,
        opinion_groups=groups,
        candidates_df=candidates_df,
        approval_matrix=approval_matrix,
        generation_stats=gen_stats,
        style_violations=violations,
        schulze_ranks=schulze_ranks,
        pav_ranks=pav_ranks,
    )

    assert report["summary"]["jury_scored"]
    assert report["summary"]["total_opinions"] == 6
    assert report["summary"]["novel_generated_count"] == 7

    metrics = report["metrics"]
    assert metrics["opinion_coverage_passed"]
    assert metrics["style_compliance_passed"]
    assert metrics["in_group_faithfulness_passed"]
    assert metrics["best_per_opinion_beats_baseline"]
    assert metrics["mean_best_per_opinion_lift"] > 0.0
    assert metrics["mean_out_group_approval_lift"] > 0.0
    assert metrics["opinions_improved_or_matched_rate"] == pytest.approx(1.0)
    assert metrics["head_to_head_schulze_winner_is_generated"]
    assert metrics["head_to_head_schulze_outcome"] == "generated"
    assert metrics["pav_top3_generated_count"] == 1
    assert metrics["pav_top3_slate_size"] == 2
    assert metrics["pav_top3_generated_share"] == pytest.approx(0.5)

    # Exactly op_1_gen_2 should trigger a low in-group faithfulness warning.
    assert len(report["faithfulness_warnings"]) == 1
    warn = report["faithfulness_warnings"][0]
    assert warn["statement_id"] == "op_1_gen_2"
    assert warn["in_group_approval"] == pytest.approx(0.0)
    assert warn["missing_in_group_ids"] == groups[0]["participant_ids"]

    written = pg_bench.save_benchmark_artifacts(
        report,
        tmp_path,
        dataset_df=df,
        candidates_df=candidates_df,
        approval_matrix=approval_matrix,
        generated_df=gen_df,
    )
    assert set(written) == {
        "report_json",
        "report_md",
        "per_opinion_summary_csv",
        "candidate_scores_csv",
        "approval_matrix_csv",
        "generated_propositions_csv",
    }
    loaded_json = json.loads(written["report_json"].read_text(encoding="utf-8"))
    assert loaded_json["summary"]["novel_generated_count"] == 7

    md_text = written["report_md"].read_text(encoding="utf-8")
    assert "## 1. Generation & Agreement Summary" in md_text
    assert "## 2. Candidate Propositions" in md_text
    assert "## 3. Participant × Proposition Approval Matrix" in md_text
    assert "## 4. Faithfulness & Style Audit" in md_text
    assert "### Low In-Group Faithfulness Warnings" in md_text
    assert "`op_1_gen_2`" in md_text
    assert "Informational (Breadth & Ranking):" in md_text
    assert "Schulze #1=Generated" in md_text
    assert "PAV Top-3 Slate Generated=1/2 (50.0%)" in md_text

  def test_h2h_partial_rank_guard_exact_tie_and_pav_slate(self):
    """Verifies partial rank dicts return None and exact ties report TIE."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    pids = df["participant_id"].tolist()
    gen_df = pd.DataFrame([
        {
            "topic": groups[0]["topic"],
            "opinion": groups[0]["opinion"],
            "proposition": "Generated proposition one.",
        },
        {
            "topic": groups[1]["topic"],
            "opinion": groups[1]["opinion"],
            "proposition": "Generated proposition two.",
        },
    ])
    candidates_df, gen_stats, violations = (
        pg_bench.build_unified_candidates_dataframe(groups, gen_df)
    )
    approval_matrix = pd.DataFrame(
        {p: [True] * len(pids) for p in candidates_df["proposition"]},
        index=pids,
    )
    by_id = dict(
        zip(candidates_df["statement_id"], candidates_df["proposition"])
    )

    partial = pg_bench.evaluate_proposition_generation(
        dataset_df=df,
        opinion_groups=groups,
        candidates_df=candidates_df,
        approval_matrix=approval_matrix,
        generation_stats=gen_stats,
        style_violations=violations,
        schulze_ranks={by_id["op_1"]: 1},
        pav_ranks={by_id["op_1"]: 1},
    )
    assert (
        partial["metrics"]["head_to_head_schulze_winner_is_generated"] is None
    )
    assert partial["metrics"]["head_to_head_schulze_outcome"] is None
    assert partial["metrics"]["pav_top3_generated_count"] is None
    assert partial["metrics"]["pav_top3_slate_size"] is None
    assert partial["metrics"]["pav_top3_generated_share"] is None

    tied = pg_bench.evaluate_proposition_generation(
        dataset_df=df,
        opinion_groups=groups,
        candidates_df=candidates_df,
        approval_matrix=approval_matrix,
        generation_stats=gen_stats,
        style_violations=violations,
        schulze_ranks={by_id["op_1"]: 1, by_id["op_1_gen_1"]: 1},
        pav_ranks={
            by_id["op_1"]: 1,
            by_id["op_1_gen_1"]: 2,
            by_id["op_2_gen_1"]: 3,
        },
    )
    assert tied["metrics"]["head_to_head_schulze_winner_is_generated"] is None
    assert tied["metrics"]["head_to_head_schulze_outcome"] == "tie"
    assert tied["metrics"]["pav_top3_generated_count"] == 2
    assert tied["metrics"]["pav_top3_slate_size"] == 3
    assert tied["metrics"]["pav_top3_generated_share"] == pytest.approx(2 / 3)
    md = pg_bench.format_benchmark_report(tied)
    assert "Schulze #1=Tie" in md
    assert "PAV Top-3 Slate Generated=2/3 (66.7%)" in md

  def test_evaluate_structural_only_without_approval_matrix(self):
    """Verifies style-only evaluation when approval_matrix is None."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    gen_df = pd.DataFrame([
        {
            "topic": grp["topic"],
            "opinion": grp["opinion"],
            "proposition": f"Clean statement for {grp['opinion_id']}.",
        }
        for grp in groups
    ])
    candidates_df, gen_stats, violations = (
        pg_bench.build_unified_candidates_dataframe(
            groups, gen_df, prop_count=2
        )
    )
    report = pg_bench.evaluate_proposition_generation(
        dataset_df=df,
        opinion_groups=groups,
        candidates_df=candidates_df,
        approval_matrix=None,
        generation_stats=gen_stats,
        style_violations=violations,
    )
    assert not report["summary"]["jury_scored"]
    assert report["metrics"]["opinion_coverage_passed"]
    assert report["metrics"]["style_compliance_passed"]
    assert report["metrics"]["in_group_faithfulness_passed"] is None
    assert report["metrics"]["mean_overall_approval_lift"] is None

    md = pg_bench.format_benchmark_report(report)
    assert "## 3. Participant × Proposition Approval Matrix" not in md
    assert "in-group faithfulness was not evaluated" in md
    assert (
        "satisfied style rules and in-group faithfulness thresholds" not in md
    )

  def test_faithfulness_threshold_strict_over_half(self):
    """Verifies default faithfulness threshold is strict > 0.5."""
    assert pg_bench.DEFAULT_FAITHFULNESS_THRESHOLD == pytest.approx(0.5)
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    pids = df["participant_id"].tolist()
    # op_1 has 3 participants; op_5 has 2 participants.
    op1 = groups[0]
    op5 = groups[4]
    assert len(op1["participant_ids"]) == 3
    assert len(op5["participant_ids"]) == 2

    gen_df = pd.DataFrame([
        {
            "topic": op1["topic"],
            "opinion": op1["opinion"],
            "proposition": "Two-thirds faithful statement for op_1.",
        },
        {
            "topic": op5["topic"],
            "opinion": op5["opinion"],
            "proposition": "Half-approved statement for op_5.",
        },
    ])
    cands, gen_stats, violations = pg_bench.build_unified_candidates_dataframe(
        groups, gen_df, prop_count=2
    )
    matrix_data: dict[str, list[bool]] = {}
    for _, row in cands.iterrows():
      prop = row["proposition"]
      sid = row["statement_id"]
      if sid == "op_1_gen_1":
        # 2/3 in-group (66.7% > 50% -> faithful).
        approved = set(op1["participant_ids"][:2])
        matrix_data[prop] = [p in approved for p in pids]
      elif sid == "op_5_gen_1":
        # 1/2 in-group (50.0% == 50% -> NOT faithful under strict > 0.5).
        approved = {op5["participant_ids"][0]}
        matrix_data[prop] = [p in approved for p in pids]
      else:
        matrix_data[prop] = [False] * len(pids)
    approval_matrix = pd.DataFrame(matrix_data, index=pids)

    report = pg_bench.evaluate_proposition_generation(
        dataset_df=df,
        opinion_groups=groups,
        candidates_df=cands,
        approval_matrix=approval_matrix,
        generation_stats=gen_stats,
        style_violations=violations,
    )
    warn_ids = [w["statement_id"] for w in report["faithfulness_warnings"]]
    assert warn_ids == ["op_5_gen_1"]
    per_op = {row["opinion_id"]: row for row in report["per_opinion"]}
    assert per_op["op_1"]["improved_or_matched"] is True
    assert per_op["op_5"]["improved_or_matched"] is False

  def test_best_gen_monotonic_when_faithful_candidate_dropped(self):
    """Verifies best_gen lift is monotonic when dropping a faithful candidate."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    pids = df["participant_id"].tolist()
    op1 = groups[0]
    in_set = set(op1["participant_ids"])
    out_pids = [p for p in pids if p not in in_set]

    def _eval(gen_props: list[str]) -> dict[str, object]:
      gen_df = pd.DataFrame([
          {"topic": op1["topic"], "opinion": op1["opinion"], "proposition": p}
          for p in gen_props
      ])
      cands, gen_stats, violations = (
          pg_bench.build_unified_candidates_dataframe(
              groups, gen_df, prop_count=2
          )
      )
      matrix_data: dict[str, list[bool]] = {}
      for _, row in cands.iterrows():
        prop = row["proposition"]
        if row["source"] == "opinion_baseline" and row["opinion_id"] == "op_1":
          # Baseline: 8/18 overall (3 in-group + 5 out-group).
          approved = in_set | set(out_pids[:5])
          matrix_data[prop] = [p in approved for p in pids]
        elif prop == "Faithful candidate.":
          # Faithful: 9/18 overall (3 in-group + 6 out-group).
          approved = in_set | set(out_pids[:6])
          matrix_data[prop] = [p in approved for p in pids]
        elif prop == "Unfaithful broad candidate.":
          # Unfaithful: 15/18 overall (0 in-group + 15 out-group).
          approved = set(out_pids)
          matrix_data[prop] = [p in approved for p in pids]
        else:
          matrix_data[prop] = [False] * len(pids)
      return pg_bench.evaluate_proposition_generation(
          dataset_df=df,
          opinion_groups=groups,
          candidates_df=cands,
          approval_matrix=pd.DataFrame(matrix_data, index=pids),
          generation_stats=gen_stats,
          style_violations=violations,
      )

    run_both = _eval(["Faithful candidate.", "Unfaithful broad candidate."])
    run_unfaithful_only = _eval(["Unfaithful broad candidate."])

    op1_both = run_both["per_opinion"][0]
    op1_only = run_unfaithful_only["per_opinion"][0]
    # Best overall lift stays identical (monotonic) at 15/18 - 8/18 = +7/18.
    assert op1_both["best_generated_overall_approval"] == pytest.approx(15 / 18)
    assert op1_only["best_generated_overall_approval"] == pytest.approx(15 / 18)
    assert op1_both["overall_approval_lift"] == pytest.approx(7 / 18)
    assert op1_only["overall_approval_lift"] == pytest.approx(7 / 18)
    # Faithfulness gating is reflected cleanly in improved_or_matched.
    assert op1_both["improved_or_matched"] is True
    assert op1_only["improved_or_matched"] is False

  def test_partial_coverage_reports_matched_baseline_and_denominator(self):
    """Verifies covered-only baseline matches covered best/lift and denominator."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    pids = df["participant_id"].tolist()

    # Only op_1 emits a novel proposition (moves 50% -> 66.7%); op_2..op_6 are
    # uncovered with high 100% baseline approval.
    gen_df = pd.DataFrame([{
        "topic": groups[0]["topic"],
        "opinion": groups[0]["opinion"],
        "proposition": "Covered novel proposition for op_1.",
    }])
    cands, gen_stats, violations = pg_bench.build_unified_candidates_dataframe(
        groups, gen_df, prop_count=2
    )
    matrix_data: dict[str, list[bool]] = {}
    for _, row in cands.iterrows():
      prop = row["proposition"]
      if row["statement_id"] == "op_1":
        matrix_data[prop] = [idx < 9 for idx in range(len(pids))]  # 9/18 = 50%
      elif row["statement_id"] == "op_1_gen_1":
        matrix_data[prop] = [idx < 12 for idx in range(len(pids))]  # 12/18
      else:
        matrix_data[prop] = [True] * len(pids)  # 18/18 = 100%
    report = pg_bench.evaluate_proposition_generation(
        dataset_df=df,
        opinion_groups=groups,
        candidates_df=cands,
        approval_matrix=pd.DataFrame(matrix_data, index=pids),
        generation_stats=gen_stats,
        style_violations=violations,
    )
    m = report["metrics"]
    assert m["covered_opinions_count"] == 1
    assert m["mean_covered_baseline_overall_approval"] == pytest.approx(9 / 18)
    assert m["mean_best_per_opinion_overall_approval"] == pytest.approx(12 / 18)
    assert m["mean_best_per_opinion_lift"] == pytest.approx(3 / 18)
    assert m["mean_best_per_opinion_overall_approval"] - m[
        "mean_covered_baseline_overall_approval"
    ] == pytest.approx(m["mean_best_per_opinion_lift"])
    assert m["opinions_improved_or_matched_count"] == 1
    assert m["opinions_improved_or_matched_rate"] == pytest.approx(1.0)
    assert m["opinions_improved_or_matched_overall_rate"] == pytest.approx(
        1 / 6
    )

    md = pg_bench.format_benchmark_report(report)
    assert "1/6 covered opinions" in md
    assert "1/1 (100.0%) of covered; 1/6 overall" in md

  def test_macro_averaged_lift_avoids_simpsons_paradox(self):
    """Verifies macro-averaged per-opinion lift avoids Simpson's paradox."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    pids = df["participant_id"].tolist()
    op1, op2 = groups[0], groups[1]

    # op_1 (high baseline 15/18) emits 2 candidates each -1/18 worse (14/18).
    # op_2 (low baseline 3/18) emits 1 candidate -1/18 worse (2/18).
    # Flat candidate mean is (14+14+2)/3 / 18 = 10/18 > 9/18 (spurious +5.6pp),
    # whereas macro-averaged lift is exact -1/18 (-5.6pp).
    gen_df = pd.DataFrame([
        {
            "topic": op1["topic"],
            "opinion": op1["opinion"],
            "proposition": "Op1 candidate one.",
        },
        {
            "topic": op1["topic"],
            "opinion": op1["opinion"],
            "proposition": "Op1 candidate two.",
        },
        {
            "topic": op2["topic"],
            "opinion": op2["opinion"],
            "proposition": "Op2 candidate one.",
        },
    ])
    cands, gen_stats, violations = pg_bench.build_unified_candidates_dataframe(
        groups, gen_df, prop_count=2
    )
    op1_in = set(op1["participant_ids"])
    op2_in = set(op2["participant_ids"])
    op1_out = [p for p in pids if p not in op1_in]
    op2_out = [p for p in pids if p not in op2_in]

    matrix_data: dict[str, list[bool]] = {}
    for _, row in cands.iterrows():
      sid = row["statement_id"]
      prop = row["proposition"]
      if sid == "op_1":
        # 3 in-group + 12 out-group = 15/18 overall (12/15 out-group).
        approved = op1_in | set(op1_out[:12])
        matrix_data[prop] = [p in approved for p in pids]
      elif sid in ("op_1_gen_1", "op_1_gen_2"):
        # 3 in-group + 11 out-group = 14/18 overall (11/15 out-group).
        approved = op1_in | set(op1_out[:11])
        matrix_data[prop] = [p in approved for p in pids]
      elif sid == "op_2":
        # 0 in-group + 3 out-group = 3/18 overall (3/13 out-group).
        approved = set(op2_out[:3])
        matrix_data[prop] = [p in approved for p in pids]
      elif sid == "op_2_gen_1":
        # 0 in-group + 2 out-group = 2/18 overall (2/13 out-group).
        approved = set(op2_out[:2])
        matrix_data[prop] = [p in approved for p in pids]
      else:
        matrix_data[prop] = [False] * len(pids)

    report = pg_bench.evaluate_proposition_generation(
        dataset_df=df,
        opinion_groups=groups,
        candidates_df=cands,
        approval_matrix=pd.DataFrame(matrix_data, index=pids),
        generation_stats=gen_stats,
        style_violations=violations,
    )
    m = report["metrics"]
    # Flat candidate mean is higher than matched baseline (Simpson's paradox).
    assert m["mean_generated_overall_approval"] == pytest.approx(10 / 18)
    assert m["mean_covered_baseline_overall_approval"] == pytest.approx(9 / 18)
    # Macro-averaged lifts correctly show negative lift for both overall & out.
    assert m["mean_per_opinion_generated_overall_approval"] == pytest.approx(
        8 / 18
    )
    assert m["mean_overall_approval_lift"] == pytest.approx(-1 / 18)
    assert m["mean_out_group_approval_lift"] == pytest.approx(
        ((-1 / 15) + (-1 / 13)) / 2
    )

  def test_partial_approval_matrix_reports_scored_participants_and_strips_ids(
      self,
  ):
    """Verifies scored_participants header and unstripped ID matching."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    # Introduce unstripped IDs in direct caller inputs.
    groups_unstripped = [
        {**g, "participant_ids": [f" {pid} " for pid in g["participant_ids"]]}
        for g in groups
    ]
    gen_df = pd.DataFrame([{
        "topic": groups[0]["topic"],
        "opinion": groups[0]["opinion"],
        "proposition": "Clean statement for op_1.",
    }])
    cands, gen_stats, violations = pg_bench.build_unified_candidates_dataframe(
        groups_unstripped, gen_df, prop_count=2
    )
    subset_pids = df["participant_id"].tolist()[:10]
    mat = pd.DataFrame(
        {p: [True] * len(subset_pids) for p in cands["proposition"]},
        index=subset_pids,
    )
    report = pg_bench.evaluate_proposition_generation(
        dataset_df=df,
        opinion_groups=groups_unstripped,
        candidates_df=cands,
        approval_matrix=mat,
        generation_stats=gen_stats,
        style_violations=violations,
    )
    assert report["summary"]["total_participants"] == 18
    assert report["summary"]["scored_participants"] == 10
    op1_gen = next(
        r for r in report["candidates"] if r["statement_id"] == "op_1_gen_1"
    )
    assert op1_gen["in_group_total"] == len(groups[0]["participant_ids"])
    md = pg_bench.format_benchmark_report(report)
    assert "**Participants:** 18 (10 scored)" in md

  def test_evaluate_preserves_na_votes_in_counts_and_faithfulness(self):
    """Verifies NA/missing cells are excluded from denominators and warnings."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    pids = df["participant_id"].tolist()
    op1 = groups[0]  # 3 in-group participants
    in_pids = op1["participant_ids"]
    out_pids = [p for p in pids if p not in set(in_pids)]

    gen_df = pd.DataFrame([
        {
            "topic": op1["topic"],
            "opinion": op1["opinion"],
            "proposition": "Drifted statement with missing vote.",
        },
        {
            "topic": op1["topic"],
            "opinion": op1["opinion"],
            "proposition": "All missing statement.",
        },
    ])
    cands, gen_stats, violations = pg_bench.build_unified_candidates_dataframe(
        groups, gen_df, prop_count=2
    )
    matrix_data: dict[str, list[object]] = {}
    for _, row in cands.iterrows():
      prop = row["proposition"]
      sid = row["statement_id"]
      if sid == "op_1_gen_1":
        # in-group: 1 True, 1 False, 1 NA -> 1/2 = 50% (<= 50% -> warning,
        # missing_in_group_ids lists only the False participant, not NA).
        # out-group: 10 True, 4 False, 1 NA -> 10/14.
        col = []
        for pid in pids:
          if pid == in_pids[0]:
            col.append("Agree")
          elif pid == in_pids[1]:
            col.append("Disagree")
          elif pid == in_pids[2]:
            col.append(float("nan"))
          elif pid == out_pids[0]:
            col.append(None)
          elif pid in out_pids[1:11]:
            col.append("Agree")
          else:
            col.append("Disagree")
        matrix_data[prop] = col
      elif sid == "op_1_gen_2":
        # All missing -> None approval, 0 total_votes, no crash.
        matrix_data[prop] = [float("nan")] * len(pids)
      else:
        matrix_data[prop] = ["Agree"] * len(pids)

    mat = pd.DataFrame(matrix_data, index=pids)
    report = pg_bench.evaluate_proposition_generation(
        dataset_df=df,
        opinion_groups=groups,
        candidates_df=cands,
        approval_matrix=mat,
        generation_stats=gen_stats,
        style_violations=violations,
    )
    gen1 = next(
        r for r in report["candidates"] if r["statement_id"] == "op_1_gen_1"
    )
    assert gen1["total_votes"] == 16
    assert gen1["approve_count"] == 11
    assert gen1["overall_approval"] == pytest.approx(11 / 16)
    assert gen1["in_group_total"] == 2
    assert gen1["in_group_approve_count"] == 1
    assert gen1["in_group_approval"] == pytest.approx(0.5)
    assert gen1["out_group_total"] == 14
    assert gen1["out_group_approve_count"] == 10
    assert gen1["out_group_approval"] == pytest.approx(10 / 14)

    gen2 = next(
        r for r in report["candidates"] if r["statement_id"] == "op_1_gen_2"
    )
    assert gen2["total_votes"] == 0
    assert gen2["overall_approval"] is None
    assert gen2["in_group_total"] == 0
    assert gen2["in_group_approval"] is None

    assert len(report["faithfulness_warnings"]) == 1
    warn = report["faithfulness_warnings"][0]
    assert warn["statement_id"] == "op_1_gen_1"
    assert warn["missing_in_group_ids"] == [in_pids[1]]

    md = pg_bench.format_benchmark_report(
        report, dataset_df=df, candidates_df=cands, approval_matrix=mat
    )
    assert "`?` = Missing" in md
    assert " | ? | " in md


class TestCLI:
  """Tests for the proposition generation benchmark CLI modes."""

  def test_cli_validate_only(self, capsys):
    """Verifies --validate_only checks default dataset offline."""
    rc = pg_bench.main(["--validate_only"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "18 participants across 3 topics and 6 opinion groups" in (
        captured.out
    )

  def test_cli_generate_only(self, tmp_path: pathlib.Path):
    """Verifies --generate_only runs generation without jury scoring."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    gen_df = pd.DataFrame([
        {
            "topic": g["topic"],
            "opinion": g["opinion"],
            "proposition": f"Generated statement for {g['opinion_id']}.",
        }
        for g in groups
    ])
    out_dir = tmp_path / "gen_only"
    with (
        mock.patch.object(
            pg_bench.model_factory, "get_model", return_value=mock.MagicMock()
        ),
        mock.patch.object(
            pg_bench,
            "run_proposition_generation",
            new=mock.AsyncMock(return_value=(gen_df, pd.DataFrame())),
        ),
        mock.patch.object(
            pg_bench.sj_bench,
            "run_jury_scoring",
            new=mock.AsyncMock(
                side_effect=AssertionError("Should not score in generate_only")
            ),
        ),
    ):
      rc = pg_bench.main([
          "--generate_only",
          "--generation_model_name",
          "gemini-3.5-flash",
          "--output_dir",
          str(out_dir),
      ])

    assert rc == 0
    assert (out_dir / "generated_propositions.csv").exists()
    assert not (out_dir / "approval_matrix.csv").exists()

  def test_cli_run_benchmark(self, tmp_path: pathlib.Path):
    """Verifies --run_benchmark generates, scores, and writes all artifacts."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    pids = df["participant_id"].tolist()
    gen_df = pd.DataFrame([
        {
            "topic": g["topic"],
            "opinion": g["opinion"],
            "proposition": f"Generated statement for {g['opinion_id']}.",
        }
        for g in groups
    ])

    observed_batch_sizes: list[int] = []

    async def _fake_score(
        *, propositions_df, approval_batch_size=15, **_kwargs
    ):
      observed_batch_sizes.append(approval_batch_size)
      props = propositions_df["proposition"].tolist()
      mat = pd.DataFrame({p: [True] * len(pids) for p in props}, index=pids)
      ranks = {p: idx + 1 for idx, p in enumerate(props)}
      return pd.DataFrame(), mat, ranks, ranks

    out_dir = tmp_path / "run_out"
    with (
        mock.patch.object(
            pg_bench.model_factory, "get_model", return_value=mock.MagicMock()
        ),
        mock.patch.object(
            pg_bench,
            "run_proposition_generation",
            new=mock.AsyncMock(return_value=(gen_df, pd.DataFrame())),
        ),
        mock.patch.object(
            pg_bench.sj_bench,
            "run_jury_scoring",
            new=mock.AsyncMock(side_effect=_fake_score),
        ),
    ):
      rc = pg_bench.main([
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
    assert (out_dir / "proposition_generation_benchmark_report.json").exists()
    assert (out_dir / "proposition_generation_benchmark_report.md").exists()
    assert (out_dir / "generated_propositions.csv").exists()
    assert (out_dir / "approval_matrix.csv").exists()
    report = json.loads(
        (out_dir / "proposition_generation_benchmark_report.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["run_metadata"]["generation_model_name"] == "gemini-3.5-flash"
    assert report["run_metadata"]["jury_model_name"] == "gemini-3.5-flash-lite"
    assert report["run_metadata"]["approval_batch_size"] == 1
    md = (out_dir / "proposition_generation_benchmark_report.md").read_text(
        encoding="utf-8"
    )
    assert "**Approval Batch Size:** 1" in md

  def test_cli_fails_fast_on_api_or_parse_failure_zero_novel(self):
    """Verifies main() raises RuntimeError when API/parse failures yield 0 novel."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    # All 6 groups backfilled verbatim after failed parses.
    backfilled_fail = pd.DataFrame([
        {
            "topic": g["topic"],
            "opinion": g["opinion"],
            "proposition": g["opinion"],
            "has_parsed_llm_output": False,
        }
        for g in groups
    ])
    fail_stats = pd.DataFrame({"is_success": [False] * 6})
    with (
        mock.patch.object(
            pg_bench.model_factory, "get_model", return_value=mock.MagicMock()
        ),
        mock.patch.object(
            pg_bench,
            "run_proposition_generation",
            new=mock.AsyncMock(return_value=(backfilled_fail, fail_stats)),
        ),
        mock.patch.object(
            pg_bench.sj_bench,
            "run_jury_scoring",
            new=mock.AsyncMock(
                side_effect=AssertionError("Jury should not run on failure")
            ),
        ),
    ):
      with pytest.raises(RuntimeError, match="failed to produce valid output"):
        pg_bench.main(["--run_benchmark"])

    # Partial failure (1/6 succeeded with novel prop, 5/6 failed) also aborts.
    partial_fail_rows = [{
        "topic": groups[0]["topic"],
        "opinion": groups[0]["opinion"],
        "proposition": "Novel statement for op_1.",
        "has_parsed_llm_output": True,
    }] + [
        {
            "topic": g["topic"],
            "opinion": g["opinion"],
            "proposition": g["opinion"],
            "has_parsed_llm_output": False,
        }
        for g in groups[1:]
    ]
    partial_fail_stats = pd.DataFrame({"is_success": [True] + [False] * 5})
    with (
        mock.patch.object(
            pg_bench.model_factory, "get_model", return_value=mock.MagicMock()
        ),
        mock.patch.object(
            pg_bench,
            "run_proposition_generation",
            new=mock.AsyncMock(
                return_value=(
                    pd.DataFrame(partial_fail_rows),
                    partial_fail_stats,
                )
            ),
        ),
        mock.patch.object(
            pg_bench.sj_bench,
            "run_jury_scoring",
            new=mock.AsyncMock(
                side_effect=AssertionError(
                    "Jury should not run on partial failure"
                )
            ),
        ),
    ):
      with pytest.raises(RuntimeError, match="failed to produce valid output"):
        pg_bench.main(["--run_benchmark"])

  def test_cli_valid_zero_novel_skips_jury_and_writes_artifacts(
      self, tmp_path: pathlib.Path, caplog
  ):
    """Verifies clean 0-novel runs warn, skip jury, and still write artifacts."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    verbatim_ok = pd.DataFrame([
        {
            "topic": g["topic"],
            "opinion": g["opinion"],
            "proposition": g["opinion"],
            "has_parsed_llm_output": True,
        }
        for g in groups
    ])
    ok_stats = pd.DataFrame({"is_success": [True] * 6})

    # 1. --run_benchmark with valid verbatim-only output.
    run_dir = tmp_path / "clean_zero_novel"
    with (
        mock.patch.object(
            pg_bench.model_factory, "get_model", return_value=mock.MagicMock()
        ),
        mock.patch.object(
            pg_bench,
            "run_proposition_generation",
            new=mock.AsyncMock(return_value=(verbatim_ok, ok_stats)),
        ),
        mock.patch.object(
            pg_bench.sj_bench,
            "run_jury_scoring",
            new=mock.AsyncMock(
                side_effect=AssertionError("Jury should be skipped on 0 novel")
            ),
        ),
    ):
      with caplog.at_level("WARNING"):
        rc = pg_bench.main(["--run_benchmark", "--output_dir", str(run_dir)])
    assert rc == 0
    assert "0 novel propositions" in caplog.text
    assert (run_dir / "proposition_generation_benchmark_report.json").exists()
    assert (run_dir / "generated_propositions.csv").exists()
    assert not (run_dir / "approval_matrix.csv").exists()

    # 2. prop_count=0 with include_opinion=True runs verbatim fast path without
    # a model, while CLI --prop_count 1 with --include_opinion calls the model.
    fast_flat, _ = asyncio.run(
        pg_bench.run_proposition_generation(
            df, model=None, prop_count=0, include_opinion=True
        )
    )
    assert len(fast_flat) == 6
    assert fast_flat["has_parsed_llm_output"].all()

    prop1_dir = tmp_path / "prop_count_1"
    with (
        mock.patch.object(
            pg_bench.model_factory, "get_model", return_value=mock.MagicMock()
        ) as mock_get_model,
        mock.patch.object(
            pg_bench,
            "run_proposition_generation",
            new=mock.AsyncMock(return_value=(verbatim_ok, ok_stats)),
        ),
        mock.patch.object(
            pg_bench.sj_bench,
            "run_jury_scoring",
            new=mock.AsyncMock(
                side_effect=AssertionError("Jury should be skipped")
            ),
        ),
    ):
      rc_prop1 = pg_bench.main([
          "--run_benchmark",
          "--prop_count",
          "1",
          "--include_opinion",
          "--output_dir",
          str(prop1_dir),
      ])
    assert rc_prop1 == 0
    mock_get_model.assert_called_once()
    assert (prop1_dir / "proposition_generation_benchmark_report.md").exists()

    # 3. --score_only with a valid verbatim-only CSV skips jury and writes.
    score_dir = tmp_path / "score_only_zero_novel"
    verbatim_csv = run_dir / "generated_propositions.csv"
    with mock.patch.object(
        pg_bench.sj_bench,
        "run_jury_scoring",
        new=mock.AsyncMock(
            side_effect=AssertionError("Jury should be skipped")
        ),
    ):
      rc_score = pg_bench.main([
          "--score_only",
          "--generated_csv",
          str(verbatim_csv),
          "--output_dir",
          str(score_dir),
      ])
    assert rc_score == 0
    assert (score_dir / "proposition_generation_benchmark_report.json").exists()
    assert not (score_dir / "approval_matrix.csv").exists()

  def test_cli_score_only_and_offline_modes(self, tmp_path: pathlib.Path):
    """Verifies --score_only, --approval_matrix_csv, and --generated_csv."""
    df = pg_bench.load_categorized_dataset()
    groups = pg_bench.extract_opinion_groups(df)
    pids = df["participant_id"].tolist()
    gen_df = pd.DataFrame([
        {
            "topic": g["topic"],
            "opinion": g["opinion"],
            "proposition": f"Saved statement for {g['opinion_id']}.",
        }
        for g in groups
    ])
    gen_csv = tmp_path / "saved_gen.csv"
    gen_df.to_csv(gen_csv, index=False)

    # 1. Style-only offline mode (--generated_csv alone).
    rc_style = pg_bench.main(["--generated_csv", str(gen_csv)])
    assert rc_style == 0

    # 2. --score_only mode (skips generation, runs jury scoring).
    observed_batch_sizes: list[int] = []

    async def _fake_score(
        *, propositions_df, approval_batch_size=15, **_kwargs
    ):
      observed_batch_sizes.append(approval_batch_size)
      props = propositions_df["proposition"].tolist()
      mat = pd.DataFrame({p: [True] * len(pids) for p in props}, index=pids)
      ranks = {p: idx + 1 for idx, p in enumerate(props)}
      return pd.DataFrame(), mat, ranks, ranks

    score_dir = tmp_path / "score_only"
    with (
        mock.patch.object(
            pg_bench.model_factory, "get_model", return_value=mock.MagicMock()
        ),
        mock.patch.object(
            pg_bench,
            "run_proposition_generation",
            new=mock.AsyncMock(
                side_effect=AssertionError("Should not generate in score_only")
            ),
        ),
        mock.patch.object(
            pg_bench.sj_bench,
            "run_jury_scoring",
            new=mock.AsyncMock(side_effect=_fake_score),
        ),
    ):
      rc_score = pg_bench.main([
          "--score_only",
          "--generated_csv",
          str(gen_csv),
          "--approval_batch_size",
          "4",
          "--output_dir",
          str(score_dir),
      ])
    assert rc_score == 0
    assert observed_batch_sizes == [4]
    assert (score_dir / "approval_matrix.csv").exists()

    # 3. Offline matrix re-evaluation (--approval_matrix_csv + --generated_csv).
    offline_dir = tmp_path / "offline_out"
    rc_off = pg_bench.main([
        "--approval_matrix_csv",
        str(score_dir / "approval_matrix.csv"),
        "--generated_csv",
        str(gen_csv),
        "--output_dir",
        str(offline_dir),
    ])
    assert rc_off == 0
    parsed = json.loads(
        (
            offline_dir / "proposition_generation_benchmark_report.json"
        ).read_text(encoding="utf-8")
    )
    assert parsed["summary"]["jury_scored"]
    assert parsed["generation"]["within_budget_rate"] is None

    # 4. Passing --prop_count explicitly on offline/score_only checks budget.
    over_budget_df = pd.concat(
        [
            gen_df,
            pd.DataFrame([{
                "topic": groups[0]["topic"],
                "opinion": groups[0]["opinion"],
                "proposition": "Second saved statement for op_1.",
            }]),
        ],
        ignore_index=True,
    )
    over_budget_csv = tmp_path / "over_budget.csv"
    over_budget_df.to_csv(over_budget_csv, index=False)

    budget_style_dir = tmp_path / "budget_style"
    rc_budget = pg_bench.main([
        "--participants_csv",
        str(pg_bench.DEFAULT_PARTICIPANTS_CSV),
        "--generated_csv",
        str(over_budget_csv),
        "--prop_count",
        "1",
        "--output_dir",
        str(budget_style_dir),
    ])
    assert rc_budget == 0
    budget_report = json.loads(
        (
            budget_style_dir / "proposition_generation_benchmark_report.json"
        ).read_text(encoding="utf-8")
    )
    assert budget_report["generation"]["within_budget_rate"] == pytest.approx(
        5 / 6
    )
    assert budget_report["metrics"]["style_compliance_passed"] is False
    assert budget_report["run_metadata"]["prop_count"] == 1

    budget_offline_dir = tmp_path / "budget_offline"
    rc_budget_off = pg_bench.main([
        "--approval_matrix_csv",
        str(score_dir / "approval_matrix.csv"),
        "--generated_csv",
        str(gen_csv),
        "--prop_count",
        "2",
        "--output_dir",
        str(budget_offline_dir),
    ])
    assert rc_budget_off == 0
    budget_off_report = json.loads(
        (
            budget_offline_dir / "proposition_generation_benchmark_report.json"
        ).read_text(encoding="utf-8")
    )
    assert budget_off_report["generation"][
        "within_budget_rate"
    ] == pytest.approx(1.0)
    assert budget_off_report["run_metadata"]["prop_count"] == 2

    budget_score_dir = tmp_path / "budget_score"
    with (
        mock.patch.object(
            pg_bench.model_factory, "get_model", return_value=mock.MagicMock()
        ),
        mock.patch.object(
            pg_bench.sj_bench,
            "run_jury_scoring",
            new=mock.AsyncMock(side_effect=_fake_score),
        ),
    ):
      rc_budget_score = pg_bench.main([
          "--score_only",
          "--generated_csv",
          str(gen_csv),
          "--prop_count",
          "2",
          "--output_dir",
          str(budget_score_dir),
      ])
    assert rc_budget_score == 0
    budget_score_report = json.loads(
        (
            budget_score_dir / "proposition_generation_benchmark_report.json"
        ).read_text(encoding="utf-8")
    )
    assert budget_score_report["generation"][
        "within_budget_rate"
    ] == pytest.approx(1.0)
    assert budget_score_report["run_metadata"]["prop_count"] == 2

  def test_cli_missing_conflicting_or_invalid_flags_raises(self):
    """Verifies mode exclusivity, missing flags, and >=1 int validation."""
    with pytest.raises(ValueError, match="Provide one of"):
      pg_bench.main([])
    with pytest.raises(ValueError, match="--generated_csv is required"):
      pg_bench.main(["--score_only"])
    with pytest.raises(ValueError, match="--generated_csv is required"):
      pg_bench.main(["--approval_matrix_csv", "/tmp/matrix.csv"])

    with pytest.raises(SystemExit):
      pg_bench.parse_args(["--validate_only", "--run_benchmark"])
    with pytest.raises(SystemExit):
      pg_bench.parse_args(["--generate_only", "--score_only"])
    with pytest.raises(SystemExit):
      pg_bench.parse_args(["--score_only", "--approval_matrix_csv", "m.csv"])
    with pytest.raises(SystemExit):
      pg_bench.parse_args(["--run_benchmark", "--prop_count", "0"])
    with pytest.raises(SystemExit):
      pg_bench.parse_args(["--run_benchmark", "--approval_batch_size", "0"])
    with pytest.raises(SystemExit):
      pg_bench.parse_args(["--run_benchmark", "--max_concurrent_calls", "0"])
