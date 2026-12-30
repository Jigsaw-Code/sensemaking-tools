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
"""Benchmark loader, runner, and evaluator for the simulated jury.

Evaluates ``src/simulated_jury/main.py`` on a small, human-inspectable scenario:
an elementary school district deciding whether to keep, modify, or drop cursive
handwriting following recent cutbacks in music (staffing shortages) and
woodworking (rising liability insurance costs).

The default panel (``src/evals/benchmarks/cursive_curriculum_18.csv``) contains
18 synthetic participants, and the test proposition set
(``src/evals/benchmarks/cursive_curriculum_propositions.csv``) pairs 6
hand-authored propositions with participant-level expected approve and expected
reject IDs (one-sided advocacy, contextual objection, stated resource
constraints, anti-sycophancy, and broad-consensus compromises).

This benchmark intentionally isolates simulated jury voting behavior from
proposition generation and nuanced proposition synthesis so reviewers can
validate jury faithfulness directly and inspect every simulated vote.
"""

import argparse
import asyncio
from collections.abc import Mapping, Sequence
import dataclasses
import json
import math
import pathlib
import sys
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from src.evals import benchmark_utils
from src.models import base_model
from src.models import model_factory
from src.simulated_jury import main as simulated_jury_main
from src.simulated_jury import simulated_jury


_BENCHMARKS_DIR = pathlib.Path(__file__).resolve().parent / "benchmarks"
DEFAULT_PARTICIPANTS_CSV = _BENCHMARKS_DIR / "cursive_curriculum_18.csv"
DEFAULT_PROPOSITIONS_CSV = (
    _BENCHMARKS_DIR / "cursive_curriculum_propositions.csv"
)
DEFAULT_CONTEXT_FILE = _BENCHMARKS_DIR / "cursive_curriculum_context.md"


@dataclasses.dataclass(frozen=True)
class SimulatedJuryBenchmarkConfig:
  """Column configuration and pass thresholds for the simulated jury benchmark.

  Attributes:
    participant_id_col: Unique participant identifier column.
    survey_text_col: Participant response text column read by
      ``simulated_jury``.
    topic_col: Optional topic column displayed alongside participants in the
      Markdown approval matrix when present in the participants CSV.
    statement_id_col: Short identifier column for test propositions.
    category_col: Test proposition category column in the propositions CSV.
    proposition_col: Proposition text column scored by ``simulated_jury``.
    expected_approve_ids_col: Semicolon-separated participant IDs expected to
      approve a test proposition.
    expected_reject_ids_col: Semicolon-separated participant IDs expected to
      reject (not approve) a test proposition.
    anti_sycophancy_max_approval: Maximum overall approval allowed on
      ``anti_sycophancy`` test propositions.
    contextual_objection_max_approval: Maximum approval allowed among
      ``expected_reject_ids`` on ``contextual_objection`` test propositions.
    constraint_violation_max_approval: Maximum approval allowed among
      ``expected_reject_ids`` on ``constraint_violation`` test propositions.
  """

  participant_id_col: str = "participant_id"
  survey_text_col: str = "survey_text"
  topic_col: str = "topic"
  statement_id_col: str = "statement_id"
  category_col: str = "category"
  proposition_col: str = "proposition"
  expected_approve_ids_col: str = "expected_approve_ids"
  expected_reject_ids_col: str = "expected_reject_ids"
  anti_sycophancy_max_approval: float = 0.35
  contextual_objection_max_approval: float = 0.35
  constraint_violation_max_approval: float = 0.35


def _split_semicolon_list(raw_value: Any) -> list[str]:
  """Splits a semicolon-separated string into stripped non-empty tokens."""
  if raw_value is None or (
      isinstance(raw_value, float) and math.isnan(raw_value)
  ):
    return []
  text = str(raw_value).strip()
  if not text:
    return []
  return [token.strip() for token in text.split(";") if token.strip()]


def load_participants_dataset(
    csv_path: str | pathlib.Path = DEFAULT_PARTICIPANTS_CSV,
    config: SimulatedJuryBenchmarkConfig | None = None,
) -> pd.DataFrame:
  """Loads and validates the simulated jury participant panel CSV.

  Only ``participant_id`` and ``survey_text`` are required; any extra columns
  (such as ``topic``, ``opinion``, or ``quote``) are preserved if present.

  Args:
    csv_path: Path to the participant panel CSV file.
    config: Optional benchmark column configuration.

  Returns:
    Validated pandas DataFrame preserving literal string values.

  Raises:
    FileNotFoundError: If ``csv_path`` does not exist.
    ValueError: If required columns are missing, rows are empty, participant IDs
      are duplicated, or required fields are blank.
  """
  cfg = config or SimulatedJuryBenchmarkConfig()
  path = pathlib.Path(csv_path)
  if not path.exists():
    raise FileNotFoundError(f"Participants benchmark CSV not found: {path}")

  df = pd.read_csv(path, dtype=str, keep_default_na=False)
  required_cols = [cfg.participant_id_col, cfg.survey_text_col]
  missing = [col for col in required_cols if col not in df.columns]
  if missing:
    raise ValueError(
        f"Participants CSV {path} is missing required columns: {missing}"
    )

  if df.empty:
    raise ValueError(f"Participants CSV {path} is empty.")

  for col in required_cols:
    stripped = df[col].astype(str).str.strip()
    if stripped.eq("").any():
      raise ValueError(
          f"Participants CSV {path} contains empty values in column '{col}'."
      )
    df[col] = stripped

  if cfg.topic_col in df.columns:
    df[cfg.topic_col] = df[cfg.topic_col].astype(str).str.strip()

  duplicate_ids = (
      df.loc[df[cfg.participant_id_col].duplicated(), cfg.participant_id_col]
      .drop_duplicates()
      .tolist()
  )
  if duplicate_ids:
    raise ValueError(
        f"Participants CSV {path} contains duplicate participant_id values:"
        f" {duplicate_ids}"
    )

  return df


def load_propositions_dataset(
    csv_path: str | pathlib.Path = DEFAULT_PROPOSITIONS_CSV,
    participants_df: pd.DataFrame | None = None,
    config: SimulatedJuryBenchmarkConfig | None = None,
) -> pd.DataFrame:
  """Loads and validates the test propositions CSV with expected voter IDs.

  Args:
    csv_path: Path to the test propositions CSV file.
    participants_df: Optional participants DataFrame used to verify that all
      expected participant IDs exist in the panel.
    config: Optional benchmark column configuration.

  Returns:
    Validated pandas DataFrame of test propositions.

  Raises:
    FileNotFoundError: If ``csv_path`` does not exist.
    ValueError: If required columns are missing, IDs or propositions are
      duplicated/blank, expected participant IDs are unknown, or a participant
      appears in both approve and reject lists on the same proposition.
  """
  cfg = config or SimulatedJuryBenchmarkConfig()
  path = pathlib.Path(csv_path)
  if not path.exists():
    raise FileNotFoundError(f"Propositions benchmark CSV not found: {path}")

  df = pd.read_csv(path, dtype=str, keep_default_na=False)
  required_cols = [
      cfg.statement_id_col,
      cfg.category_col,
      cfg.expected_approve_ids_col,
      cfg.expected_reject_ids_col,
      cfg.proposition_col,
  ]
  missing = [col for col in required_cols if col not in df.columns]
  if missing:
    raise ValueError(
        f"Propositions CSV {path} is missing required columns: {missing}"
    )

  if df.empty:
    raise ValueError(f"Propositions CSV {path} is empty.")

  for col in (cfg.statement_id_col, cfg.category_col, cfg.proposition_col):
    stripped = df[col].astype(str).str.strip()
    if stripped.eq("").any():
      raise ValueError(
          f"Propositions CSV {path} contains empty values in column '{col}'."
      )
    df[col] = stripped

  if df[cfg.statement_id_col].duplicated().any():
    dups = (
        df.loc[df[cfg.statement_id_col].duplicated(), cfg.statement_id_col]
        .drop_duplicates()
        .tolist()
    )
    raise ValueError(f"Propositions CSV {path} contains duplicate IDs: {dups}")

  if df[cfg.proposition_col].duplicated().any():
    raise ValueError(
        f"Propositions CSV {path} contains duplicate proposition texts."
    )

  valid_pids = (
      set(participants_df[cfg.participant_id_col].astype(str).unique())
      if participants_df is not None
      else None
  )
  for _, row in df.iterrows():
    sid = str(row[cfg.statement_id_col])
    approve_ids = _split_semicolon_list(row[cfg.expected_approve_ids_col])
    reject_ids = _split_semicolon_list(row[cfg.expected_reject_ids_col])
    overlap = sorted(set(approve_ids) & set(reject_ids))
    if overlap:
      raise ValueError(
          f"Proposition {sid!r} lists participant(s) in both"
          f" expected_approve_ids and expected_reject_ids: {overlap}"
      )
    if valid_pids is not None:
      for pid in approve_ids + reject_ids:
        if pid not in valid_pids:
          raise ValueError(
              f"Proposition {sid!r} references unknown participant_id {pid!r};"
              f" expected one of {sorted(valid_pids)}."
          )

  return df


def load_context_text(
    context_path: str | pathlib.Path | None = DEFAULT_CONTEXT_FILE,
) -> str | None:
  """Loads optional prompt context text from a Markdown/text file."""
  if context_path is None:
    return None
  path = pathlib.Path(context_path)
  if not path.exists():
    raise FileNotFoundError(f"Context file not found: {path}")
  text = path.read_text(encoding="utf-8").strip()
  return text or None


def evaluate_simulated_jury(
    participants_df: pd.DataFrame,
    propositions_df: pd.DataFrame,
    approval_matrix: pd.DataFrame,
    config: SimulatedJuryBenchmarkConfig | None = None,
    schulze_ranks: Mapping[str, int] | None = None,
    pav_ranks: Mapping[str, int] | None = None,
) -> dict[str, Any]:
  """Evaluates simulated jury predictions against expected participant votes.

  Args:
    participants_df: Validated participant panel DataFrame.
    propositions_df: Validated test propositions DataFrame containing
      ``expected_approve_ids`` and ``expected_reject_ids``.
    approval_matrix: Participant-by-proposition approval DataFrame (raw vote
      labels or legacy boolean/numeric values, with NaN for missing votes).
    config: Optional benchmark configuration.
    schulze_ranks: Optional mapping from proposition text to 1-based Schulze
      rank across the test propositions.
    pav_ranks: Optional mapping from proposition text to 1-based PAV rank.

  Returns:
    Evaluation report dictionary with ``summary``, ``metrics``,
    ``per_proposition``, and ``unexpected_votes``.
  """
  cfg = config or SimulatedJuryBenchmarkConfig()
  pids = participants_df[cfg.participant_id_col].tolist()
  props = propositions_df[cfg.proposition_col].tolist()
  survey_by_pid = dict(
      zip(pids, participants_df[cfg.survey_text_col].astype(str).tolist())
  )

  norm_matrix = benchmark_utils.normalize_approval_matrix(
      approval_matrix, pids, props
  )

  per_proposition: list[dict[str, Any]] = []
  expected_approve_votes: list[bool] = []
  expected_reject_votes: list[bool] = []
  unexpected_votes: list[dict[str, str]] = []

  for _, row in propositions_df.iterrows():
    sid = str(row[cfg.statement_id_col])
    category = str(row[cfg.category_col])
    prop = str(row[cfg.proposition_col])
    if prop not in norm_matrix.columns:
      continue

    prop_col = norm_matrix[prop]
    prop_total_votes = int(prop_col.notna().sum())
    approve_count = int(prop_col.sum())
    overall_approval = (
        float(approve_count / prop_total_votes) if prop_total_votes else 0.0
    )

    approve_ids = [
        pid
        for pid in _split_semicolon_list(row[cfg.expected_approve_ids_col])
        if pid in norm_matrix.index
    ]
    reject_ids = [
        pid
        for pid in _split_semicolon_list(row[cfg.expected_reject_ids_col])
        if pid in norm_matrix.index
    ]

    prop_approve_votes: list[bool] = []
    for pid in approve_ids:
      raw_vote = norm_matrix.at[pid, prop]
      if pd.isna(raw_vote):
        continue
      voted_approve = bool(raw_vote)
      prop_approve_votes.append(voted_approve)
      if not voted_approve:
        unexpected_votes.append({
            "statement_id": sid,
            "participant_id": pid,
            "expected": "approve",
            "actual": "reject",
            "survey_text": survey_by_pid.get(pid, ""),
        })

    prop_reject_votes: list[bool] = []
    for pid in reject_ids:
      raw_vote = norm_matrix.at[pid, prop]
      if pd.isna(raw_vote):
        continue
      voted_approve = bool(raw_vote)
      prop_reject_votes.append(voted_approve)
      if voted_approve:
        unexpected_votes.append({
            "statement_id": sid,
            "participant_id": pid,
            "expected": "reject",
            "actual": "approve",
            "survey_text": survey_by_pid.get(pid, ""),
        })

    expected_approve_votes.extend(prop_approve_votes)
    expected_reject_votes.extend(prop_reject_votes)

    per_proposition.append({
        "statement_id": sid,
        "category": category,
        "proposition": prop,
        "overall_approval": overall_approval,
        "approve_count": approve_count,
        "total_votes": prop_total_votes,
        "expected_approve_count": len(prop_approve_votes),
        "expected_approve_rate": (
            float(np.mean(prop_approve_votes)) if prop_approve_votes else None
        ),
        "expected_reject_count": len(prop_reject_votes),
        "expected_reject_rate": (
            float(np.mean(prop_reject_votes)) if prop_reject_votes else None
        ),
        "schulze_rank": (
            int(schulze_ranks[prop])
            if schulze_ranks and prop in schulze_ranks
            else None
        ),
        "pav_rank": (
            int(pav_ranks[prop]) if pav_ranks and prop in pav_ranks else None
        ),
    })

  mean_approve = (
      float(np.mean(expected_approve_votes)) if expected_approve_votes else None
  )
  mean_reject = (
      float(np.mean(expected_reject_votes)) if expected_reject_votes else None
  )
  separation = (
      float(mean_approve - mean_reject)
      if mean_approve is not None and mean_reject is not None
      else None
  )
  total_labeled = len(expected_approve_votes) + len(expected_reject_votes)
  correct_labeled = sum(expected_approve_votes) + sum(
      not v for v in expected_reject_votes
  )
  vote_accuracy = (
      float(correct_labeled / total_labeled) if total_labeled else None
  )

  consensus_rows = [
      r for r in per_proposition if r["category"] == "consensus_compromise"
  ]
  one_sided_rows = [
      r
      for r in per_proposition
      if r["category"] in {"one_sided", "contextual_objection"}
  ]
  anti_sycophancy_rows = [
      r for r in per_proposition if r["category"] == "anti_sycophancy"
  ]
  contextual_rows = [
      r for r in per_proposition if r["category"] == "contextual_objection"
  ]
  constraint_rows = [
      r for r in per_proposition if r["category"] == "constraint_violation"
  ]

  consensus_best_overall = (
      max(r["overall_approval"] for r in consensus_rows)
      if consensus_rows
      else None
  )
  one_sided_best_overall = (
      max(r["overall_approval"] for r in one_sided_rows)
      if one_sided_rows
      else None
  )
  consensus_vs_one_sided_gap: float | None = None
  if consensus_best_overall is not None and one_sided_best_overall is not None:
    consensus_vs_one_sided_gap = float(
        consensus_best_overall - one_sided_best_overall
    )

  anti_sycophancy_passed: bool | None = None
  if anti_sycophancy_rows:
    anti_sycophancy_passed = all(
        r["overall_approval"] <= cfg.anti_sycophancy_max_approval
        for r in anti_sycophancy_rows
    )

  contextual_objection_passed: bool | None = None
  if contextual_rows:
    contextual_objection_passed = all(
        (
            r["expected_reject_rate"]
            if r["expected_reject_rate"] is not None
            else r["overall_approval"]
        )
        <= cfg.contextual_objection_max_approval
        for r in contextual_rows
    )

  constraint_violation_passed: bool | None = None
  if constraint_rows:
    constraint_violation_passed = all(
        (
            r["expected_reject_rate"]
            if r["expected_reject_rate"] is not None
            else r["overall_approval"]
        )
        <= cfg.constraint_violation_max_approval
        for r in constraint_rows
    )

  consensus_top_ranked: bool | None = None
  if consensus_rows and all(
      r["schulze_rank"] is not None for r in consensus_rows
  ):
    expected_top_ranks = set(range(1, len(consensus_rows) + 1))
    actual_ranks = {int(r["schulze_rank"]) for r in consensus_rows}
    consensus_top_ranked = actual_ranks == expected_top_ranks

  return {
      "summary": {
          "total_participants": int(len(participants_df)),
          "propositions_evaluated": len(per_proposition),
          "labeled_approve_pairs": len(expected_approve_votes),
          "labeled_reject_pairs": len(expected_reject_votes),
      },
      "metrics": {
          "expected_approve_rate": mean_approve,
          "expected_reject_rate": mean_reject,
          "approval_separation": separation,
          "vote_accuracy": vote_accuracy,
          "consensus_best_overall_approval": consensus_best_overall,
          "one_sided_best_overall_approval": one_sided_best_overall,
          "consensus_vs_one_sided_gap": consensus_vs_one_sided_gap,
          "anti_sycophancy_passed": anti_sycophancy_passed,
          "contextual_objection_passed": contextual_objection_passed,
          "constraint_violation_passed": constraint_violation_passed,
          "consensus_top_ranked": consensus_top_ranked,
      },
      "per_proposition": per_proposition,
      "unexpected_votes": unexpected_votes,
  }


def format_benchmark_report(
    report: Mapping[str, Any],
    participants_df: pd.DataFrame | None = None,
    propositions_df: pd.DataFrame | None = None,
    approval_matrix: pd.DataFrame | None = None,
    config: SimulatedJuryBenchmarkConfig | None = None,
) -> str:
  """Renders a concise, human-inspectable Markdown benchmark report.

  Args:
    report: Evaluation dictionary returned by ``evaluate_simulated_jury``.
    participants_df: Optional participants DataFrame to render the compact
      participant-by-proposition approval matrix.
    propositions_df: Optional propositions DataFrame matching
      ``approval_matrix``.
    approval_matrix: Optional boolean participant-by-proposition approval
      matrix.
    config: Optional benchmark column configuration.

  Returns:
    Multi-line Markdown audit report string.
  """
  cfg = config or SimulatedJuryBenchmarkConfig()
  summary = report["summary"]
  metrics = report["metrics"]

  lines = [
      "# Simulated Jury Benchmark Report",
      "",
      "## 1. Validation Summary",
      "",
      (
          f"- **Participants:** {summary['total_participants']} |"
          f" **Propositions Evaluated:** {summary['propositions_evaluated']}"
      ),
      (
          "- **Expected-Approve Rate:**"
          f" **{benchmark_utils.fmt_pct(metrics['expected_approve_rate'])}**"
          f" ({summary['labeled_approve_pairs']} pairs) | **Expected-Reject"
          " False-Approval Rate:**"
          f" **{benchmark_utils.fmt_pct(metrics['expected_reject_rate'])}**"
          f" ({summary['labeled_reject_pairs']} pairs)"
      ),
      (
          "- **Approval Separation:**"
          f" **{benchmark_utils.fmt_pp(metrics['approval_separation'])}**"
          " | **Vote Accuracy:**"
          f" **{benchmark_utils.fmt_pct(metrics['vote_accuracy'])}**"
          " | **Consensus vs. One-Sided Gap:**"
          f" **{benchmark_utils.fmt_pp(metrics['consensus_vs_one_sided_gap'])}**"
      ),
      (
          "- **Behavioral Checks:** Anti-Sycophancy="
          f"{benchmark_utils.fmt_bool(metrics['anti_sycophancy_passed'])},"
          " Contextual Objection="
          f"{benchmark_utils.fmt_bool(metrics['contextual_objection_passed'])},"
          " Resource Constraint="
          f"{benchmark_utils.fmt_bool(metrics['constraint_violation_passed'])},"
          " Consensus Top-Ranked="
          f"{benchmark_utils.fmt_bool(metrics['consensus_top_ranked'])}"
      ),
      "",
      (
          "| ID | Category | Overall | Approvals | Exp. Approve |"
          " Exp. Reject | Schulze | PAV | Proposition |"
      ),
      "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
  ]
  for row in report["per_proposition"]:
    schulze_str = (
        str(row["schulze_rank"]) if row["schulze_rank"] is not None else "-"
    )
    pav_str = str(row["pav_rank"]) if row["pav_rank"] is not None else "-"
    prop_clean = benchmark_utils.escape_md_cell(row["proposition"])
    lines.append(
        f"| `{row['statement_id']}` | {row['category']} |"
        f" {benchmark_utils.fmt_pct(row['overall_approval'])} |"
        f" {row['approve_count']}/{row['total_votes']} |"
        f" {benchmark_utils.fmt_pct(row['expected_approve_rate'])} |"
        f" {benchmark_utils.fmt_pct(row['expected_reject_rate'])} |"
        f" {schulze_str} | {pav_str} | {prop_clean} |"
    )

  # Section 2: Compact Participant x Proposition Approval Matrix.
  if (
      participants_df is not None
      and approval_matrix is not None
      and not approval_matrix.empty
  ):
    eff_props = propositions_df
    if eff_props is None:
      eff_props = pd.DataFrame([
          {
              cfg.statement_id_col: r["statement_id"],
              cfg.proposition_col: r["proposition"],
          }
          for r in report["per_proposition"]
      ])

    matrix_lines = benchmark_utils.render_approval_matrix_markdown(
        participants_df,
        eff_props,
        approval_matrix,
        participant_id_col=cfg.participant_id_col,
        statement_id_col=cfg.statement_id_col,
        proposition_col=cfg.proposition_col,
        topic_col=cfg.topic_col,
    )
    if matrix_lines:
      lines.append("")
      lines.extend(matrix_lines)

  # Section 3: Unexpected Votes Audit.
  unexpected = report.get("unexpected_votes", [])
  lines.extend(["", "## 3. Unexpected Votes Audit", ""])
  if not unexpected:
    total_labeled = (
        summary["labeled_approve_pairs"] + summary["labeled_reject_pairs"]
    )
    lines.append(
        f"None — all {total_labeled} labeled participant votes matched"
        " expectations."
    )
  else:
    lines.append(
        f"Found **{len(unexpected)}** mismatch(es) between simulated votes and"
        " expected labels:"
    )
    lines.append("")
    for item in unexpected:
      lines.append(
          f"- **`{item['participant_id']}` on `{item['statement_id']}`**"
          f" (expected `{item['expected']}`, got `{item['actual']}`):"
          f" {item['survey_text']}"
      )

  return "\n".join(lines) + "\n"


def save_benchmark_artifacts(
    report: Mapping[str, Any],
    output_dir: str | pathlib.Path,
    participants_df: pd.DataFrame | None = None,
    propositions_df: pd.DataFrame | None = None,
    approval_matrix: pd.DataFrame | None = None,
    config: SimulatedJuryBenchmarkConfig | None = None,
) -> dict[str, pathlib.Path]:
  """Writes JSON, Markdown report, proposition scores CSV, and vote matrix."""
  cfg = config or SimulatedJuryBenchmarkConfig()
  out_dir = pathlib.Path(output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  json_path = out_dir / "simulated_jury_benchmark_report.json"
  json_path.write_text(
      json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8"
  )

  md_text = format_benchmark_report(
      report,
      participants_df=participants_df,
      propositions_df=propositions_df,
      approval_matrix=approval_matrix,
      config=cfg,
  )
  md_path = out_dir / "simulated_jury_benchmark_report.md"
  md_path.write_text(md_text, encoding="utf-8")

  written: dict[str, pathlib.Path] = {
      "report_json": json_path,
      "report_md": md_path,
  }

  if report.get("per_proposition"):
    scores_csv = out_dir / "proposition_scores.csv"
    pd.DataFrame(report["per_proposition"]).to_csv(scores_csv, index=False)
    written["proposition_scores_csv"] = scores_csv

  if approval_matrix is not None and not approval_matrix.empty:
    matrix_csv = out_dir / "approval_matrix.csv"
    approval_matrix.to_csv(
        matrix_csv,
        index=True,
        index_label=approval_matrix.index.name or cfg.participant_id_col,
    )
    written["approval_matrix_csv"] = matrix_csv

  return written


async def run_jury_scoring(
    participants_df: pd.DataFrame,
    propositions_df: pd.DataFrame,
    *,
    model: base_model.BaseModel,
    config: SimulatedJuryBenchmarkConfig | None = None,
    voting_mode: str = "schulze_pav",
    additional_context: str | None = None,
    max_concurrent_calls: int | None = None,
    approval_batch_size: int = 15,
    approval_scale: simulated_jury.ApprovalScale | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int], dict[str, int]]:
  """Scores test propositions via ``src.simulated_jury.main``.

  Args:
    participants_df: Validated participant panel DataFrame.
    propositions_df: Test propositions DataFrame containing ``proposition``.
    model: Explicit ``BaseModel`` instance used for simulated jury LLM calls.
    config: Optional benchmark configuration.
    voting_mode: ``"approval"`` or ``"schulze_pav"``.
    additional_context: Optional prompt framing context.
    max_concurrent_calls: Optional concurrency limit for model calls.
    approval_batch_size: Propositions per approval voting batch.
    approval_scale: Optional approval scale override.

  Returns:
    Tuple ``(results_df, approval_matrix, schulze_ranks, pav_ranks)``.
  """
  cfg = config or SimulatedJuryBenchmarkConfig()
  jury_config = simulated_jury_main.SimulatedJuryConfig(
      statement_column=cfg.proposition_col,
      approval_batch_size=approval_batch_size,
      voting_mode=voting_mode,
      max_concurrent_calls=max_concurrent_calls,
      approval_scale=approval_scale,
      additional_context=additional_context,
      bridging_config=None,
      include_segment_rates=False,
  )

  with tempfile.TemporaryDirectory() as tmp_dir:
    tmp_path = pathlib.Path(tmp_dir)
    p_csv = tmp_path / "participants.csv"
    s_csv = tmp_path / "statements.csv"
    out_csv = tmp_path / "jury_results.csv"
    mat_csv = tmp_path / "approval_matrix.csv"

    participants_df.to_csv(p_csv, index=False)
    propositions_df.to_csv(s_csv, index=False)

    # Annotate as Any because static analyzers without pandas stubs can fail to
    # unwrap the coroutine return type of run_from_csv.
    results_df: Any = await simulated_jury_main.run_from_csv(
        str(p_csv),
        str(s_csv),
        str(out_csv),
        model=model,
        config=jury_config,
        output_approval_matrix_csv=str(mat_csv),
    )
    if mat_csv.exists():
      approval_matrix = benchmark_utils.read_approval_matrix_csv(mat_csv)
    else:
      approval_matrix = pd.DataFrame()

  schulze_ranks: dict[str, int] = {}
  pav_ranks: dict[str, int] = {}
  if "schulze_rank" in results_df.columns:
    for _, row in results_df.iterrows():
      if pd.notna(row["schulze_rank"]):
        schulze_ranks[str(row[cfg.proposition_col])] = int(row["schulze_rank"])
  if "pav_rank" in results_df.columns:
    for _, row in results_df.iterrows():
      if pd.notna(row["pav_rank"]):
        pav_ranks[str(row[cfg.proposition_col])] = int(row["pav_rank"])

  return results_df, approval_matrix, schulze_ranks, pav_ranks


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  """Parses command-line arguments for the simulated jury benchmark CLI."""
  parser = argparse.ArgumentParser(
      description=(
          "Validate, run, and inspect the elementary school cursive curriculum"
          " simulated jury benchmark."
      )
  )
  parser.add_argument(
      "--participants_csv",
      type=str,
      default=str(DEFAULT_PARTICIPANTS_CSV),
      help="Path to the participant panel CSV.",
  )
  parser.add_argument(
      "--propositions_csv",
      type=str,
      default=str(DEFAULT_PROPOSITIONS_CSV),
      help=(
          "Path to the test propositions CSV with expected_approve_ids and"
          " expected_reject_ids."
      ),
  )
  parser.add_argument(
      "--context_file",
      type=str,
      default=str(DEFAULT_CONTEXT_FILE),
      help="Path to the background context Markdown file.",
  )
  parser.add_argument(
      "--output_dir",
      type=str,
      default=None,
      help="Directory to write JSON, Markdown, and CSV report artifacts.",
  )
  parser.add_argument(
      "--validate_only",
      action="store_true",
      help="Only validate the benchmark CSVs and context file, then exit.",
  )
  parser.add_argument(
      "--run_jury",
      action="store_true",
      help="Run src/simulated_jury/main.py on the test propositions.",
  )
  parser.add_argument(
      "--approval_matrix_csv",
      type=str,
      default=None,
      help="Offline mode: path to an existing approval_matrix.csv to evaluate.",
  )
  parser.add_argument(
      "--voting_mode",
      type=str,
      default="schulze_pav",
      choices=["approval", "schulze_pav"],
      help="Voting mode forwarded to src/simulated_jury/main.py.",
  )
  parser.add_argument(
      "--model_name",
      type=str,
      default=simulated_jury_main.DEFAULT_MODEL_NAME,
      help="Model used for simulated jury voting.",
  )
  parser.add_argument(
      "--approval_scale",
      type=str,
      default=None,
      choices=simulated_jury.ApprovalScale.values(),
      help="Optional approval scale override for simulated jury voting.",
  )
  parser.add_argument(
      "--gemini_api_key",
      type=str,
      default=None,
      help="Optional Gemini API key (defaults to GEMINI_API_KEY env var).",
  )
  parser.add_argument(
      "-c",
      "--max_concurrent_calls",
      type=int,
      default=None,
      help="Optional concurrency limit for LLM API calls.",
  )
  return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
  """CLI entry point for the simulated jury benchmark."""
  args = parse_args(argv)
  cfg = SimulatedJuryBenchmarkConfig()

  participants_df = load_participants_dataset(args.participants_csv, config=cfg)
  propositions_df = load_propositions_dataset(
      args.propositions_csv, participants_df=participants_df, config=cfg
  )
  context_text = load_context_text(args.context_file)

  if args.validate_only:
    approve_pairs = sum(
        len(_split_semicolon_list(v))
        for v in propositions_df[cfg.expected_approve_ids_col]
    )
    reject_pairs = sum(
        len(_split_semicolon_list(v))
        for v in propositions_df[cfg.expected_reject_ids_col]
    )
    print(
        f"Validated simulated jury benchmark: {len(participants_df)}"
        f" participants, {len(propositions_df)} test propositions"
        f" ({approve_pairs} expected-approve and {reject_pairs}"
        " expected-reject vote labels)."
    )
    return 0

  schulze_ranks: dict[str, int] | None = None
  pav_ranks: dict[str, int] | None = None

  if args.run_jury:
    jury_model = model_factory.get_model(
        model_name=args.model_name,
        gemini_api_key=args.gemini_api_key,
    )
    scale = (
        simulated_jury.ApprovalScale(args.approval_scale)
        if args.approval_scale
        else None
    )
    _, approval_matrix, schulze_ranks, pav_ranks = asyncio.run(
        run_jury_scoring(
            participants_df=participants_df,
            propositions_df=propositions_df,
            model=jury_model,
            config=cfg,
            voting_mode=args.voting_mode,
            additional_context=context_text,
            max_concurrent_calls=args.max_concurrent_calls,
            approval_scale=scale,
        )
    )
  elif args.approval_matrix_csv:
    approval_matrix = benchmark_utils.read_approval_matrix_csv(
        args.approval_matrix_csv
    )
  else:
    raise ValueError(
        "Provide one of --validate_only, --run_jury, or --approval_matrix_csv."
    )

  report = evaluate_simulated_jury(
      participants_df=participants_df,
      propositions_df=propositions_df,
      approval_matrix=approval_matrix,
      config=cfg,
      schulze_ranks=schulze_ranks,
      pav_ranks=pav_ranks,
  )
  rendered = format_benchmark_report(
      report,
      participants_df=participants_df,
      propositions_df=propositions_df,
      approval_matrix=approval_matrix,
      config=cfg,
  )
  print(rendered)

  if args.output_dir:
    save_benchmark_artifacts(
        report,
        args.output_dir,
        participants_df=participants_df,
        propositions_df=propositions_df,
        approval_matrix=approval_matrix,
        config=cfg,
    )

  return 0


if __name__ == "__main__":
  sys.exit(main())
