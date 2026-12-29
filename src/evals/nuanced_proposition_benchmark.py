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
"""Benchmark loader, runner, and evaluator for nuanced proposition synthesis.

Evaluates ``nuanced_propositions.combine_propositions`` directly in isolation
from initial proposition generation and multi-stage pipeline orchestration.

Given a fixed set of single-topic initial propositions grouped by topic
(``src/evals/benchmarks/cursive_curriculum_initial_propositions.csv``), the
benchmark:

1. Synthesizes candidate nuanced propositions via ``combine_propositions``.
2. Checks generation count and novelty against the input initial propositions.
3. Scores the input initial propositions and synthesized nuanced propositions
   together in one unified shuffled ``simulated_jury`` pass (using a
   configurable reference jury model) to measure overall approval lift,
   head-to-head Schulze and PAV winners, and participant-level vote flips.
"""

import argparse
import asyncio
from collections.abc import Mapping, Sequence
import dataclasses
import json
import math
import pathlib
import sys
from typing import Any

import pandas as pd

from src import runner_utils
from src.evals import benchmark_utils
from src.evals import simulated_jury_benchmark as sj_bench
from src.models import base_model
from src.models import model_factory
from src.proposition_refinement import nuanced_propositions
from src.simulated_jury import main as simulated_jury_main
from src.simulated_jury import simulated_jury


_BENCHMARKS_DIR = pathlib.Path(__file__).resolve().parent / "benchmarks"
DEFAULT_INITIAL_PROPOSITIONS_CSV = (
    _BENCHMARKS_DIR / "cursive_curriculum_initial_propositions.csv"
)
DEFAULT_GENERATION_MODEL_NAME = "gemini-3.5-flash"
DEFAULT_NUM_COMBINATIONS = 8
DEFAULT_APPROVAL_BATCH_SIZE = 1
PAV_SLATE_SIZE = 3


@dataclasses.dataclass(frozen=True)
class NuancedPropositionBenchmarkConfig:
  """Column configuration for the nuanced proposition synthesis benchmark.

  Attributes:
    participant_id_col: Unique participant identifier column.
    survey_text_col: Participant response text column read by
      ``simulated_jury``.
    topic_col: Topic grouping column in the initial propositions CSV (and
      optional display column in the participants CSV).
    statement_id_col: Short identifier column for initial/nuanced propositions.
    source_col: Candidate origin column (``initial`` or ``nuanced``).
    proposition_col: Proposition text column scored by ``simulated_jury``.
  """

  participant_id_col: str = "participant_id"
  survey_text_col: str = "survey_text"
  topic_col: str = "topic"
  statement_id_col: str = "statement_id"
  source_col: str = "source"
  proposition_col: str = "proposition"


def _positive_int_arg(value: str) -> int:
  """Argparse ``type=`` validator requiring an integer >= 1.

  Args:
    value: Raw command-line string.

  Returns:
    Parsed integer >= 1.

  Raises:
    argparse.ArgumentTypeError: If ``value`` is not an integer >= 1.
  """
  try:
    parsed = int(value)
  except ValueError as exc:
    raise argparse.ArgumentTypeError(
        f"invalid value {value!r}: must be an integer >= 1."
    ) from exc
  if parsed < 1:
    raise argparse.ArgumentTypeError(
        f"invalid value {value!r}: must be an integer >= 1."
    )
  return parsed


def load_initial_propositions_dataset(
    csv_path: str | pathlib.Path = DEFAULT_INITIAL_PROPOSITIONS_CSV,
    config: NuancedPropositionBenchmarkConfig | None = None,
) -> pd.DataFrame:
  """Loads and validates the fixed per-topic initial propositions CSV.

  Args:
    csv_path: Path to the initial propositions CSV file.
    config: Optional benchmark column configuration.

  Returns:
    Validated pandas DataFrame of initial propositions.

  Raises:
    FileNotFoundError: If ``csv_path`` does not exist.
    ValueError: If required columns are missing, rows are empty, IDs or
      propositions are duplicated/blank, or fewer than 2 topics are present.
  """
  cfg = config or NuancedPropositionBenchmarkConfig()
  path = pathlib.Path(csv_path)
  if not path.exists():
    raise FileNotFoundError(
        f"Initial propositions benchmark CSV not found: {path}"
    )

  df = pd.read_csv(path, dtype=str, keep_default_na=False)
  required_cols = [cfg.statement_id_col, cfg.topic_col, cfg.proposition_col]
  missing = [col for col in required_cols if col not in df.columns]
  if missing:
    raise ValueError(
        f"Initial propositions CSV {path} is missing required columns:"
        f" {missing}"
    )

  if df.empty:
    raise ValueError(f"Initial propositions CSV {path} is empty.")

  for col in required_cols:
    stripped = df[col].astype(str).str.strip()
    if stripped.eq("").any():
      raise ValueError(
          f"Initial propositions CSV {path} contains empty values in column"
          f" '{col}'."
      )
    df[col] = stripped

  if df[cfg.statement_id_col].duplicated().any():
    dups = (
        df.loc[df[cfg.statement_id_col].duplicated(), cfg.statement_id_col]
        .drop_duplicates()
        .tolist()
    )
    raise ValueError(
        f"Initial propositions CSV {path} contains duplicate IDs: {dups}"
    )

  if (
      df[cfg.proposition_col]
      .map(benchmark_utils.normalize_text)
      .duplicated()
      .any()
  ):
    raise ValueError(
        f"Initial propositions CSV {path} contains duplicate proposition texts."
    )

  if df[cfg.topic_col].nunique() < 2:
    raise ValueError(
        f"Initial propositions CSV {path} must span at least 2 topics for"
        " cross-topic nuanced synthesis."
    )

  return df


def group_propositions_by_topic(
    initial_df: pd.DataFrame,
    config: NuancedPropositionBenchmarkConfig | None = None,
) -> dict[str, list[str]]:
  """Groups initial propositions into the ``{topic: [propositions]}`` mapping."""
  cfg = config or NuancedPropositionBenchmarkConfig()
  grouped: dict[str, list[str]] = {}
  for _, row in initial_df.iterrows():
    topic = str(row[cfg.topic_col])
    prop = str(row[cfg.proposition_col])
    grouped.setdefault(topic, []).append(prop)
  return grouped


def load_nuanced_propositions_csv(
    csv_path: str | pathlib.Path,
    config: NuancedPropositionBenchmarkConfig | None = None,
) -> list[str]:
  """Loads previously generated nuanced propositions from a CSV file."""
  cfg = config or NuancedPropositionBenchmarkConfig()
  path = pathlib.Path(csv_path)
  if not path.exists():
    raise FileNotFoundError(f"Nuanced propositions CSV not found: {path}")

  df = pd.read_csv(path, dtype=str, keep_default_na=False)
  if cfg.proposition_col not in df.columns:
    raise ValueError(
        f"Nuanced propositions CSV {path} is missing required column"
        f" '{cfg.proposition_col}'."
    )
  return [
      text
      for text in df[cfg.proposition_col].astype(str).str.strip().tolist()
      if text
  ]


async def generate_nuanced_candidates(
    initial_df: pd.DataFrame,
    *,
    model: base_model.BaseModel,
    num_combinations: int = DEFAULT_NUM_COMBINATIONS,
    additional_context: str | None = None,
    config: NuancedPropositionBenchmarkConfig | None = None,
) -> list[str]:
  """Calls ``nuanced_propositions.combine_propositions`` directly on inputs.

  Args:
    initial_df: Validated initial propositions DataFrame.
    model: Generative ``BaseModel`` instance.
    num_combinations: Number of nuanced propositions to request.
    additional_context: Optional background framing context.
    config: Optional benchmark configuration.

  Returns:
    Ordered list of non-empty synthesized nuanced proposition strings.

  Raises:
    RuntimeError: If ``combine_propositions`` returns an error payload or
      records ``is_complete_failure``.
  """
  cfg = config or NuancedPropositionBenchmarkConfig()
  by_topic = group_propositions_by_topic(initial_df, config=cfg)
  results_df, stats_df, _, _ = await nuanced_propositions.combine_propositions(
      by_topic,
      model=model,
      additional_context=additional_context,
      num_combinations=num_combinations,
  )
  return nuanced_propositions.extract_nuanced_propositions(
      results_df, stats_df=stats_df
  )


def build_unified_candidates_dataframe(
    initial_df: pd.DataFrame,
    nuanced_list: Sequence[str],
    config: NuancedPropositionBenchmarkConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, int | float | None]]:
  """Builds the combined initial + nuanced slate and computes novelty stats.

  Deduplicates exact (case/whitespace-normalized) repeats within
  ``nuanced_list`` and skips any nuanced string that exactly duplicates an
  input initial proposition so every candidate in the unified jury slate is
  unique.

  Args:
    initial_df: Validated initial propositions DataFrame.
    nuanced_list: Raw synthesized nuanced propositions.
    config: Optional benchmark configuration.

  Returns:
    Tuple ``(candidates_df, generation_stats)``.
  """
  cfg = config or NuancedPropositionBenchmarkConfig()
  rows: list[dict[str, str]] = []
  initial_norm: set[str] = set()

  for _, row in initial_df.iterrows():
    prop = str(row[cfg.proposition_col]).strip()
    initial_norm.add(benchmark_utils.normalize_text(prop))
    rows.append({
        cfg.statement_id_col: str(row[cfg.statement_id_col]),
        cfg.source_col: "initial",
        cfg.topic_col: str(row[cfg.topic_col]),
        cfg.proposition_col: prop,
    })

  seen_nuanced: set[str] = set()
  generated_count = 0
  exact_input_copies = 0
  duplicate_nuanced = 0
  novel_count = 0

  for raw_prop in nuanced_list:
    prop = str(raw_prop).strip()
    if not prop:
      continue
    generated_count += 1
    norm = benchmark_utils.normalize_text(prop)
    if norm in initial_norm:
      exact_input_copies += 1
      continue
    if norm in seen_nuanced:
      duplicate_nuanced += 1
      continue
    seen_nuanced.add(norm)
    novel_count += 1
    rows.append({
        cfg.statement_id_col: f"nuanced_{novel_count}",
        cfg.source_col: "nuanced",
        cfg.topic_col: "Nuanced",
        cfg.proposition_col: prop,
    })

  novelty_rate = (
      float(novel_count / generated_count) if generated_count else None
  )
  stats: dict[str, int | float | None] = {
      "generated_count": generated_count,
      "novel_count": novel_count,
      "exact_input_copies": exact_input_copies,
      "duplicate_nuanced": duplicate_nuanced,
      "novelty_rate": novelty_rate,
  }
  return pd.DataFrame(rows), stats


def _select_best_candidate(
    rows: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
  """Selects the top proposition by approval rate, then Schulze and PAV rank."""
  if not rows:
    return None
  return max(
      rows,
      key=lambda r: (
          float(r["overall_approval"]),
          (
              -int(r["schulze_rank"])
              if r["schulze_rank"] is not None
              else -math.inf
          ),
          -int(r["pav_rank"]) if r["pav_rank"] is not None else -math.inf,
      ),
  )


def _compute_vote_flips(
    participants_df: pd.DataFrame,
    norm_matrix: pd.DataFrame,
    baseline_row: dict[str, Any] | None,
    refined_row: dict[str, Any] | None,
    config: NuancedPropositionBenchmarkConfig,
) -> dict[str, Any] | None:
  """Identifies exact participants whose votes flipped between propositions."""
  if baseline_row is None or refined_row is None:
    return None

  base_prop = baseline_row["proposition"]
  ref_prop = refined_row["proposition"]
  if (
      base_prop not in norm_matrix.columns
      or ref_prop not in norm_matrix.columns
  ):
    return None

  has_topic = config.topic_col in participants_df.columns
  gained: list[dict[str, str]] = []
  lost: list[dict[str, str]] = []
  kept_approve = 0
  kept_reject = 0

  for _, p_row in participants_df.iterrows():
    pid = str(p_row[config.participant_id_col]).strip()
    if pid not in norm_matrix.index:
      continue
    v_base = bool(norm_matrix.at[pid, base_prop])
    v_ref = bool(norm_matrix.at[pid, ref_prop])
    topic_val = str(p_row[config.topic_col]) if has_topic else ""
    if not v_base and v_ref:
      gained.append({
          "participant_id": pid,
          "topic": topic_val,
          "survey_text": str(p_row[config.survey_text_col]),
      })
    elif v_base and not v_ref:
      lost.append({
          "participant_id": pid,
          "topic": topic_val,
          "survey_text": str(p_row[config.survey_text_col]),
      })
    elif v_base and v_ref:
      kept_approve += 1
    else:
      kept_reject += 1

  return {
      "baseline_statement_id": baseline_row["statement_id"],
      "baseline_proposition": base_prop,
      "baseline_overall_approval": baseline_row["overall_approval"],
      "refined_statement_id": refined_row["statement_id"],
      "refined_proposition": ref_prop,
      "refined_overall_approval": refined_row["overall_approval"],
      "gained_approvals": gained,
      "lost_approvals": lost,
      "kept_approvals_count": kept_approve,
      "kept_rejections_count": kept_reject,
      "net_vote_gain": len(gained) - len(lost),
  }


def evaluate_nuanced_propositions(
    participants_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    approval_matrix: pd.DataFrame,
    *,
    requested_combinations: int | None = None,
    generation_stats: Mapping[str, Any] | None = None,
    schulze_ranks: Mapping[str, int] | None = None,
    pav_ranks: Mapping[str, int] | None = None,
    run_metadata: Mapping[str, Any] | None = None,
    config: NuancedPropositionBenchmarkConfig | None = None,
) -> dict[str, Any]:
  """Evaluates nuanced proposition lift against single-topic input propositions.

  Args:
    participants_df: Validated participant panel DataFrame.
    candidates_df: Unified DataFrame with ``statement_id``, ``source``
      (``initial`` or ``nuanced``), ``topic``, and ``proposition`` columns.
    approval_matrix: Participant-by-proposition boolean approval DataFrame.
    requested_combinations: Optional requested nuanced count.
    generation_stats: Optional novelty/duplicate counts from
      ``build_unified_candidates_dataframe``.
    schulze_ranks: Optional mapping from proposition text to 1-based Schulze
      rank across the unified slate.
    pav_ranks: Optional mapping from proposition text to 1-based PAV rank.
    run_metadata: Optional metadata dictionary describing the run (models,
      voting mode, approval scale, batch size, and input paths).
    config: Optional benchmark configuration.

  Returns:
    Evaluation dictionary with ``summary``, ``generation``, ``metrics``,
    ``vote_flips``, ``candidates``, and optional ``run_metadata``.
  """
  cfg = config or NuancedPropositionBenchmarkConfig()
  pids = participants_df[cfg.participant_id_col].tolist()
  props = candidates_df[cfg.proposition_col].tolist()
  norm_matrix = benchmark_utils.normalize_approval_matrix(
      approval_matrix, pids, props
  )
  total_votes = int(len(norm_matrix))

  scored: list[dict[str, Any]] = []
  for _, row in candidates_df.iterrows():
    prop = str(row[cfg.proposition_col])
    if prop not in norm_matrix.columns:
      continue
    approve_count = int(norm_matrix[prop].sum())
    overall_approval = (
        float(approve_count / total_votes) if total_votes else 0.0
    )
    scored.append({
        "statement_id": str(row[cfg.statement_id_col]),
        "source": str(row[cfg.source_col]),
        "topic": str(row[cfg.topic_col]) if cfg.topic_col in row.index else "",
        "proposition": prop,
        "overall_approval": overall_approval,
        "approve_count": approve_count,
        "total_votes": total_votes,
        "schulze_rank": (
            int(schulze_ranks[prop])
            if schulze_ranks and prop in schulze_ranks
            else None
        ),
        "pav_rank": (
            int(pav_ranks[prop]) if pav_ranks and prop in pav_ranks else None
        ),
    })

  initial_rows = [r for r in scored if r["source"] == "initial"]
  nuanced_rows = [r for r in scored if r["source"] == "nuanced"]

  def _max_metric(rows: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return max(vals) if vals else None

  mean_initial = benchmark_utils.mean_metric(
      [r["overall_approval"] for r in initial_rows]
  )
  mean_nuanced = benchmark_utils.mean_metric(
      [r["overall_approval"] for r in nuanced_rows]
  )
  best_initial = _max_metric(initial_rows, "overall_approval")
  best_nuanced = _max_metric(nuanced_rows, "overall_approval")

  h2h_schulze_initial = [
      r for r in initial_rows if r["schulze_rank"] is not None
  ]
  h2h_schulze_nuanced = [
      r for r in nuanced_rows if r["schulze_rank"] is not None
  ]
  schulze_winner_is_nuanced: bool | None = None
  schulze_outcome: str | None = None
  if h2h_schulze_initial and h2h_schulze_nuanced:
    best_initial_s = min(int(r["schulze_rank"]) for r in h2h_schulze_initial)
    best_nuanced_s = min(int(r["schulze_rank"]) for r in h2h_schulze_nuanced)
    if best_nuanced_s < best_initial_s:
      schulze_winner_is_nuanced = True
      schulze_outcome = "nuanced"
    elif best_initial_s < best_nuanced_s:
      schulze_winner_is_nuanced = False
      schulze_outcome = "initial"
    else:
      schulze_winner_is_nuanced = None
      schulze_outcome = "tie"

  h2h_pav_initial = [r for r in initial_rows if r["pav_rank"] is not None]
  h2h_pav_nuanced = [r for r in nuanced_rows if r["pav_rank"] is not None]
  pav_top3_nuanced_count: int | None = None
  pav_top3_slate_size: int | None = None
  pav_top3_nuanced_share: float | None = None
  if h2h_pav_initial and h2h_pav_nuanced:
    top_pav_slate = [
        r
        for r in h2h_pav_initial + h2h_pav_nuanced
        if int(r["pav_rank"]) <= PAV_SLATE_SIZE
    ]
    if top_pav_slate:
      pav_top3_slate_size = len(top_pav_slate)
      pav_top3_nuanced_count = sum(
          1 for r in top_pav_slate if r["source"] == "nuanced"
      )
      pav_top3_nuanced_share = float(
          pav_top3_nuanced_count / pav_top3_slate_size
      )

  nuanced_outperforms_mean: bool | None = None
  if mean_nuanced is not None and mean_initial is not None:
    nuanced_outperforms_mean = bool(mean_nuanced > mean_initial)

  best_initial_row = _select_best_candidate(initial_rows)
  best_nuanced_row = _select_best_candidate(nuanced_rows)
  vote_flips = _compute_vote_flips(
      participants_df,
      norm_matrix,
      best_initial_row,
      best_nuanced_row,
      cfg,
  )

  gen_info: dict[str, Any] = {
      "requested_combinations": requested_combinations,
      "generated_count": (
          generation_stats.get("generated_count")
          if generation_stats
          else len(nuanced_rows)
      ),
      "novel_count": (
          generation_stats.get("novel_count")
          if generation_stats
          else len(nuanced_rows)
      ),
      "exact_input_copies": (
          generation_stats.get("exact_input_copies") if generation_stats else 0
      ),
      "duplicate_nuanced": (
          generation_stats.get("duplicate_nuanced") if generation_stats else 0
      ),
      "novelty_rate": (
          generation_stats.get("novelty_rate")
          if generation_stats
          else (1.0 if nuanced_rows else None)
      ),
  }

  report: dict[str, Any] = {
      "summary": {
          "total_participants": int(len(participants_df)),
          "scored_participants": total_votes,
          "initial_count": len(initial_rows),
          "nuanced_count": len(nuanced_rows),
      },
      "generation": gen_info,
      "metrics": {
          "mean_initial_overall_approval": mean_initial,
          "mean_nuanced_overall_approval": mean_nuanced,
          "mean_overall_approval_lift": benchmark_utils.diff(
              mean_nuanced, mean_initial
          ),
          "best_initial_overall_approval": best_initial,
          "best_nuanced_overall_approval": best_nuanced,
          "top1_overall_approval_lift": benchmark_utils.diff(
              best_nuanced, best_initial
          ),
          "nuanced_outperforms_mean_initial": nuanced_outperforms_mean,
          "head_to_head_schulze_winner_is_nuanced": schulze_winner_is_nuanced,
          "head_to_head_schulze_outcome": schulze_outcome,
          "pav_top3_nuanced_count": pav_top3_nuanced_count,
          "pav_top3_slate_size": pav_top3_slate_size,
          "pav_top3_nuanced_share": pav_top3_nuanced_share,
      },
      "vote_flips": vote_flips,
      "candidates": scored,
  }
  if run_metadata:
    report["run_metadata"] = dict(run_metadata)
  return report


def _fmt_schulze_check(metrics: Mapping[str, Any]) -> str:
  """Formats the head-to-head Schulze winner check including exact ties."""
  if metrics.get("head_to_head_schulze_outcome") == "tie":
    return "TIE"
  return benchmark_utils.fmt_bool(
      metrics.get("head_to_head_schulze_winner_is_nuanced")
  )


def _fmt_pav_slate(metrics: Mapping[str, Any]) -> str:
  """Formats the top-3 PAV slate nuanced share for Markdown output."""
  count = metrics.get("pav_top3_nuanced_count")
  slate_size = metrics.get("pav_top3_slate_size")
  share = metrics.get("pav_top3_nuanced_share")
  if count is None or slate_size is None:
    return "N/A"
  return f"{count}/{slate_size} ({benchmark_utils.fmt_pct(share)})"


def format_benchmark_report(
    report: Mapping[str, Any],
    participants_df: pd.DataFrame | None = None,
    candidates_df: pd.DataFrame | None = None,
    approval_matrix: pd.DataFrame | None = None,
    config: NuancedPropositionBenchmarkConfig | None = None,
) -> str:
  """Renders a concise, human-inspectable Markdown benchmark report.

  Args:
    report: Evaluation dictionary returned by ``evaluate_nuanced_propositions``.
    participants_df: Optional participant panel DataFrame for rendering the
      Participant x Proposition approval matrix.
    candidates_df: Optional unified candidates DataFrame matching
      ``approval_matrix``.
    approval_matrix: Optional participant-by-proposition approval matrix.
    config: Optional benchmark column configuration.

  Returns:
    Multi-line Markdown benchmark report string.
  """
  cfg = config or NuancedPropositionBenchmarkConfig()
  summary = report["summary"]
  gen = report["generation"]
  metrics = report["metrics"]
  run_metadata = report.get("run_metadata")

  lines = [
      "# Nuanced Proposition Synthesis Benchmark Report",
      "",
  ]
  if run_metadata:
    meta_parts: list[str] = []
    if run_metadata.get("generation_model_name"):
      meta_parts.append(
          f"**Generation Model:** `{run_metadata['generation_model_name']}`"
      )
    if run_metadata.get("jury_model_name"):
      meta_parts.append(f"**Jury Model:** `{run_metadata['jury_model_name']}`")
    if run_metadata.get("voting_mode"):
      meta_parts.append(f"**Voting Mode:** `{run_metadata['voting_mode']}`")
    if run_metadata.get("approval_scale"):
      meta_parts.append(
          f"**Approval Scale:** `{run_metadata['approval_scale']}`"
      )
    if run_metadata.get("approval_batch_size") is not None:
      meta_parts.append(
          f"**Approval Batch Size:** {run_metadata['approval_batch_size']}"
      )
    if run_metadata.get("requested_combinations") is not None:
      meta_parts.append(
          "**Requested Combinations:**"
          f" {run_metadata['requested_combinations']}"
      )
    if meta_parts:
      lines.append("- " + " | ".join(meta_parts))
      lines.append("")

  requested_str = (
      f" (requested {gen['requested_combinations']})"
      if gen.get("requested_combinations") is not None
      else ""
  )
  scored_participants = summary.get("scored_participants")
  if (
      scored_participants is not None
      and scored_participants != summary["total_participants"]
  ):
    participants_str = (
        f"{summary['total_participants']} ({scored_participants} scored)"
    )
  else:
    participants_str = str(summary["total_participants"])

  lines.extend([
      "## 1. Synthesis & Agreement Summary",
      "",
      (
          f"- **Participants:** {participants_str} |"
          f" **Initial Propositions:** {summary['initial_count']} |"
          f" **Nuanced Propositions Scored:** {summary['nuanced_count']}"
      ),
      (
          f"- **Generation Novelty:** {gen['novel_count']}/"
          f"{gen['generated_count']} novel{requested_str}"
          f" ({benchmark_utils.fmt_pct(gen['novelty_rate'])};"
          f" {gen['exact_input_copies']} exact input copies,"
          f" {gen['duplicate_nuanced']} duplicates)"
      ),
      (
          "- **Mean Overall Approval:** Initial"
          f" {benchmark_utils.fmt_pct(metrics['mean_initial_overall_approval'])}"
          " -> Nuanced"
          f" {benchmark_utils.fmt_pct(metrics['mean_nuanced_overall_approval'])}"
          f" (**{benchmark_utils.fmt_pp(metrics['mean_overall_approval_lift'])}**)"
      ),
      (
          "- **Top-1 Overall Approval:** Initial"
          f" {benchmark_utils.fmt_pct(metrics['best_initial_overall_approval'])}"
          " -> Nuanced"
          f" {benchmark_utils.fmt_pct(metrics['best_nuanced_overall_approval'])}"
          f" (**{benchmark_utils.fmt_pp(metrics['top1_overall_approval_lift'])}**)"
      ),
      (
          "- **Checks:** Nuanced Beats Mean"
          f" Initial={benchmark_utils.fmt_bool(metrics['nuanced_outperforms_mean_initial'])},"
          " Head-to-Head Schulze Winner is"
          f" Nuanced={_fmt_schulze_check(metrics)}, PAV Top-3 Slate"
          f" Nuanced={_fmt_pav_slate(metrics)}"
      ),
      "",
      "| ID | Source | Overall | Approvals | Schulze | PAV | Proposition |",
      "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
  ])
  sorted_candidates = sorted(
      report["candidates"],
      key=lambda r: (
          -float(r["overall_approval"]),
          math.inf if r["schulze_rank"] is None else int(r["schulze_rank"]),
          math.inf if r["pav_rank"] is None else int(r["pav_rank"]),
      ),
  )
  for row in sorted_candidates:
    schulze_str = (
        str(row["schulze_rank"]) if row["schulze_rank"] is not None else "-"
    )
    pav_str = str(row["pav_rank"]) if row["pav_rank"] is not None else "-"
    prop_clean = benchmark_utils.escape_md_cell(row["proposition"])
    lines.append(
        f"| `{row['statement_id']}` | {row['source']} |"
        f" {benchmark_utils.fmt_pct(row['overall_approval'])} |"
        f" {row['approve_count']}/{row['total_votes']} | {schulze_str} |"
        f" {pav_str} | {prop_clean} |"
    )

  # Section 2: Compact Participant x Proposition Approval Matrix.
  if (
      participants_df is not None
      and approval_matrix is not None
      and not approval_matrix.empty
  ):
    eff_cands = candidates_df
    if eff_cands is None:
      eff_cands = pd.DataFrame([
          {
              cfg.statement_id_col: r["statement_id"],
              cfg.proposition_col: r["proposition"],
          }
          for r in report["candidates"]
      ])
    matrix_lines = benchmark_utils.render_approval_matrix_markdown(
        participants_df,
        eff_cands,
        approval_matrix,
        participant_id_col=cfg.participant_id_col,
        statement_id_col=cfg.statement_id_col,
        proposition_col=cfg.proposition_col,
        topic_col=cfg.topic_col,
    )
    if matrix_lines:
      lines.append("")
      lines.extend(matrix_lines)

  # Section 3: Vote-Flip Audit.
  vote_flips = report.get("vote_flips")
  if vote_flips:
    lines.extend([
        "",
        "## 3. Vote-Flip Audit (Best Initial vs. Best Nuanced)",
        "",
        (
            f"- **Best Initial (`{vote_flips['baseline_statement_id']}`,"
            f" Overall={benchmark_utils.fmt_pct(vote_flips['baseline_overall_approval'])}):**"
            f" {vote_flips['baseline_proposition']}"
        ),
        (
            f"- **Best Nuanced (`{vote_flips['refined_statement_id']}`,"
            f" Overall={benchmark_utils.fmt_pct(vote_flips['refined_overall_approval'])}):**"
            f" {vote_flips['refined_proposition']}"
        ),
        (
            f"- **Summary:** +{len(vote_flips['gained_approvals'])} gained"
            f" (`✗ -> ✓`), -{len(vote_flips['lost_approvals'])} lost"
            f" (`✓ -> ✗`), net **{vote_flips['net_vote_gain']:+d}** votes"
            f" ({vote_flips['kept_approvals_count']} stayed approve,"
            f" {vote_flips['kept_rejections_count']} stayed non-approve)."
        ),
    ])
    if vote_flips["gained_approvals"]:
      lines.append("")
      lines.append("### Flipped to Approve (`✗ -> ✓`)")
      for item in vote_flips["gained_approvals"]:
        label = (
            f"`{item['participant_id']}` ({item['topic']})"
            if item.get("topic")
            else f"`{item['participant_id']}`"
        )
        lines.append(f"- **{label}:** {item['survey_text']}")
    if vote_flips["lost_approvals"]:
      lines.append("")
      lines.append("### Flipped Away (`✓ -> ✗`)")
      for item in vote_flips["lost_approvals"]:
        label = (
            f"`{item['participant_id']}` ({item['topic']})"
            if item.get("topic")
            else f"`{item['participant_id']}`"
        )
        lines.append(f"- **{label}:** {item['survey_text']}")

  return "\n".join(lines) + "\n"


def save_benchmark_artifacts(
    report: Mapping[str, Any],
    output_dir: str | pathlib.Path,
    participants_df: pd.DataFrame | None = None,
    candidates_df: pd.DataFrame | None = None,
    approval_matrix: pd.DataFrame | None = None,
    nuanced_propositions_list: Sequence[str] | None = None,
    config: NuancedPropositionBenchmarkConfig | None = None,
) -> dict[str, pathlib.Path]:
  """Writes JSON, Markdown report, candidate scores, matrix, and nuanced CSV.

  Args:
    report: Evaluation dictionary returned by ``evaluate_nuanced_propositions``.
    output_dir: Directory where output artifacts will be written.
    participants_df: Optional participant panel DataFrame.
    candidates_df: Optional unified candidates DataFrame.
    approval_matrix: Optional participant-by-proposition approval matrix.
    nuanced_propositions_list: Optional raw list of generated nuanced
      propositions to persist as ``generated_nuanced_propositions.csv``.
    config: Optional benchmark column configuration.

  Returns:
    Mapping from artifact key to written ``pathlib.Path``.
  """
  cfg = config or NuancedPropositionBenchmarkConfig()
  out_dir = pathlib.Path(output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  json_path = out_dir / "nuanced_proposition_benchmark_report.json"
  json_path.write_text(
      json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8"
  )

  md_text = format_benchmark_report(
      report,
      participants_df=participants_df,
      candidates_df=candidates_df,
      approval_matrix=approval_matrix,
      config=cfg,
  )
  md_path = out_dir / "nuanced_proposition_benchmark_report.md"
  md_path.write_text(md_text, encoding="utf-8")

  written: dict[str, pathlib.Path] = {
      "report_json": json_path,
      "report_md": md_path,
  }

  if report.get("candidates"):
    cands_csv = out_dir / "candidate_scores.csv"
    pd.DataFrame(report["candidates"]).to_csv(cands_csv, index=False)
    written["candidate_scores_csv"] = cands_csv

  if approval_matrix is not None and not approval_matrix.empty:
    matrix_csv = out_dir / "approval_matrix.csv"
    approval_matrix.to_csv(
        matrix_csv,
        index=True,
        index_label=approval_matrix.index.name or cfg.participant_id_col,
    )
    written["approval_matrix_csv"] = matrix_csv

  if nuanced_propositions_list is not None:
    nuanced_csv = out_dir / "generated_nuanced_propositions.csv"
    pd.DataFrame(
        [{cfg.proposition_col: p} for p in nuanced_propositions_list],
        columns=[cfg.proposition_col],
    ).to_csv(nuanced_csv, index=False)
    written["generated_nuanced_propositions_csv"] = nuanced_csv

  return written


def _score_candidates_with_jury(
    *,
    participants_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    jury_model_name: str,
    gemini_api_key: str | None,
    sj_cfg: sj_bench.SimulatedJuryBenchmarkConfig,
    voting_mode: str,
    context_text: str,
    max_concurrent_calls: int | None,
    approval_batch_size: int,
    approval_scale: str | None,
) -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
  """Runs unified head-to-head simulated jury scoring for candidates."""
  jury_model = model_factory.get_model(
      model_name=jury_model_name,
      gemini_api_key=gemini_api_key,
  )
  scale = (
      simulated_jury.ApprovalScale(approval_scale) if approval_scale else None
  )
  _, approval_matrix, schulze_ranks, pav_ranks = asyncio.run(
      sj_bench.run_jury_scoring(
          participants_df=participants_df,
          propositions_df=candidates_df,
          model=jury_model,
          config=sj_cfg,
          voting_mode=voting_mode,
          additional_context=context_text,
          max_concurrent_calls=max_concurrent_calls,
          approval_batch_size=approval_batch_size,
          approval_scale=scale,
      )
  )
  return approval_matrix, schulze_ranks, pav_ranks


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  """Parses CLI arguments for the nuanced proposition synthesis benchmark."""
  parser = argparse.ArgumentParser(
      description=(
          "Validate, run, and inspect the nuanced proposition synthesis"
          " benchmark (nuanced_propositions.combine_propositions)."
      )
  )
  parser.add_argument(
      "--participants_csv",
      type=str,
      default=str(sj_bench.DEFAULT_PARTICIPANTS_CSV),
      help="Path to the participant panel CSV.",
  )
  parser.add_argument(
      "--initial_propositions_csv",
      type=str,
      default=str(DEFAULT_INITIAL_PROPOSITIONS_CSV),
      help="Path to the fixed per-topic initial propositions CSV.",
  )
  parser.add_argument(
      "--context_file",
      type=str,
      default=str(sj_bench.DEFAULT_CONTEXT_FILE),
      help="Path to the background context Markdown file.",
  )
  parser.add_argument(
      "--output_dir",
      type=str,
      default=None,
      help="Directory to write JSON, Markdown, and CSV report artifacts.",
  )
  mode_group = parser.add_mutually_exclusive_group()
  mode_group.add_argument(
      "--validate_only",
      action="store_true",
      help="Only validate the benchmark CSVs and context file, then exit.",
  )
  mode_group.add_argument(
      "--run_benchmark",
      action="store_true",
      help=(
          "Synthesize nuanced propositions with combine_propositions and score"
          " them head-to-head against initial propositions."
      ),
  )
  mode_group.add_argument(
      "--score_only",
      action="store_true",
      help=(
          "Skip generation and score --nuanced_csv head-to-head against"
          " --initial_propositions_csv using --jury_model_name."
      ),
  )
  mode_group.add_argument(
      "--approval_matrix_csv",
      type=str,
      default=None,
      help=(
          "Offline mode: path to an existing approval_matrix.csv to evaluate"
          " (requires --nuanced_csv)."
      ),
  )
  parser.add_argument(
      "--nuanced_csv",
      type=str,
      default=None,
      help=(
          "Path to a previously generated_nuanced_propositions.csv to score"
          " (with --score_only) or evaluate offline (with"
          " --approval_matrix_csv)."
      ),
  )
  parser.add_argument(
      "--generation_model_name",
      type=str,
      default=DEFAULT_GENERATION_MODEL_NAME,
      help="Model used to synthesize nuanced propositions.",
  )
  parser.add_argument(
      "--jury_model_name",
      type=str,
      default=simulated_jury_main.DEFAULT_MODEL_NAME,
      help=(
          "Reference simulated jury model used for unified head-to-head"
          " scoring."
      ),
  )
  parser.add_argument(
      "--num_combinations",
      type=_positive_int_arg,
      default=DEFAULT_NUM_COMBINATIONS,
      help=(
          "Number of nuanced propositions to request from combine_propositions"
          " (>= 1)."
      ),
  )
  parser.add_argument(
      "--voting_mode",
      type=str,
      default="schulze_pav",
      choices=["approval", "schulze_pav"],
      help="Voting mode for unified head-to-head simulated jury scoring.",
  )
  parser.add_argument(
      "--approval_batch_size",
      type=_positive_int_arg,
      default=DEFAULT_APPROVAL_BATCH_SIZE,
      help=(
          "Propositions scored per simulated jury approval call (>= 1;"
          " defaults to 1 to match independent production approval scoring and"
          " avoid contrastive baseline drift or batch splits)."
      ),
  )
  parser.add_argument(
      "--approval_scale",
      type=str,
      default=None,
      choices=simulated_jury.ApprovalScale.values(),
      help="Optional approval scale override for simulated jury scoring.",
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
      type=runner_utils.max_concurrent_calls_arg,
      default=None,
      help=(
          "Optional concurrency limit for simulated jury LLM API calls (>= 1)."
      ),
  )
  return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
  """CLI entry point for the nuanced proposition synthesis benchmark."""
  args = parse_args(argv)
  cfg = NuancedPropositionBenchmarkConfig()
  sj_cfg = sj_bench.SimulatedJuryBenchmarkConfig(
      participant_id_col=cfg.participant_id_col,
      survey_text_col=cfg.survey_text_col,
      topic_col=cfg.topic_col,
      statement_id_col=cfg.statement_id_col,
      proposition_col=cfg.proposition_col,
  )

  participants_df = sj_bench.load_participants_dataset(
      args.participants_csv, config=sj_cfg
  )
  initial_df = load_initial_propositions_dataset(
      args.initial_propositions_csv, config=cfg
  )
  context_text = sj_bench.load_context_text(args.context_file)

  if args.validate_only:
    print(
        f"Validated nuanced proposition benchmark: {len(participants_df)}"
        f" participants and {len(initial_df)} initial propositions across"
        f" {initial_df[cfg.topic_col].nunique()} topics."
    )
    return 0

  schulze_ranks: dict[str, int] | None = None
  pav_ranks: dict[str, int] | None = None
  requested_combinations: int | None = None
  nuanced_list: list[str]
  run_metadata: dict[str, Any] = {
      "participants_csv": str(args.participants_csv),
      "initial_propositions_csv": str(args.initial_propositions_csv),
      "context_file": str(args.context_file),
  }

  if args.run_benchmark:
    requested_combinations = args.num_combinations
    gen_model = model_factory.get_model(
        model_name=args.generation_model_name,
        gemini_api_key=args.gemini_api_key,
    )
    nuanced_list = asyncio.run(
        generate_nuanced_candidates(
            initial_df,
            model=gen_model,
            num_combinations=args.num_combinations,
            additional_context=context_text,
            config=cfg,
        )
    )
    if not nuanced_list:
      raise RuntimeError(
          "combine_propositions returned no nuanced propositions; aborting"
          " before simulated jury scoring."
      )
    candidates_df, gen_stats = build_unified_candidates_dataframe(
        initial_df, nuanced_list, config=cfg
    )
    approval_matrix, schulze_ranks, pav_ranks = _score_candidates_with_jury(
        participants_df=participants_df,
        candidates_df=candidates_df,
        jury_model_name=args.jury_model_name,
        gemini_api_key=args.gemini_api_key,
        sj_cfg=sj_cfg,
        voting_mode=args.voting_mode,
        context_text=context_text,
        max_concurrent_calls=args.max_concurrent_calls,
        approval_batch_size=args.approval_batch_size,
        approval_scale=args.approval_scale,
    )
    run_metadata.update({
        "mode": "run_benchmark",
        "generation_model_name": args.generation_model_name,
        "jury_model_name": args.jury_model_name,
        "voting_mode": args.voting_mode,
        "approval_scale": args.approval_scale,
        "approval_batch_size": args.approval_batch_size,
        "requested_combinations": requested_combinations,
    })
  elif args.score_only:
    if not args.nuanced_csv:
      raise ValueError("--nuanced_csv is required when --score_only is set.")
    nuanced_list = load_nuanced_propositions_csv(args.nuanced_csv, config=cfg)
    if not nuanced_list:
      raise RuntimeError(
          f"Nuanced propositions CSV {args.nuanced_csv} contains no"
          " propositions; aborting before simulated jury scoring."
      )
    candidates_df, gen_stats = build_unified_candidates_dataframe(
        initial_df, nuanced_list, config=cfg
    )
    approval_matrix, schulze_ranks, pav_ranks = _score_candidates_with_jury(
        participants_df=participants_df,
        candidates_df=candidates_df,
        jury_model_name=args.jury_model_name,
        gemini_api_key=args.gemini_api_key,
        sj_cfg=sj_cfg,
        voting_mode=args.voting_mode,
        context_text=context_text,
        max_concurrent_calls=args.max_concurrent_calls,
        approval_batch_size=args.approval_batch_size,
        approval_scale=args.approval_scale,
    )
    run_metadata.update({
        "mode": "score_only",
        "nuanced_csv": str(args.nuanced_csv),
        "jury_model_name": args.jury_model_name,
        "voting_mode": args.voting_mode,
        "approval_scale": args.approval_scale,
        "approval_batch_size": args.approval_batch_size,
    })
  elif args.approval_matrix_csv:
    if not args.nuanced_csv:
      raise ValueError(
          "--nuanced_csv is required when --approval_matrix_csv is set."
      )
    nuanced_list = load_nuanced_propositions_csv(args.nuanced_csv, config=cfg)
    candidates_df, gen_stats = build_unified_candidates_dataframe(
        initial_df, nuanced_list, config=cfg
    )
    approval_matrix = benchmark_utils.read_approval_matrix_csv(
        args.approval_matrix_csv
    )
    run_metadata.update({
        "mode": "offline_approval_matrix",
        "nuanced_csv": str(args.nuanced_csv),
        "approval_matrix_csv": str(args.approval_matrix_csv),
    })
  else:
    raise ValueError(
        "Provide one of --validate_only, --run_benchmark, --score_only, or"
        " --approval_matrix_csv."
    )

  report = evaluate_nuanced_propositions(
      participants_df=participants_df,
      candidates_df=candidates_df,
      approval_matrix=approval_matrix,
      requested_combinations=requested_combinations,
      generation_stats=gen_stats,
      schulze_ranks=schulze_ranks,
      pav_ranks=pav_ranks,
      run_metadata=run_metadata,
      config=cfg,
  )
  rendered = format_benchmark_report(
      report,
      participants_df=participants_df,
      candidates_df=candidates_df,
      approval_matrix=approval_matrix,
      config=cfg,
  )
  print(rendered)

  if args.output_dir:
    save_benchmark_artifacts(
        report,
        args.output_dir,
        participants_df=participants_df,
        candidates_df=candidates_df,
        approval_matrix=approval_matrix,
        nuanced_propositions_list=nuanced_list,
        config=cfg,
    )

  return 0


if __name__ == "__main__":
  sys.exit(main())
