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
"""Benchmark loader, runner, and evaluator for initial proposition generation.

Evaluates ``src/propositions/proposition_generator.generate_propositions`` in
isolation from categorization, deduplication, and cross-topic nuanced
proposition synthesis.

Note on scope: ``src/evals/benchmarks/cursive_curriculum_18.csv`` is a
lightweight plumbing and smoke-test fixture whose existing opinion labels
already cover their groups' 2-5 quotes closely, so a faithful model may
legitimately emit few or zero novel propositions. A purpose-built benchmark
fixture with coarsened opinion labels, planted missing sub-opinions, and
negative controls is planned for a follow-up change.

Given categorized survey responses with ``participant_id``, ``topic``,
``opinion``, ``quote``, and ``survey_text`` columns (defaulting to
``src/evals/benchmarks/cursive_curriculum_18.csv``), the benchmark:

1. Runs ``proposition_generator.generate_propositions`` to refine each
   ``(topic, opinion)`` group's participant quotes into candidate declarative
   propositions.
2. Evaluates deterministic structural and prompt-rule compliance: per-opinion
   coverage (based on pre-backfill LLM parses), novel generation count, budget
   adherence, duplicate and cross-opinion copy detection, single-sentence
   formatting, declarative framing, and conciseness.
3. Optionally scores the verbatim input opinions alongside the generated
   propositions in one unified shuffled ``simulated_jury`` pass (using a
   configurable reference jury model) to check in-group faithfulness (> 50%)
   and report informational breadth/ranking metrics (out-of-group appeal lift,
   per-opinion refinement lift, and head-to-head Schulze/PAV outcomes).
"""

import argparse
import asyncio
from collections.abc import Mapping, Sequence
import dataclasses
import json
import logging
import math
import pathlib
import re
import sys
from typing import Any

import numpy as np
import pandas as pd

from src import runner_utils
from src.evals import benchmark_utils
from src.evals import simulated_jury_benchmark as sj_bench
from src.models import base_model
from src.models import model_factory
from src.propositions import proposition_generator
from src.simulated_jury import main as simulated_jury_main
from src.simulated_jury import simulated_jury


DEFAULT_PARTICIPANTS_CSV = sj_bench.DEFAULT_PARTICIPANTS_CSV
DEFAULT_CONTEXT_FILE = sj_bench.DEFAULT_CONTEXT_FILE
DEFAULT_GENERATION_MODEL_NAME = "gemini-3.5-flash"
DEFAULT_PROP_COUNT = 2
DEFAULT_APPROVAL_BATCH_SIZE = 1
DEFAULT_FAITHFULNESS_THRESHOLD = 0.5
PAV_SLATE_SIZE = 3

_ABBREVIATION_RE = re.compile(
    r"\b(?:(?:Mr|Mrs|Ms|Dr|Prof|Jr|Sr|St|vs|etc)\.|(?:[a-z]\.){2,})",
    re.IGNORECASE,
)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_FIRST_PERSON_OPINION_RE = re.compile(
    r"\b(?:i\s+(?:think|believe|feel|agree|disagree)"
    r"|we\s+(?:think|believe|feel)"
    r"|in\s+(?:my|our)\s+opinion)\b",
    re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True)
class PropositionGenerationBenchmarkConfig:
  """Column configuration for the proposition generation benchmark.

  Attributes:
    participant_id_col: Unique participant identifier column.
    topic_col: Categorized topic column.
    opinion_col: Categorized opinion column.
    quote_col: Extracted quote column read by ``proposition_generator``.
    survey_text_col: Full participant response column read by
      ``simulated_jury``.
    statement_id_col: Short identifier column for candidate propositions.
    opinion_id_col: Short identifier column for ``(topic, opinion)`` groups.
    source_col: Candidate origin column (``opinion_baseline`` or ``generated``).
    proposition_col: Proposition text column scored by ``simulated_jury``.
  """

  participant_id_col: str = "participant_id"
  topic_col: str = "topic"
  opinion_col: str = "opinion"
  quote_col: str = "quote"
  survey_text_col: str = "survey_text"
  statement_id_col: str = "statement_id"
  opinion_id_col: str = "opinion_id"
  source_col: str = "source"
  proposition_col: str = "proposition"


def _clean_text(value: Any) -> str:
  """Converts a scalar cell value to stripped text, treating NA as empty."""
  if value is None:
    return ""
  if isinstance(value, str):
    return value.strip()
  try:
    if bool(pd.isna(value)):
      return ""
  except (TypeError, ValueError):
    pass
  return str(value).strip()


def is_single_sentence(text: str) -> bool:
  """Returns True if ``text`` is a single clean sentence without bullets."""
  stripped = text.strip()
  if not stripped or "\n" in stripped or "\r" in stripped:
    return False
  if _BULLET_PREFIX_RE.match(stripped):
    return False
  masked = _ABBREVIATION_RE.sub("ABBR", stripped)
  sentences = [
      part.strip()
      for part in re.split(r"[.!?]+(?:\s+|$)", masked)
      if part.strip()
  ]
  return len(sentences) == 1


def is_declarative_framing(text: str) -> bool:
  """Returns True if ``text`` uses declarative framing without hedging."""
  stripped = text.strip()
  if not stripped or stripped.endswith("?"):
    return False
  return _FIRST_PERSON_OPINION_RE.search(stripped) is None


def load_categorized_dataset(
    csv_path: str | pathlib.Path = DEFAULT_PARTICIPANTS_CSV,
    config: PropositionGenerationBenchmarkConfig | None = None,
) -> pd.DataFrame:
  """Loads and validates the categorized participant dataset CSV.

  Args:
    csv_path: Path to the categorized survey CSV file.
    config: Optional benchmark column configuration.

  Returns:
    Validated pandas DataFrame containing ``participant_id``, ``topic``,
    ``opinion``, ``quote``, and ``survey_text``.

  Raises:
    FileNotFoundError: If ``csv_path`` does not exist.
    ValueError: If required columns are missing, rows are empty, required
      fields are blank, participant IDs are duplicated, normalized non-Other
      opinions are duplicated across distinct ``(topic, opinion)`` pairs, or
      fewer than 2 non-Other ``(topic, opinion)`` groups exist.
  """
  cfg = config or PropositionGenerationBenchmarkConfig()
  path = pathlib.Path(csv_path)
  if not path.exists():
    raise FileNotFoundError(f"Categorized benchmark CSV not found: {path}")

  df = pd.read_csv(path, dtype=str, keep_default_na=False)
  required_cols = [
      cfg.participant_id_col,
      cfg.topic_col,
      cfg.opinion_col,
      cfg.quote_col,
      cfg.survey_text_col,
  ]
  missing = [col for col in required_cols if col not in df.columns]
  if missing:
    raise ValueError(
        f"Categorized benchmark CSV {path} is missing required columns:"
        f" {missing}"
    )

  if df.empty:
    raise ValueError(f"Categorized benchmark CSV {path} is empty.")

  for col in required_cols:
    stripped = df[col].astype(str).str.strip()
    if stripped.eq("").any():
      raise ValueError(
          f"Categorized benchmark CSV {path} contains empty values in column"
          f" '{col}'."
      )
    df[col] = stripped

  if df[cfg.participant_id_col].duplicated().any():
    dups = (
        df.loc[df[cfg.participant_id_col].duplicated(), cfg.participant_id_col]
        .drop_duplicates()
        .tolist()
    )
    raise ValueError(
        f"Categorized benchmark CSV {path} contains duplicate"
        f" participant_id(s): {dups}"
    )

  non_other = df[~proposition_generator._is_other_opinion(df[cfg.opinion_col])]
  distinct_pairs = non_other[[cfg.topic_col, cfg.opinion_col]].drop_duplicates()
  norm_opinions = distinct_pairs[cfg.opinion_col].map(
      benchmark_utils.normalize_text
  )
  if norm_opinions.duplicated().any():
    dup_ops = (
        distinct_pairs.loc[norm_opinions.duplicated(), cfg.opinion_col]
        .drop_duplicates()
        .tolist()
    )
    raise ValueError(
        f"Categorized benchmark CSV {path} contains duplicate normalized"
        f" opinion(s): {dup_ops}"
    )

  if len(distinct_pairs) < 2:
    raise ValueError(
        f"Categorized benchmark CSV {path} must contain at least 2 distinct"
        " non-Other (topic, opinion) groups."
    )

  return df


def extract_opinion_groups(
    dataset_df: pd.DataFrame,
    config: PropositionGenerationBenchmarkConfig | None = None,
) -> list[dict[str, Any]]:
  """Extracts ordered non-Other ``(topic, opinion)`` groups and participants.

  Skips case-insensitive ``"Other"`` opinion rows to match
  ``run_proposition_generation(..., include_other_opinions=False)`` while
  keeping those participants in ``dataset_df`` for simulated jury scoring.
  Groups by normalized ``(topic, opinion)`` text for parity with
  ``build_unified_candidates_dataframe``.
  """
  cfg = config or PropositionGenerationBenchmarkConfig()
  non_other = dataset_df[
      ~proposition_generator._is_other_opinion(dataset_df[cfg.opinion_col])
  ]
  if non_other.empty:
    return []
  norm_topic = non_other[cfg.topic_col].map(
      lambda v: benchmark_utils.normalize_text(_clean_text(v))
  )
  norm_opinion = non_other[cfg.opinion_col].map(
      lambda v: benchmark_utils.normalize_text(_clean_text(v))
  )
  groups: list[dict[str, Any]] = []
  for idx, (_, grp) in enumerate(
      non_other.groupby([norm_topic, norm_opinion], sort=False), start=1
  ):
    groups.append({
        "opinion_id": f"op_{idx}",
        "topic": _clean_text(grp[cfg.topic_col].iloc[0]),
        "opinion": _clean_text(grp[cfg.opinion_col].iloc[0]),
        "participant_ids": (
            grp[cfg.participant_id_col].astype(str).str.strip().tolist()
        ),
    })
  return groups


def _count_llm_api_failures(llm_response_stats: pd.DataFrame | None) -> int:
  """Counts failed LLM jobs from ``llm_response_stats``."""
  if llm_response_stats is None or llm_response_stats.empty:
    return 0
  if "is_success" in llm_response_stats.columns:
    return int(
        (
            ~llm_response_stats["is_success"].map(benchmark_utils.coerce_bool)
        ).sum()
    )
  if "is_complete_failure" in llm_response_stats.columns:
    return int(
        llm_response_stats["is_complete_failure"]
        .map(benchmark_utils.coerce_bool)
        .sum()
    )
  return 0


def load_generated_propositions_csv(
    csv_path: str | pathlib.Path,
    config: PropositionGenerationBenchmarkConfig | None = None,
) -> pd.DataFrame:
  """Loads previously generated propositions from a CSV file.

  Args:
    csv_path: Path to a ``generated_propositions.csv`` file containing
      ``topic``, ``opinion``, and ``proposition`` columns.
    config: Optional benchmark column configuration.

  Returns:
    DataFrame with trimmed ``topic``, ``opinion``, and ``proposition`` columns
    (plus optional ``reasoning`` and ``has_parsed_llm_output`` if present).

  Raises:
    FileNotFoundError: If ``csv_path`` does not exist.
    ValueError: If required columns are missing.
  """
  cfg = config or PropositionGenerationBenchmarkConfig()
  path = pathlib.Path(csv_path)
  if not path.exists():
    raise FileNotFoundError(f"Generated propositions CSV not found: {path}")

  df = pd.read_csv(path, dtype=str, keep_default_na=False)
  required = [cfg.topic_col, cfg.opinion_col, cfg.proposition_col]
  missing = [col for col in required if col not in df.columns]
  if missing:
    raise ValueError(
        f"Generated propositions CSV {path} is missing required columns:"
        f" {missing}"
    )

  keep_cols = list(required)
  if "reasoning" in df.columns:
    keep_cols.append("reasoning")
  has_parsed_col = "has_parsed_llm_output" in df.columns
  if has_parsed_col:
    keep_cols.append("has_parsed_llm_output")
  cleaned = df[keep_cols].copy()
  for col in keep_cols:
    cleaned[col] = cleaned[col].astype(str).str.strip()
  cleaned = cleaned[cleaned[cfg.proposition_col].ne("")].reset_index(drop=True)
  if has_parsed_col:
    cleaned["has_parsed_llm_output"] = cleaned["has_parsed_llm_output"].map(
        benchmark_utils.coerce_bool
    )
  return cleaned


def _flatten_world_model_df(
    merged_df: pd.DataFrame,
    config: PropositionGenerationBenchmarkConfig,
) -> pd.DataFrame:
  """Flattens ``proposition_generator.generate_propositions`` output to rows."""
  rows: list[dict[str, Any]] = []
  has_parsed_col = "has_parsed_llm_output" in merged_df.columns
  empty_cols = [config.topic_col, config.opinion_col, config.proposition_col]
  if has_parsed_col:
    empty_cols.append("has_parsed_llm_output")
  if merged_df.empty:
    return pd.DataFrame(columns=empty_cols)

  for _, row in merged_df.iterrows():
    topic = _clean_text(row.get("topic"))
    opinion = _clean_text(row.get("opinion"))
    props_df = row.get("propositions")
    if not isinstance(props_df, pd.DataFrame) or props_df.empty:
      continue
    has_reasoning = "reasoning" in props_df.columns
    has_parsed = (
        benchmark_utils.coerce_bool(row["has_parsed_llm_output"])
        if has_parsed_col
        else True
    )
    for _, prop_row in props_df.iterrows():
      prop_text = _clean_text(prop_row.get("proposition"))
      if not prop_text:
        continue
      entry: dict[str, Any] = {
          config.topic_col: topic,
          config.opinion_col: opinion,
          config.proposition_col: prop_text,
      }
      if has_reasoning:
        entry["reasoning"] = _clean_text(prop_row.get("reasoning"))
      if has_parsed_col:
        entry["has_parsed_llm_output"] = has_parsed
      rows.append(entry)

  if not rows:
    return pd.DataFrame(columns=empty_cols)
  return pd.DataFrame(rows)


async def run_proposition_generation(
    dataset_df: pd.DataFrame,
    *,
    model: base_model.BaseModel | None,
    prop_count: int = DEFAULT_PROP_COUNT,
    include_opinion: bool = True,
    reasoning: bool = False,
    additional_context: str | None = None,
    max_concurrent_calls: int | None = None,
    config: PropositionGenerationBenchmarkConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Calls ``proposition_generator.generate_propositions`` directly on inputs.

  Args:
    dataset_df: Validated categorized participant DataFrame.
    model: Generative ``BaseModel`` instance (may be ``None`` only when
      ``include_opinion=True`` and ``prop_count=0``).
    prop_count: Maximum new propositions to request per opinion.
    include_opinion: Whether to preserve the verbatim opinion text alongside
      generated propositions (matches ``proposition_generator`` default).
    reasoning: Whether to request reasoning alongside each statement.
    additional_context: Optional background framing context.
    max_concurrent_calls: Optional concurrency limit for generation LLM calls.
    config: Optional benchmark configuration.

  Returns:
    Tuple ``(generated_df, llm_response_stats)`` where ``generated_df`` is a
    flattened DataFrame with ``topic``, ``opinion``, ``proposition``, and
    ``has_parsed_llm_output`` columns (plus ``reasoning`` when
    ``reasoning=True``).
  """
  cfg = config or PropositionGenerationBenchmarkConfig()
  r1_df = dataset_df.rename(
      columns={
          cfg.participant_id_col: "participant_id",
          cfg.topic_col: "topic",
          cfg.opinion_col: "opinion",
          cfg.quote_col: "quote",
      }
  )
  merged_df, llm_response_stats = (
      await proposition_generator.generate_propositions(
          r1_df,
          pd.DataFrame(),
          model=model,
          prop_count=prop_count,
          reasoning=reasoning,
          include_opinion=include_opinion,
          include_other_opinions=False,
          additional_context=additional_context,
          max_concurrent_calls=max_concurrent_calls,
      )
  )
  return _flatten_world_model_df(merged_df, cfg), llm_response_stats


def build_unified_candidates_dataframe(
    opinion_groups: Sequence[Mapping[str, Any]],
    generated_df: pd.DataFrame,
    *,
    prop_count: int | None = None,
    llm_response_stats: pd.DataFrame | None = None,
    config: PropositionGenerationBenchmarkConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
  """Builds the unified baseline + generated slate and computes structural stats.

  Separates verbatim baseline opinions (``source="opinion_baseline"``) from
  newly generated statements (``source="generated"``), filters exact duplicates
  and copies of other opinions so every candidate in the jury slate is unique,
  and checks deterministic prompt-rule compliance.

  Args:
    opinion_groups: Ordered list of ``(topic, opinion)`` group dicts from
      ``extract_opinion_groups``.
    generated_df: Flattened DataFrame with ``topic``, ``opinion``, and
      ``proposition`` columns (and optional ``has_parsed_llm_output``).
    prop_count: Optional requested new-proposition budget per opinion.
    llm_response_stats: Optional stats DataFrame returned by
      ``generate_propositions`` for tracking API-level failures.
    config: Optional benchmark configuration.

  Returns:
    Tuple ``(candidates_df, generation_stats, style_violations)``.
  """
  cfg = config or PropositionGenerationBenchmarkConfig()
  group_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
  all_opinion_norms: dict[str, str] = {}
  rows: list[dict[str, str]] = []

  for grp in opinion_groups:
    key = (
        benchmark_utils.normalize_text(grp["topic"]),
        benchmark_utils.normalize_text(grp["opinion"]),
    )
    group_by_key[key] = grp
    all_opinion_norms[benchmark_utils.normalize_text(grp["opinion"])] = grp[
        "opinion_id"
    ]
    rows.append({
        cfg.statement_id_col: grp["opinion_id"],
        cfg.opinion_id_col: grp["opinion_id"],
        cfg.source_col: "opinion_baseline",
        cfg.topic_col: grp["topic"],
        cfg.opinion_col: grp["opinion"],
        cfg.proposition_col: grp["opinion"],
    })

  opinions_with_any_output: set[str] = set()
  novel_counts_by_opinion: dict[str, int] = {
      grp["opinion_id"]: 0 for grp in opinion_groups
  }
  seen_generated: set[str] = set()
  has_parsed_col = "has_parsed_llm_output" in generated_df.columns

  raw_rows = 0
  verbatim_assigned_count = 0
  exact_other_opinion_copies = 0
  duplicate_generated = 0
  unmatched_group_rows = 0
  novel_count = 0
  single_sentence_ok = 0
  declarative_ok = 0
  word_counts: list[int] = []
  style_violations: list[dict[str, str]] = []

  for _, row in generated_df.iterrows():
    prop = _clean_text(row[cfg.proposition_col])
    if not prop:
      continue
    raw_rows += 1
    key = (
        benchmark_utils.normalize_text(_clean_text(row[cfg.topic_col])),
        benchmark_utils.normalize_text(_clean_text(row[cfg.opinion_col])),
    )
    grp = group_by_key.get(key)
    if grp is None:
      unmatched_group_rows += 1
      continue

    op_id = grp["opinion_id"]
    if not has_parsed_col or benchmark_utils.coerce_bool(
        row["has_parsed_llm_output"]
    ):
      opinions_with_any_output.add(op_id)
    prop_norm = benchmark_utils.normalize_text(prop)
    assigned_op_norm = benchmark_utils.normalize_text(grp["opinion"])

    if prop_norm == assigned_op_norm:
      verbatim_assigned_count += 1
      continue

    if prop_norm in all_opinion_norms:
      exact_other_opinion_copies += 1
      style_violations.append({
          "statement_id": f"{op_id}_copy",
          "opinion_id": op_id,
          "issue": "cross_opinion_copy",
          "proposition": prop,
      })
      continue

    if prop_norm in seen_generated:
      duplicate_generated += 1
      continue

    seen_generated.add(prop_norm)
    novel_counts_by_opinion[op_id] += 1
    novel_count += 1
    gen_id = f"{op_id}_gen_{novel_counts_by_opinion[op_id]}"

    single_ok = is_single_sentence(prop)
    decl_ok = is_declarative_framing(prop)
    if single_ok:
      single_sentence_ok += 1
    else:
      style_violations.append({
          "statement_id": gen_id,
          "opinion_id": op_id,
          "issue": "not_single_sentence",
          "proposition": prop,
      })
    if decl_ok:
      declarative_ok += 1
    else:
      style_violations.append({
          "statement_id": gen_id,
          "opinion_id": op_id,
          "issue": "non_declarative_framing",
          "proposition": prop,
      })
    word_counts.append(len(prop.split()))

    rows.append({
        cfg.statement_id_col: gen_id,
        cfg.opinion_id_col: op_id,
        cfg.source_col: "generated",
        cfg.topic_col: grp["topic"],
        cfg.opinion_col: grp["opinion"],
        cfg.proposition_col: prop,
    })

  total_opinions = len(opinion_groups)
  within_budget_count: int | None = None
  within_budget_rate: float | None = None
  if prop_count is not None and total_opinions:
    within_budget_count = 0
    for grp in opinion_groups:
      op_id = grp["opinion_id"]
      count = novel_counts_by_opinion[op_id]
      if count <= prop_count:
        within_budget_count += 1
      else:
        style_violations.append({
            "statement_id": op_id,
            "opinion_id": op_id,
            "issue": f"exceeded_prop_count ({count}>{prop_count})",
            "proposition": grp["opinion"],
        })
    within_budget_rate = float(within_budget_count / total_opinions)

  non_verbatim_attempts = raw_rows - verbatim_assigned_count
  opinions_with_novel = sum(
      1 for count in novel_counts_by_opinion.values() if count > 0
  )

  stats: dict[str, Any] = {
      "requested_prop_count_per_opinion": prop_count,
      "total_opinions": total_opinions,
      "opinions_with_valid_output": len(opinions_with_any_output),
      "opinion_coverage_rate": (
          float(len(opinions_with_any_output) / total_opinions)
          if total_opinions
          else None
      ),
      "opinions_with_novel_refinements": opinions_with_novel,
      "llm_api_failures": _count_llm_api_failures(llm_response_stats),
      "raw_generated_rows": raw_rows,
      "verbatim_assigned_opinion_rows": verbatim_assigned_count,
      "novel_count": novel_count,
      "exact_other_opinion_copies": exact_other_opinion_copies,
      "duplicate_generated": duplicate_generated,
      "unmatched_group_rows": unmatched_group_rows,
      "novelty_rate": (
          float(novel_count / non_verbatim_attempts)
          if non_verbatim_attempts > 0
          else None
      ),
      "within_budget_opinions": within_budget_count,
      "within_budget_rate": within_budget_rate,
      "single_sentence_rate": (
          float(single_sentence_ok / novel_count) if novel_count else None
      ),
      "declarative_framing_rate": (
          float(declarative_ok / novel_count) if novel_count else None
      ),
      "mean_word_count": benchmark_utils.mean_metric(word_counts),
  }
  return pd.DataFrame(rows), stats, style_violations


def _select_best_candidate(
    rows: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
  """Selects top candidate by overall approval, in-group approval, and rank."""
  if not rows:
    return None
  return max(
      rows,
      key=lambda r: (
          float(r["overall_approval"]),
          (
              float(r["in_group_approval"])
              if r.get("in_group_approval") is not None
              else -1.0
          ),
          (
              -int(r["schulze_rank"])
              if r.get("schulze_rank") is not None
              else -math.inf
          ),
          (-int(r["pav_rank"]) if r.get("pav_rank") is not None else -math.inf),
      ),
  )


def evaluate_proposition_generation(
    dataset_df: pd.DataFrame,
    opinion_groups: Sequence[Mapping[str, Any]],
    candidates_df: pd.DataFrame,
    *,
    approval_matrix: pd.DataFrame | None = None,
    generation_stats: Mapping[str, Any] | None = None,
    style_violations: Sequence[Mapping[str, str]] | None = None,
    schulze_ranks: Mapping[str, int] | None = None,
    pav_ranks: Mapping[str, int] | None = None,
    faithfulness_threshold: float = DEFAULT_FAITHFULNESS_THRESHOLD,
    run_metadata: Mapping[str, Any] | None = None,
    config: PropositionGenerationBenchmarkConfig | None = None,
) -> dict[str, Any]:
  """Evaluates generated propositions on structural rules and jury metrics.

  Args:
    dataset_df: Validated categorized participant DataFrame.
    opinion_groups: Ordered ``(topic, opinion)`` groups from
      ``extract_opinion_groups``.
    candidates_df: Unified DataFrame returned by
      ``build_unified_candidates_dataframe``.
    approval_matrix: Optional participant-by-proposition approval DataFrame (raw
      vote labels or legacy boolean/numeric values, with NaN for missing votes).
      When ``None`` or empty, only deterministic structural and style metrics
      are populated.
    generation_stats: Structural and style stats from
      ``build_unified_candidates_dataframe``.
    style_violations: Deterministic style/budget audit records.
    schulze_ranks: Optional mapping from proposition text to 1-based Schulze
      rank across the unified slate.
    pav_ranks: Optional mapping from proposition text to 1-based PAV rank.
    faithfulness_threshold: Minimum in-group approval rate expected for a
      generated proposition to be considered faithful to its assigned opinion.
    run_metadata: Optional metadata dictionary describing the run (models,
      voting mode, approval scale, batch size, and input paths).
    config: Optional benchmark configuration.

  Returns:
    Evaluation dictionary with ``summary``, ``generation``, ``metrics``,
    ``per_opinion``, ``candidates``, ``style_violations``,
    ``faithfulness_warnings``, and optional ``run_metadata``.
  """
  cfg = config or PropositionGenerationBenchmarkConfig()
  pids = dataset_df[cfg.participant_id_col].astype(str).str.strip().tolist()
  group_by_id = {grp["opinion_id"]: grp for grp in opinion_groups}

  gen_info = dict(generation_stats) if generation_stats else {}
  violations_list = [dict(v) for v in style_violations or []]

  has_matrix = approval_matrix is not None and not approval_matrix.empty
  if has_matrix:
    norm_matrix = benchmark_utils.normalize_approval_matrix(
        approval_matrix,
        pids,
        candidates_df[cfg.proposition_col].tolist(),
    )
  else:
    norm_matrix = pd.DataFrame()
  scored_participants = int(len(norm_matrix))

  scored: list[dict[str, Any]] = []
  faithfulness_warnings: list[dict[str, Any]] = []

  for _, row in candidates_df.iterrows():
    sid = str(row[cfg.statement_id_col])
    op_id = str(row[cfg.opinion_id_col])
    source = str(row[cfg.source_col])
    topic = str(row[cfg.topic_col])
    opinion = str(row[cfg.opinion_col])
    prop = str(row[cfg.proposition_col])
    grp = group_by_id.get(op_id, {})
    in_pids = [
        pid
        for p in grp.get("participant_ids", [])
        if (pid := str(p).strip()) in norm_matrix.index
    ]
    in_set = set(in_pids)
    out_pids = [p for p in norm_matrix.index if p not in in_set]

    overall_approval: float | None = None
    approve_count: int | None = None
    prop_total_votes = 0
    in_group_approval: float | None = None
    in_group_approve_count: int | None = None
    in_group_total = 0
    out_group_approval: float | None = None
    out_group_approve_count: int | None = None
    out_group_total = 0

    if not norm_matrix.empty and prop in norm_matrix.columns:
      prop_col = norm_matrix[prop]
      prop_total_votes = int(prop_col.notna().sum())
      if prop_total_votes:
        approve_count = int(prop_col.sum())
        overall_approval = float(approve_count / prop_total_votes)
      if in_pids:
        in_votes = norm_matrix.loc[in_pids, prop]
        in_group_total = int(in_votes.notna().sum())
        if in_group_total:
          in_group_approve_count = int(in_votes.sum())
          in_group_approval = float(in_group_approve_count / in_group_total)
          if (
              source == "generated"
              and in_group_approval <= faithfulness_threshold
          ):
            missing_ids = [
                pid
                for pid in in_pids
                if not pd.isna(norm_matrix.at[pid, prop])
                and not bool(norm_matrix.at[pid, prop])
            ]
            faithfulness_warnings.append({
                "statement_id": sid,
                "opinion_id": op_id,
                "opinion": opinion,
                "in_group_approval": in_group_approval,
                "missing_in_group_ids": missing_ids,
                "proposition": prop,
            })
      if out_pids:
        out_votes = norm_matrix.loc[out_pids, prop]
        out_group_total = int(out_votes.notna().sum())
        if out_group_total:
          out_group_approve_count = int(out_votes.sum())
          out_group_approval = float(out_group_approve_count / out_group_total)

    scored.append({
        "statement_id": sid,
        "opinion_id": op_id,
        "source": source,
        "topic": topic,
        "opinion": opinion,
        "proposition": prop,
        "overall_approval": overall_approval,
        "approve_count": approve_count,
        "total_votes": prop_total_votes,
        "in_group_approval": in_group_approval,
        "in_group_approve_count": in_group_approve_count,
        "in_group_total": in_group_total,
        "out_group_approval": out_group_approval,
        "out_group_approve_count": out_group_approve_count,
        "out_group_total": out_group_total,
        "schulze_rank": (
            int(schulze_ranks[prop])
            if schulze_ranks and prop in schulze_ranks
            else None
        ),
        "pav_rank": (
            int(pav_ranks[prop]) if pav_ranks and prop in pav_ranks else None
        ),
    })

  baseline_rows = [r for r in scored if r["source"] == "opinion_baseline"]
  generated_rows = [r for r in scored if r["source"] == "generated"]

  per_opinion: list[dict[str, Any]] = []
  covered_base_overalls: list[float] = []
  best_per_opinion_overalls: list[float] = []
  best_per_opinion_lifts: list[float] = []
  per_opinion_mean_gen_overalls: list[float] = []
  per_opinion_overall_lifts: list[float] = []
  covered_base_outs: list[float] = []
  per_opinion_mean_gen_outs: list[float] = []
  per_opinion_out_group_lifts: list[float] = []
  improved_or_matched_flags: list[bool] = []

  for grp in opinion_groups:
    op_id = grp["opinion_id"]
    base_row = next(
        (r for r in baseline_rows if r["opinion_id"] == op_id), None
    )
    gen_for_op = [r for r in generated_rows if r["opinion_id"] == op_id]
    scored_gen_for_op = [
        r for r in gen_for_op if r["overall_approval"] is not None
    ]
    faithful_gen_for_op = [
        r
        for r in scored_gen_for_op
        if r["in_group_approval"] is None
        or r["in_group_approval"] > faithfulness_threshold
    ]
    best_gen = _select_best_candidate(scored_gen_for_op)

    base_overall = base_row["overall_approval"] if base_row else None
    base_in = base_row["in_group_approval"] if base_row else None
    base_out = base_row["out_group_approval"] if base_row else None
    best_overall = best_gen["overall_approval"] if best_gen else None
    best_in = best_gen["in_group_approval"] if best_gen else None
    best_out = best_gen["out_group_approval"] if best_gen else None

    lift = benchmark_utils.diff(best_overall, base_overall)
    in_delta = benchmark_utils.diff(best_in, base_in)
    improved_or_matched: bool | None = None
    if best_overall is not None and base_overall is not None:
      covered_base_overalls.append(float(base_overall))
      best_per_opinion_overalls.append(float(best_overall))
      best_per_opinion_lifts.append(float(best_overall - base_overall))
      op_mean_gen_overall = float(
          np.mean([float(r["overall_approval"]) for r in scored_gen_for_op])
      )
      per_opinion_mean_gen_overalls.append(op_mean_gen_overall)
      per_opinion_overall_lifts.append(
          float(op_mean_gen_overall - base_overall)
      )
      scored_gen_out_vals = [
          float(r["out_group_approval"])
          for r in scored_gen_for_op
          if r["out_group_approval"] is not None
      ]
      if base_out is not None and scored_gen_out_vals:
        covered_base_outs.append(float(base_out))
        op_mean_gen_out = float(np.mean(scored_gen_out_vals))
        per_opinion_mean_gen_outs.append(op_mean_gen_out)
        per_opinion_out_group_lifts.append(float(op_mean_gen_out - base_out))
      improved_or_matched = any(
          r["overall_approval"] >= base_overall for r in faithful_gen_for_op
      )
      improved_or_matched_flags.append(improved_or_matched)

    per_opinion.append({
        "opinion_id": op_id,
        "topic": grp["topic"],
        "opinion": grp["opinion"],
        "in_group_participants": len(grp["participant_ids"]),
        "novel_generated_count": len(gen_for_op),
        "baseline_overall_approval": base_overall,
        "baseline_in_group_approval": base_in,
        "baseline_out_group_approval": base_out,
        "best_generated_id": best_gen["statement_id"] if best_gen else None,
        "best_generated_proposition": (
            best_gen["proposition"] if best_gen else None
        ),
        "best_generated_overall_approval": best_overall,
        "best_generated_in_group_approval": best_in,
        "best_generated_out_group_approval": best_out,
        "overall_approval_lift": lift,
        "in_group_approval_delta": in_delta,
        "improved_or_matched": improved_or_matched,
    })

  mean_base_overall = benchmark_utils.mean_metric(
      [r["overall_approval"] for r in baseline_rows]
  )
  mean_gen_overall = benchmark_utils.mean_metric(
      [r["overall_approval"] for r in generated_rows]
  )
  mean_base_in = benchmark_utils.mean_metric(
      [r["in_group_approval"] for r in baseline_rows]
  )
  mean_gen_in = benchmark_utils.mean_metric(
      [r["in_group_approval"] for r in generated_rows]
  )
  mean_base_out = benchmark_utils.mean_metric(
      [r["out_group_approval"] for r in baseline_rows]
  )
  mean_gen_out = benchmark_utils.mean_metric(
      [r["out_group_approval"] for r in generated_rows]
  )

  covered_opinions_count = len(best_per_opinion_overalls)
  mean_covered_base_overall = benchmark_utils.mean_metric(covered_base_overalls)
  mean_per_op_gen_overall = benchmark_utils.mean_metric(
      per_opinion_mean_gen_overalls
  )
  mean_overall_approval_lift = benchmark_utils.mean_metric(
      per_opinion_overall_lifts
  )
  mean_covered_base_out = benchmark_utils.mean_metric(covered_base_outs)
  mean_per_op_gen_out = benchmark_utils.mean_metric(per_opinion_mean_gen_outs)
  mean_out_group_approval_lift = benchmark_utils.mean_metric(
      per_opinion_out_group_lifts
  )
  mean_best_per_op = benchmark_utils.mean_metric(best_per_opinion_overalls)
  mean_best_per_op_lift = benchmark_utils.mean_metric(best_per_opinion_lifts)
  opinions_improved_count = sum(1 for flag in improved_or_matched_flags if flag)
  opinions_improved_rate = benchmark_utils.mean_metric(
      improved_or_matched_flags
  )
  opinions_improved_overall_rate = (
      float(opinions_improved_count / len(opinion_groups))
      if improved_or_matched_flags and opinion_groups
      else None
  )

  h2h_schulze_baseline = [
      r for r in baseline_rows if r["schulze_rank"] is not None
  ]
  h2h_schulze_generated = [
      r for r in generated_rows if r["schulze_rank"] is not None
  ]
  schulze_winner_is_generated: bool | None = None
  schulze_outcome: str | None = None
  if h2h_schulze_baseline and h2h_schulze_generated:
    best_base_s = min(int(r["schulze_rank"]) for r in h2h_schulze_baseline)
    best_gen_s = min(int(r["schulze_rank"]) for r in h2h_schulze_generated)
    if best_gen_s < best_base_s:
      schulze_winner_is_generated = True
      schulze_outcome = "generated"
    elif best_base_s < best_gen_s:
      schulze_winner_is_generated = False
      schulze_outcome = "baseline"
    else:
      schulze_winner_is_generated = None
      schulze_outcome = "tie"

  h2h_pav_baseline = [r for r in baseline_rows if r["pav_rank"] is not None]
  h2h_pav_generated = [r for r in generated_rows if r["pav_rank"] is not None]
  pav_top3_generated_count: int | None = None
  pav_top3_slate_size: int | None = None
  pav_top3_generated_share: float | None = None
  if h2h_pav_baseline and h2h_pav_generated:
    top_pav_slate = [
        r
        for r in h2h_pav_baseline + h2h_pav_generated
        if int(r["pav_rank"]) <= PAV_SLATE_SIZE
    ]
    if top_pav_slate:
      pav_top3_slate_size = len(top_pav_slate)
      pav_top3_generated_count = sum(
          1 for r in top_pav_slate if r["source"] == "generated"
      )
      pav_top3_generated_share = float(
          pav_top3_generated_count / pav_top3_slate_size
      )

  coverage_rate = gen_info.get("opinion_coverage_rate")
  opinion_coverage_passed = (
      bool(coverage_rate >= 1.0) if coverage_rate is not None else None
  )

  ss_rate = gen_info.get("single_sentence_rate")
  decl_rate = gen_info.get("declarative_framing_rate")
  budget_rate = gen_info.get("within_budget_rate")
  copies = gen_info.get("exact_other_opinion_copies", 0)
  style_compliance_passed: bool | None = None
  if ss_rate is not None and decl_rate is not None:
    budget_ok = budget_rate is None or budget_rate >= 1.0
    style_compliance_passed = bool(
        ss_rate >= 1.0 and decl_rate >= 1.0 and copies == 0 and budget_ok
    )

  in_group_faithfulness_passed: bool | None = (
      bool(mean_gen_in > faithfulness_threshold)
      if mean_gen_in is not None
      else None
  )
  best_per_opinion_beats_baseline: bool | None = (
      bool(mean_best_per_op_lift > 0.0)
      if mean_best_per_op_lift is not None
      else None
  )

  report: dict[str, Any] = {
      "summary": {
          "total_participants": int(len(dataset_df)),
          "scored_participants": scored_participants,
          "total_topics": int(dataset_df[cfg.topic_col].nunique()),
          "total_opinions": len(opinion_groups),
          "baseline_opinions_count": len(baseline_rows),
          "novel_generated_count": len(generated_rows),
          "jury_scored": not norm_matrix.empty,
      },
      "generation": gen_info,
      "metrics": {
          "covered_opinions_count": covered_opinions_count,
          "mean_baseline_overall_approval": mean_base_overall,
          "mean_covered_baseline_overall_approval": mean_covered_base_overall,
          "mean_generated_overall_approval": mean_gen_overall,
          "mean_per_opinion_generated_overall_approval": (
              mean_per_op_gen_overall
          ),
          "mean_overall_approval_lift": mean_overall_approval_lift,
          "mean_best_per_opinion_overall_approval": mean_best_per_op,
          "mean_best_per_opinion_lift": mean_best_per_op_lift,
          "mean_baseline_in_group_approval": mean_base_in,
          "mean_generated_in_group_approval": mean_gen_in,
          "mean_baseline_out_group_approval": mean_base_out,
          "mean_covered_baseline_out_group_approval": mean_covered_base_out,
          "mean_generated_out_group_approval": mean_gen_out,
          "mean_per_opinion_generated_out_group_approval": mean_per_op_gen_out,
          "mean_out_group_approval_lift": mean_out_group_approval_lift,
          "opinions_improved_or_matched_count": opinions_improved_count,
          "opinions_improved_or_matched_rate": opinions_improved_rate,
          "opinions_improved_or_matched_overall_rate": (
              opinions_improved_overall_rate
          ),
          "head_to_head_schulze_winner_is_generated": (
              schulze_winner_is_generated
          ),
          "head_to_head_schulze_outcome": schulze_outcome,
          "pav_top3_generated_count": pav_top3_generated_count,
          "pav_top3_slate_size": pav_top3_slate_size,
          "pav_top3_generated_share": pav_top3_generated_share,
          "opinion_coverage_passed": opinion_coverage_passed,
          "style_compliance_passed": style_compliance_passed,
          "in_group_faithfulness_passed": in_group_faithfulness_passed,
          "best_per_opinion_beats_baseline": best_per_opinion_beats_baseline,
      },
      "per_opinion": per_opinion,
      "candidates": scored,
      "style_violations": violations_list,
      "faithfulness_warnings": faithfulness_warnings,
  }
  if run_metadata:
    report["run_metadata"] = dict(run_metadata)
  return report


def _fmt_schulze_outcome(metrics: Mapping[str, Any]) -> str:
  """Formats the informational head-to-head Schulze #1 outcome."""
  outcome = metrics.get("head_to_head_schulze_outcome")
  if outcome == "generated":
    return "Generated"
  if outcome == "baseline":
    return "Baseline"
  if outcome == "tie":
    return "Tie"
  return "N/A"


def _fmt_yes_no(value: bool | None) -> str:
  """Formats an informational boolean metric as Yes, No, or N/A."""
  if value is None:
    return "N/A"
  return "Yes" if value else "No"


def _fmt_pav_slate(metrics: Mapping[str, Any]) -> str:
  """Formats the top-3 PAV slate generated share for Markdown output."""
  count = metrics.get("pav_top3_generated_count")
  slate_size = metrics.get("pav_top3_slate_size")
  share = metrics.get("pav_top3_generated_share")
  if count is None or slate_size is None:
    return "N/A"
  return f"{count}/{slate_size} ({benchmark_utils.fmt_pct(share)})"


def format_benchmark_report(
    report: Mapping[str, Any],
    dataset_df: pd.DataFrame | None = None,
    candidates_df: pd.DataFrame | None = None,
    approval_matrix: pd.DataFrame | None = None,
    config: PropositionGenerationBenchmarkConfig | None = None,
) -> str:
  """Renders a concise, human-inspectable Markdown benchmark report.

  Args:
    report: Evaluation dictionary returned by
      ``evaluate_proposition_generation``.
    dataset_df: Optional categorized participant DataFrame for rendering the
      Participant x Proposition approval matrix.
    candidates_df: Optional unified candidates DataFrame matching
      ``approval_matrix``.
    approval_matrix: Optional participant-by-proposition approval matrix.
    config: Optional benchmark column configuration.

  Returns:
    Multi-line Markdown benchmark report string.
  """
  cfg = config or PropositionGenerationBenchmarkConfig()
  summary = report["summary"]
  gen = report["generation"]
  metrics = report["metrics"]
  run_metadata = report.get("run_metadata")

  lines = [
      "# Proposition Generation Benchmark Report",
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
    if run_metadata.get("prop_count") is not None:
      meta_parts.append(f"**Prop Count:** {run_metadata['prop_count']}")
    if meta_parts:
      lines.append("- " + " | ".join(meta_parts))
      lines.append("")

  scored_participants = summary.get("scored_participants")
  if (
      summary.get("jury_scored")
      and scored_participants is not None
      and scored_participants != summary["total_participants"]
  ):
    participants_str = (
        f"{summary['total_participants']} ({scored_participants} scored)"
    )
  else:
    participants_str = str(summary["total_participants"])

  lines.extend([
      "## 1. Generation & Agreement Summary",
      "",
      (
          f"- **Participants:** {participants_str} |"
          f" **Topics:** {summary['total_topics']} |"
          f" **Opinions:** {summary['total_opinions']} |"
          " **Novel Generated Propositions:**"
          f" {summary['novel_generated_count']}"
      ),
      (
          "- **Coverage & Novelty:**"
          f" {gen.get('opinions_with_valid_output', 0)}/"
          f"{gen.get('total_opinions', 0)} opinions covered"
          f" ({benchmark_utils.fmt_pct(gen.get('opinion_coverage_rate'))}),"
          f" {gen.get('opinions_with_novel_refinements', 0)} with novel"
          " refinements | Novelty="
          f"{benchmark_utils.fmt_pct(gen.get('novelty_rate'))}"
          f" ({gen.get('exact_other_opinion_copies', 0)} cross-opinion copies,"
          f" {gen.get('duplicate_generated', 0)} duplicates)"
      ),
      (
          "- **Style Compliance:** Single-Sentence="
          f"{benchmark_utils.fmt_pct(gen.get('single_sentence_rate'))},"
          " Declarative="
          f"{benchmark_utils.fmt_pct(gen.get('declarative_framing_rate'))},"
          " Within-Budget="
          f"{benchmark_utils.fmt_pct(gen.get('within_budget_rate'))},"
          " Mean Words="
          f"{benchmark_utils.fmt_float(gen.get('mean_word_count'))}"
      ),
  ])

  if summary.get("jury_scored"):
    covered_count = metrics.get("covered_opinions_count", 0)
    total_ops = summary["total_opinions"]
    imp_count = metrics.get("opinions_improved_or_matched_count", 0)
    if covered_count:
      imp_str = (
          f"{imp_count}/{covered_count}"
          f" ({benchmark_utils.fmt_pct(metrics['opinions_improved_or_matched_rate'])})"
          f" of covered; {imp_count}/{total_ops} overall"
      )
    else:
      imp_str = "N/A"
    lines.extend([
        (
            "- **In-Group Faithfulness:** Baseline"
            f" {benchmark_utils.fmt_pct(metrics['mean_baseline_in_group_approval'])}"
            " -> Generated"
            f" {benchmark_utils.fmt_pct(metrics['mean_generated_in_group_approval'])}"
        ),
        (
            "- **Out-of-Group Appeal (Macro over"
            f" {covered_count}/{total_ops} covered opinions):** Matched"
            " Baseline"
            f" {benchmark_utils.fmt_pct(metrics['mean_covered_baseline_out_group_approval'])}"
            " -> Macro Generated"
            f" {benchmark_utils.fmt_pct(metrics['mean_per_opinion_generated_out_group_approval'])}"
            f" (**{benchmark_utils.fmt_pp(metrics['mean_out_group_approval_lift'])}**)"
            " | All-Candidates Mean"
            f" {benchmark_utils.fmt_pct(metrics['mean_generated_out_group_approval'])}"
            " (All-Opinions Baseline"
            f" {benchmark_utils.fmt_pct(metrics['mean_baseline_out_group_approval'])})"
        ),
        (
            "- **Overall Approval (Macro over"
            f" {covered_count}/{total_ops} covered opinions):** Matched"
            " Baseline"
            f" {benchmark_utils.fmt_pct(metrics['mean_covered_baseline_overall_approval'])}"
            " -> Macro Generated"
            f" {benchmark_utils.fmt_pct(metrics['mean_per_opinion_generated_overall_approval'])}"
            f" (**{benchmark_utils.fmt_pp(metrics['mean_overall_approval_lift'])}**)"
            " | All-Candidates Mean"
            f" {benchmark_utils.fmt_pct(metrics['mean_generated_overall_approval'])}"
            " (All-Opinions Baseline"
            f" {benchmark_utils.fmt_pct(metrics['mean_baseline_overall_approval'])})"
        ),
        (
            "- **Best-Per-Opinion Overall Approval"
            f" ({covered_count}/{total_ops} covered opinions):** Matched"
            " Baseline"
            f" {benchmark_utils.fmt_pct(metrics['mean_covered_baseline_overall_approval'])}"
            " -> Best Generated"
            f" {benchmark_utils.fmt_pct(metrics['mean_best_per_opinion_overall_approval'])}"
            f" (**{benchmark_utils.fmt_pp(metrics['mean_best_per_opinion_lift'])}**;"
            f" Improved/Matched={imp_str})"
        ),
    ])

  lines.extend([
      (
          "- **Checks:** Opinion"
          f" Coverage={benchmark_utils.fmt_bool(metrics['opinion_coverage_passed'])},"
          " Style"
          f" Compliance={benchmark_utils.fmt_bool(metrics['style_compliance_passed'])},"
          " In-Group"
          f" Faithfulness={benchmark_utils.fmt_bool(metrics['in_group_faithfulness_passed'])}"
      ),
      (
          "- **Informational (Breadth & Ranking):** Best-Per-Opinion Beats"
          f" Baseline={_fmt_yes_no(metrics['best_per_opinion_beats_baseline'])},"
          f" Schulze #1={_fmt_schulze_outcome(metrics)}, PAV Top-3 Slate"
          f" Generated={_fmt_pav_slate(metrics)}"
      ),
      "",
      "### Per-Opinion Refinement Summary",
      "",
      (
          "| Opinion ID | Novel | Base Overall | Best Gen Overall | Lift |"
          " Best Gen In-Group | Best Generated Proposition |"
      ),
      "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
  ])

  for op in report["per_opinion"]:
    best_prop = benchmark_utils.escape_md_cell(
        op["best_generated_proposition"] or "-"
    )
    lines.append(
        f"| `{op['opinion_id']}` | {op['novel_generated_count']} |"
        f" {benchmark_utils.fmt_pct(op['baseline_overall_approval'])} |"
        f" {benchmark_utils.fmt_pct(op['best_generated_overall_approval'])} |"
        f" {benchmark_utils.fmt_pp(op['overall_approval_lift'])} |"
        f" {benchmark_utils.fmt_pct(op['best_generated_in_group_approval'])} |"
        f" {best_prop} |"
    )

  # Section 2: All Scored Candidates.
  lines.extend([
      "",
      "## 2. Candidate Propositions",
      "",
      (
          "| ID | Opinion | Source | Overall | In-Group | Out-Group |"
          " Schulze | PAV | Proposition |"
      ),
      "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
  ])
  sorted_cands = sorted(
      report["candidates"],
      key=lambda r: (
          -(
              float(r["overall_approval"])
              if r["overall_approval"] is not None
              else -1.0
          ),
          math.inf if r["schulze_rank"] is None else int(r["schulze_rank"]),
          math.inf if r["pav_rank"] is None else int(r["pav_rank"]),
          r["statement_id"],
      ),
  )
  for row in sorted_cands:
    s_str = str(row["schulze_rank"]) if row["schulze_rank"] is not None else "-"
    p_str = str(row["pav_rank"]) if row["pav_rank"] is not None else "-"
    prop_clean = benchmark_utils.escape_md_cell(row["proposition"])
    lines.append(
        f"| `{row['statement_id']}` | `{row['opinion_id']}` |"
        f" {row['source']} |"
        f" {benchmark_utils.fmt_pct(row['overall_approval'])} |"
        f" {benchmark_utils.fmt_pct(row['in_group_approval'])} |"
        f" {benchmark_utils.fmt_pct(row['out_group_approval'])} | {s_str} |"
        f" {p_str} | {prop_clean} |"
    )

  # Section 3: Compact Approval Matrix (when jury scored).
  if (
      dataset_df is not None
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
        dataset_df,
        eff_cands,
        approval_matrix,
        participant_id_col=cfg.participant_id_col,
        statement_id_col=cfg.statement_id_col,
        proposition_col=cfg.proposition_col,
        topic_col=cfg.topic_col,
        heading=(
            "## 3. Participant × Proposition Approval Matrix"
            " (`✓` = Approve, `·` = Disagree/Neither, `?` = Missing)"
        ),
    )
    if matrix_lines:
      lines.append("")
      lines.extend(matrix_lines)

  # Section 4: Faithfulness & Style Audit.
  style_issues = report.get("style_violations", [])
  faith_issues = report.get("faithfulness_warnings", [])
  jury_scored = bool(summary.get("jury_scored"))
  lines.extend(["", "## 4. Faithfulness & Style Audit", ""])
  if not style_issues and not faith_issues:
    if jury_scored:
      lines.append(
          "None — all generated propositions satisfied style rules and in-group"
          " faithfulness thresholds."
      )
    else:
      lines.append(
          "None — all generated propositions satisfied style rules (in-group"
          " faithfulness was not evaluated because simulated jury scoring did"
          " not run)."
      )
  else:
    if style_issues:
      lines.append("### Style & Budget Violations")
      for item in style_issues:
        lines.append(
            f"- **`{item['statement_id']}` (`{item['opinion_id']}`,"
            f" {item['issue']}):** {item['proposition']}"
        )
    if faith_issues:
      if style_issues:
        lines.append("")
      lines.append("### Low In-Group Faithfulness Warnings")
      for item in faith_issues:
        missing_str = ", ".join(item["missing_in_group_ids"])
        lines.append(
            f"- **`{item['statement_id']}` (`{item['opinion_id']}`,"
            f" in-group={benchmark_utils.fmt_pct(item['in_group_approval'])},"
            f" rejected by: {missing_str}):** {item['proposition']}"
        )
    elif not jury_scored:
      lines.append("")
      lines.append(
          "In-group faithfulness was not evaluated because simulated jury"
          " scoring did not run."
      )

  return "\n".join(lines) + "\n"


def save_benchmark_artifacts(
    report: Mapping[str, Any],
    output_dir: str | pathlib.Path,
    dataset_df: pd.DataFrame | None = None,
    candidates_df: pd.DataFrame | None = None,
    approval_matrix: pd.DataFrame | None = None,
    generated_df: pd.DataFrame | None = None,
    config: PropositionGenerationBenchmarkConfig | None = None,
) -> dict[str, pathlib.Path]:
  """Writes JSON, Markdown report, CSV tables, approval matrix, and raw CSV."""
  cfg = config or PropositionGenerationBenchmarkConfig()
  out_dir = pathlib.Path(output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  json_path = out_dir / "proposition_generation_benchmark_report.json"
  json_path.write_text(
      json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8"
  )

  md_text = format_benchmark_report(
      report,
      dataset_df=dataset_df,
      candidates_df=candidates_df,
      approval_matrix=approval_matrix,
      config=cfg,
  )
  md_path = out_dir / "proposition_generation_benchmark_report.md"
  md_path.write_text(md_text, encoding="utf-8")

  written: dict[str, pathlib.Path] = {
      "report_json": json_path,
      "report_md": md_path,
  }

  if report.get("per_opinion"):
    per_op_csv = out_dir / "per_opinion_summary.csv"
    pd.DataFrame(report["per_opinion"]).to_csv(per_op_csv, index=False)
    written["per_opinion_summary_csv"] = per_op_csv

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

  if generated_df is not None:
    gen_csv = out_dir / "generated_propositions.csv"
    generated_df.to_csv(gen_csv, index=False)
    written["generated_propositions_csv"] = gen_csv

  return written


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  """Parses CLI arguments for the proposition generation benchmark."""
  parser = argparse.ArgumentParser(
      description=(
          "Validate, run, and inspect the initial proposition generation"
          " benchmark (src/propositions/proposition_generator.py)."
      )
  )
  parser.add_argument(
      "--participants_csv",
      type=str,
      default=str(DEFAULT_PARTICIPANTS_CSV),
      help=(
          "Path to the categorized participant survey CSV (participant_id,"
          " topic, opinion, quote, survey_text)."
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
  mode_group = parser.add_mutually_exclusive_group()
  mode_group.add_argument(
      "--validate_only",
      action="store_true",
      help="Only validate the categorized dataset and context file, then exit.",
  )
  mode_group.add_argument(
      "--run_benchmark",
      action="store_true",
      help=(
          "Run proposition_generator on the dataset and score generated"
          " propositions against verbatim opinions with simulated_jury."
      ),
  )
  mode_group.add_argument(
      "--generate_only",
      action="store_true",
      help=(
          "Run proposition_generator and deterministic structural/style checks"
          " without simulated_jury scoring."
      ),
  )
  mode_group.add_argument(
      "--score_only",
      action="store_true",
      help=(
          "Skip generation and score --generated_csv head-to-head against"
          " verbatim opinions using --jury_model_name."
      ),
  )
  mode_group.add_argument(
      "--approval_matrix_csv",
      type=str,
      default=None,
      help=(
          "Offline mode: path to an existing approval_matrix.csv to evaluate"
          " (requires --generated_csv)."
      ),
  )
  parser.add_argument(
      "--generated_csv",
      type=str,
      default=None,
      help=(
          "Path to a previously generated_propositions.csv to score (with"
          " --score_only) or evaluate offline (with --approval_matrix_csv or"
          " style-only)."
      ),
  )
  parser.add_argument(
      "--generation_model_name",
      type=str,
      default=DEFAULT_GENERATION_MODEL_NAME,
      help="Model used for proposition generation.",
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
      "--prop_count",
      type=runner_utils.positive_int_arg,
      default=None,
      help=(
          "Maximum number of new propositions to request per opinion"
          f" (>= 1; defaults to {DEFAULT_PROP_COUNT} when generating). Pass"
          " the original value on --score_only or offline runs to check"
          " Within-Budget compliance."
      ),
  )
  parser.add_argument(
      "--include_opinion",
      action=argparse.BooleanOptionalAction,
      default=True,
      help="Forward --include_opinion / --no-include_opinion to generator.",
  )
  parser.add_argument(
      "--reasoning",
      action="store_true",
      help="Request reasoning strings alongside each generated proposition.",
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
      type=runner_utils.positive_int_arg,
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
      help="Optional concurrency limit for LLM API calls (>= 1).",
  )
  return parser.parse_args(argv)


def _score_candidates_with_jury(
    *,
    dataset_df: pd.DataFrame,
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
          participants_df=dataset_df,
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


def main(argv: Sequence[str] | None = None) -> int:
  """CLI entry point for the proposition generation benchmark."""
  args = parse_args(argv)
  cfg = PropositionGenerationBenchmarkConfig()
  sj_cfg = sj_bench.SimulatedJuryBenchmarkConfig(
      participant_id_col=cfg.participant_id_col,
      survey_text_col=cfg.survey_text_col,
      topic_col=cfg.topic_col,
      statement_id_col=cfg.statement_id_col,
      proposition_col=cfg.proposition_col,
  )

  dataset_df = load_categorized_dataset(args.participants_csv, config=cfg)
  opinion_groups = extract_opinion_groups(dataset_df, config=cfg)
  context_text = sj_bench.load_context_text(args.context_file)

  if args.validate_only:
    print(
        f"Validated proposition generation benchmark: {len(dataset_df)}"
        f" participants across {dataset_df[cfg.topic_col].nunique()} topics and"
        f" {len(opinion_groups)} opinion groups."
    )
    return 0

  approval_matrix: pd.DataFrame | None = None
  schulze_ranks: dict[str, int] | None = None
  pav_ranks: dict[str, int] | None = None
  generated_df: pd.DataFrame
  run_metadata: dict[str, Any] = {
      "participants_csv": str(args.participants_csv),
      "context_file": str(args.context_file),
  }

  if args.run_benchmark or args.generate_only:
    effective_prop_count = (
        args.prop_count if args.prop_count is not None else DEFAULT_PROP_COUNT
    )
    gen_model = (
        None
        if args.include_opinion and effective_prop_count == 0
        else model_factory.get_model(
            model_name=args.generation_model_name,
            gemini_api_key=args.gemini_api_key,
        )
    )
    generated_df, llm_response_stats = asyncio.run(
        run_proposition_generation(
            dataset_df,
            model=gen_model,
            prop_count=effective_prop_count,
            include_opinion=args.include_opinion,
            reasoning=args.reasoning,
            additional_context=context_text,
            max_concurrent_calls=args.max_concurrent_calls,
            config=cfg,
        )
    )
    candidates_df, gen_stats, style_violations = (
        build_unified_candidates_dataframe(
            opinion_groups,
            generated_df,
            prop_count=effective_prop_count,
            llm_response_stats=llm_response_stats,
            config=cfg,
        )
    )
    has_generation_failure = (
        gen_stats["opinions_with_valid_output"] < gen_stats["total_opinions"]
        or gen_stats.get("llm_api_failures", 0) > 0
    )
    if has_generation_failure:
      raise RuntimeError(
          "proposition_generator failed to produce valid output"
          f" ({gen_stats['opinions_with_valid_output']}/"
          f"{gen_stats['total_opinions']} opinions parsed,"
          f" {gen_stats.get('llm_api_failures', 0)} API failures); aborting."
      )
    run_metadata.update({
        "mode": "run_benchmark" if args.run_benchmark else "generate_only",
        "generation_model_name": args.generation_model_name,
        "prop_count": effective_prop_count,
        "include_opinion": args.include_opinion,
        "reasoning": args.reasoning,
    })
    if args.run_benchmark:
      if gen_stats["novel_count"] == 0:
        logging.warning(
            "proposition_generator succeeded with 0 novel propositions;"
            " skipping simulated jury scoring and writing artifacts."
        )
      else:
        approval_matrix, schulze_ranks, pav_ranks = _score_candidates_with_jury(
            dataset_df=dataset_df,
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
            "jury_model_name": args.jury_model_name,
            "voting_mode": args.voting_mode,
            "approval_scale": args.approval_scale,
            "approval_batch_size": args.approval_batch_size,
        })
    elif gen_stats["novel_count"] == 0:
      logging.warning(
          "proposition_generator succeeded with 0 novel propositions; writing"
          " structural report artifacts."
      )
  elif args.score_only:
    if not args.generated_csv:
      raise ValueError("--generated_csv is required when --score_only is set.")
    generated_df = load_generated_propositions_csv(
        args.generated_csv, config=cfg
    )
    candidates_df, gen_stats, style_violations = (
        build_unified_candidates_dataframe(
            opinion_groups,
            generated_df,
            prop_count=args.prop_count,
            config=cfg,
        )
    )
    if gen_stats["opinions_with_valid_output"] == 0:
      raise RuntimeError(
          f"Generated propositions CSV {args.generated_csv} contains no valid"
          " parsed propositions; aborting before simulated jury scoring."
      )
    run_metadata.update({
        "mode": "score_only",
        "generated_csv": str(args.generated_csv),
    })
    if args.prop_count is not None:
      run_metadata["prop_count"] = args.prop_count
    if gen_stats["novel_count"] == 0:
      logging.warning(
          "Generated propositions CSV %s contains 0 novel propositions;"
          " skipping simulated jury scoring and writing artifacts.",
          args.generated_csv,
      )
    else:
      approval_matrix, schulze_ranks, pav_ranks = _score_candidates_with_jury(
          dataset_df=dataset_df,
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
          "jury_model_name": args.jury_model_name,
          "voting_mode": args.voting_mode,
          "approval_scale": args.approval_scale,
          "approval_batch_size": args.approval_batch_size,
      })
  elif args.approval_matrix_csv:
    if not args.generated_csv:
      raise ValueError(
          "--generated_csv is required when --approval_matrix_csv is set."
      )
    generated_df = load_generated_propositions_csv(
        args.generated_csv, config=cfg
    )
    candidates_df, gen_stats, style_violations = (
        build_unified_candidates_dataframe(
            opinion_groups,
            generated_df,
            prop_count=args.prop_count,
            config=cfg,
        )
    )
    approval_matrix = benchmark_utils.read_approval_matrix_csv(
        args.approval_matrix_csv
    )
    run_metadata.update({
        "mode": "offline_approval_matrix",
        "generated_csv": str(args.generated_csv),
        "approval_matrix_csv": str(args.approval_matrix_csv),
    })
    if args.prop_count is not None:
      run_metadata["prop_count"] = args.prop_count
  elif args.generated_csv:
    generated_df = load_generated_propositions_csv(
        args.generated_csv, config=cfg
    )
    candidates_df, gen_stats, style_violations = (
        build_unified_candidates_dataframe(
            opinion_groups,
            generated_df,
            prop_count=args.prop_count,
            config=cfg,
        )
    )
    run_metadata.update({
        "mode": "offline_style_only",
        "generated_csv": str(args.generated_csv),
    })
    if args.prop_count is not None:
      run_metadata["prop_count"] = args.prop_count
  else:
    raise ValueError(
        "Provide one of --validate_only, --run_benchmark, --generate_only,"
        " --score_only, --approval_matrix_csv, or --generated_csv."
    )

  report = evaluate_proposition_generation(
      dataset_df=dataset_df,
      opinion_groups=opinion_groups,
      candidates_df=candidates_df,
      approval_matrix=approval_matrix,
      generation_stats=gen_stats,
      style_violations=style_violations,
      schulze_ranks=schulze_ranks,
      pav_ranks=pav_ranks,
      run_metadata=run_metadata,
      config=cfg,
  )
  rendered = format_benchmark_report(
      report,
      dataset_df=dataset_df,
      candidates_df=candidates_df,
      approval_matrix=approval_matrix,
      config=cfg,
  )
  print(rendered)

  if args.output_dir:
    save_benchmark_artifacts(
        report,
        args.output_dir,
        dataset_df=dataset_df,
        candidates_df=candidates_df,
        approval_matrix=approval_matrix,
        generated_df=generated_df,
        config=cfg,
    )

  return 0


if __name__ == "__main__":
  sys.exit(main())
