"""
Library for running simulated juries.
"""

import functools
import itertools
import json
import logging
import math
import os
import random
import re
import time
from enum import Enum
from typing import Any, List

from google.genai import types as genai_types
import numpy as np
import pandas as pd

from src import participation
from src.models import base_model
from src.models import decision
from src.models import genai_model
from src.models import systemone

# Votes within ApprovalScale options that are considered "positive" approvals.
POSITIVE_APPROVAL_VOTES = frozenset([
    "Agree",
    "Strongly Agree",
    "Somewhat Agree",
])

# The shorthand labels for the options (A-Z, a-z)
STATEMENT_MAPPING_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

# The maximum number of statements that can be ranked by the LLM
MAX_STATEMENTS_FOR_RANKING = len(STATEMENT_MAPPING_CHARS)


class VotingMode(Enum):
  RANK = 1
  APPROVAL = 2


class ApprovalScale(Enum):
  AGREE_DISAGREE = "agree_disagree"
  AGREE_DISAGREE_NEITHER = "agree_disagree_neither"
  LIKERT_5 = "likert_5"
  LIKERT_5_SOMEWHAT = "likert_5_somewhat"
  LIKERT_4 = "likert_4"
  LIKERT_4_SOMEWHAT = "likert_4_somewhat"

  @classmethod
  def get_options(cls, scale: "ApprovalScale") -> list[str]:
    """Returns the allowed vote labels for the given approval scale."""
    return _APPROVAL_SCALE_OPTIONS[scale]

  @classmethod
  def values(cls) -> list[str]:
    """Returns all valid approval scale identifiers for CLI/config selection."""
    return [scale.value for scale in cls]

  @classmethod
  def default_value(cls) -> str:
    """Returns the canonical default approval scale identifier."""
    return DEFAULT_APPROVAL_SCALE.value


_APPROVAL_SCALE_OPTIONS: dict[ApprovalScale, list[str]] = {
    ApprovalScale.AGREE_DISAGREE: ["Agree", "Disagree"],
    ApprovalScale.AGREE_DISAGREE_NEITHER: [
        "Agree",
        "Disagree",
        "Neither Agree nor Disagree",
    ],
    ApprovalScale.LIKERT_5: [
        "Strongly Agree",
        "Agree",
        "Neither Agree nor Disagree",
        "Disagree",
        "Strongly Disagree",
    ],
    ApprovalScale.LIKERT_5_SOMEWHAT: [
        "Strongly Agree",
        "Somewhat Agree",
        "Neither Agree nor Disagree",
        "Somewhat Disagree",
        "Strongly Disagree",
    ],
    ApprovalScale.LIKERT_4: [
        "Strongly Agree",
        "Agree",
        "Disagree",
        "Strongly Disagree",
    ],
    ApprovalScale.LIKERT_4_SOMEWHAT: [
        "Strongly Agree",
        "Somewhat Agree",
        "Somewhat Disagree",
        "Strongly Disagree",
    ],
}


# Canonical approval scale matching the participant deliberation interface.
DEFAULT_APPROVAL_SCALE = ApprovalScale.AGREE_DISAGREE_NEITHER

# Normalized lowercase strings accepted as positive approval votes.
POSITIVE_APPROVAL_STRINGS: frozenset[str] = frozenset(
    {"true", "1", "1.0", "+1", "yes"}
    | {vote.strip().lower() for vote in POSITIVE_APPROVAL_VOTES}
)

_ALL_SCALE_OPTIONS: frozenset[str] = frozenset(
    option.strip().lower()
    for options in _APPROVAL_SCALE_OPTIONS.values()
    for option in options
)

# Normalized lowercase strings accepted as non-approval votes.
NEGATIVE_APPROVAL_STRINGS: frozenset[str] = frozenset(
    {"false", "0", "0.0", "-1", "no", "neither", "neutral", "none", "n/a"}
    | (_ALL_SCALE_OPTIONS - POSITIVE_APPROVAL_STRINGS)
)


def _is_missing_vote(value: Any) -> bool:
  """Returns True if `value` is None, NaN, or pandas NA."""
  if value is None:
    return True
  if isinstance(value, (float, np.floating)):
    return math.isnan(float(value))
  try:
    result = pd.isna(value)
    return bool(result) if isinstance(result, (bool, np.bool_)) else False
  except (TypeError, ValueError):
    return False


def parse_approval_vote(value: Any) -> tuple[bool | None, str | None]:
  """Parses a raw, numeric, or boolean approval vote into a boolean.

  Args:
    value: Raw vote cell (bool, int/float, `ApprovalScale` label string, or
      missing value).

  Returns:
    Tuple `(approved, kind)` where `approved` is `True` for approval, `False`
    for non-approval, or `None` when missing/unrecognized; `kind` is `None` for
    recognized values, `"missing"` for None/NaN/pd.NA/blank, or `"unexpected"`
    for unrecognized non-numeric strings.
  """
  if isinstance(value, (bool, np.bool_)):
    return bool(value), None
  if _is_missing_vote(value):
    return None, "missing"
  if isinstance(value, (int, float, np.integer, np.floating)):
    return float(value) > 0.0, None
  text = str(value).strip().lower()
  if not text:
    return None, "missing"
  if text in POSITIVE_APPROVAL_STRINGS:
    return True, None
  if text in NEGATIVE_APPROVAL_STRINGS:
    return False, None
  try:
    numeric = float(text)
  except ValueError:
    return None, "unexpected"
  if math.isnan(numeric):
    return None, "missing"
  return numeric > 0.0, None


def binarize_approval_matrix(
    approval_matrix: pd.DataFrame,
    *,
    warn: bool = True,
) -> pd.DataFrame:
  """Converts a raw or legacy approval matrix into float 1.0 / 0.0 / NaN.

  Preserves index, column order (including duplicate columns), and missing
  entries (as NaN). Recognizes raw `ApprovalScale` label strings as well as
  legacy booleans and numeric encodings (positive -> 1.0, non-positive -> 0.0).
  Unrecognized non-numeric strings become NaN and trigger a single summary
  warning when `warn` is True.

  Args:
    approval_matrix: Participant-by-proposition approval DataFrame.
    warn: If True, logs a summary warning for unrecognized cell values.

  Returns:
    Float DataFrame with 1.0 (approved), 0.0 (not approved), and NaN (missing or
    unrecognized).
  """
  if approval_matrix.empty:
    return approval_matrix.copy()

  unexpected_cells = 0
  unexpected_samples: list[Any] = []
  seen_unexpected: set[str] = set()
  columns_data: list[pd.Series] = []
  for col_idx in range(approval_matrix.shape[1]):
    col_series = approval_matrix.iloc[:, col_idx]
    values: list[float] = []
    for raw_val in col_series:
      parsed, kind = parse_approval_vote(raw_val)
      if parsed is None:
        if kind == "unexpected":
          unexpected_cells += 1
          sample_key = repr(raw_val)
          if sample_key not in seen_unexpected and len(unexpected_samples) < 5:
            seen_unexpected.add(sample_key)
            unexpected_samples.append(raw_val)
        values.append(math.nan)
      else:
        values.append(1.0 if parsed else 0.0)
    columns_data.append(
        pd.Series(values, index=approval_matrix.index, dtype=float)
    )

  if warn and unexpected_cells:
    logging.warning(
        "Approval matrix contained %d unexpected vote value(s) (samples: %r);"
        " treating as NaN.",
        unexpected_cells,
        unexpected_samples,
    )

  result = pd.concat(columns_data, axis=1)
  result.columns = approval_matrix.columns
  return result


def _resolve_approval_scale(
    approval_scale: ApprovalScale | None,
) -> ApprovalScale:
  """Returns the provided approval scale or the canonical default if None."""
  return DEFAULT_APPROVAL_SCALE if approval_scale is None else approval_scale


def _compute_stats_summary(
    llm_response_df: pd.DataFrame,
    llm_response_stats_df: pd.DataFrame,
    jobs: List[genai_model.Job],
    duration_seconds: float,
    voting_mode: VotingMode,
    topic_name: str = "",
    opinion_name: str = "",
) -> dict:
  """Computes a summary of statistics from a simulated jury run."""
  total_jobs = len(jobs)
  if llm_response_stats_df.empty and total_jobs == 0:
    return {}

  n_complete_fails = int(llm_response_stats_df["is_complete_failure"].sum())
  percent_complete_fails = (
      (n_complete_fails / total_jobs) * 100 if total_jobs > 0 else 0
  )
  n_at_least_one_fail = llm_response_stats_df[
      llm_response_stats_df["non_quota_failures"] > 0
  ].shape[0]
  total_non_quota_fails = llm_response_stats_df["non_quota_failures"].sum()
  average_fails = total_non_quota_fails / total_jobs if total_jobs > 0 else 0
  avg_time_per_job = duration_seconds / total_jobs if total_jobs > 0 else 0
  prompt_char_counts = [job.get("prompt_char_count", 0) for job in jobs if job]
  total_prompt_char_count = sum(prompt_char_counts)

  # Sum up token counts from the main results DataFrame, handling cases where the
  # DataFrame is empty or columns are missing.
  total_tokens_used = int(
      llm_response_df["total_token_used"].sum()
      if "total_token_used" in llm_response_df
      else 0
  )
  total_prompt_tokens = int(
      llm_response_df["prompt_token_count"].sum()
      if "prompt_token_count" in llm_response_df
      else 0
  )
  total_candidates_tokens = int(
      llm_response_df["candidates_token_count"].sum()
      if "candidates_token_count" in llm_response_df
      else 0
  )
  total_tool_use_prompt_tokens = int(
      llm_response_df["tool_use_prompt_token_count"].sum()
      if "tool_use_prompt_token_count" in llm_response_df
      else 0
  )
  total_thoughts_tokens = int(
      llm_response_df["thoughts_token_count"].sum()
      if "thoughts_token_count" in llm_response_df
      else 0
  )

  return {
      "jury_type": voting_mode.name.lower(),
      "topic": topic_name if topic_name else "Nuanced",
      "opinion": opinion_name if opinion_name else None,
      "total_jobs": total_jobs,
      "n_complete_fails": n_complete_fails,
      "percent_complete_fails": percent_complete_fails,
      "n_at_least_one_fail": n_at_least_one_fail,
      "average_fails": average_fails,
      "total_duration_seconds": duration_seconds,
      "avg_time_per_job_seconds": avg_time_per_job,
      "total_prompt_char_count": total_prompt_char_count,
      "total_tokens_used": total_tokens_used,
      "total_prompt_tokens": total_prompt_tokens,
      "total_candidates_tokens": total_candidates_tokens,
      "total_tool_use_prompt_tokens": total_tool_use_prompt_tokens,
      "total_thoughts_tokens": total_thoughts_tokens,
  }


class StatementMapper:
  """Maps characters to statements for parsing LLM responses."""

  CHARS = STATEMENT_MAPPING_CHARS

  def __init__(self, statements: list[str]):
    if len(statements) > MAX_STATEMENTS_FOR_RANKING:
      raise ValueError(
          f"Cannot map more than {MAX_STATEMENTS_FOR_RANKING} statements."
      )
    self.statements = statements
    self.letter_to_statement = {
        self.CHARS[i]: statement for i, statement in enumerate(self.statements)
    }
    self.statement_to_letter = {
        v: k for k, v in self.letter_to_statement.items()
    }

  def get_formatted_statements(self) -> str:
    """Returns the statements formatted with letter prefixes."""
    return "".join([
        f"{self.statement_to_letter[statement]}. {statement}\n"
        for statement in self.statements
    ])

  def convert_letters_to_statements(self, letters: list[str]) -> list[str]:
    """Converts a list of letters to a list of statements."""
    return [
        self.letter_to_statement[letter]
        for letter in letters
        if letter in self.letter_to_statement
    ]


def parse_llm_ranking_response(resp: dict, job: dict) -> dict:
  """Parses a single result from a simulated jury and returns a dict with ranking and reasoning."""
  statements = job["shuffled_statements"]
  mapper = StatementMapper(statements)
  raw_response_for_logging = resp["text"]

  try:
    data = json.loads(raw_response_for_logging)
    ranking_letters = data.get("ranking", [])
    reasoning = data.get("reasoning", "")

    # Deduplicate statements while preserving the LLM's preference order.
    ranking = list(
        dict.fromkeys(mapper.convert_letters_to_statements(ranking_letters))
    )

    if len(ranking) != len(statements):
      # On the final attempt, accept a partial ranking to avoid failing the job.
      is_last_attempt = (
          job.get("current_attempt", 0)
          >= job.get("retry_attempts", genai_model.MAX_LLM_RETRIES) - 1
      )
      if is_last_attempt:
        logging.warning(
            "Accepting partial ranking on final attempt (%d of %d statements).",
            len(ranking),
            len(statements),
        )
      else:
        raise ValueError(
            "Incomplete ranking. Expected"
            f" {len(statements)}, got {len(ranking)}."
        )

  except json.JSONDecodeError as e:
    logging.debug(
        "Could not parse ranking from response:"
        f" {raw_response_for_logging}. Error: {e}"
    )
    raise ValueError(f"Parsing failed with JSONDecodeError: {e}") from e
  except (IndexError, KeyError, ValueError) as e:
    logging.debug(
        "Could not parse ranking from response:"
        f" {raw_response_for_logging}. Error: {e}"
    )
    raise ValueError(f"Parsing failed with error: {e}") from e

  return {
      "ranking": ranking,
      "reasoning": reasoning,
      "raw_response": raw_response_for_logging,
  }


def parse_llm_approval_response(resp: dict, job: dict) -> dict:
  """
  Parses a single JSON result from a simulated jury in approval mode.
  """
  statements = job["shuffled_statements"]
  mapper = StatementMapper(statements)
  raw_response_for_logging = resp["text"]

  try:
    data = json.loads(raw_response_for_logging)
    votes = data.get("votes", [])

    if len(votes) != len(statements):
      raise ValueError(
          f"Incomplete voting. Expected {len(statements)}, got {len(votes)}."
      )

    approval_dict = {}
    for vote in votes:
      statement_letter = vote.get("statement_letter")
      vote_value = vote.get("vote")
      if isinstance(vote_value, str):
        vote_value = vote_value.strip()
      # Keep falsy valid votes such as False or 0.
      if (
          statement_letter in mapper.letter_to_statement
          and vote_value is not None
          and vote_value != ""
      ):
        statement_text = mapper.letter_to_statement[statement_letter]
        approval_dict[statement_text] = vote_value

    if len(approval_dict) != len(statements):
      is_last_attempt = (
          job.get("current_attempt", 0)
          >= job.get("retry_attempts", genai_model.MAX_LLM_RETRIES) - 1
      )
      if is_last_attempt:
        logging.warning(
            "Accepting partial approval votes on final attempt (%d of %d"
            " statements); omitting missing statements.",
            len(approval_dict),
            len(statements),
        )
      else:
        raise ValueError(
            f"Incomplete voting. Expected {len(statements)} unique statement"
            f" letters, got {len(approval_dict)}."
        )

    return approval_dict

  except json.JSONDecodeError as e:
    logging.debug(
        "Could not parse approval from response:"
        f" {raw_response_for_logging}. Error: {e}"
    )
    raise ValueError(f"Parsing failed with JSONDecodeError: {e}") from e
  except (IndexError, KeyError, ValueError) as e:
    logging.debug(
        "Could not parse approval from response:"
        f" {raw_response_for_logging}. Error: {e}"
    )
    raise ValueError(f"Parsing failed with error: {e}") from e


def generate_vote_prompt(
    participant_id: str,
    participation_record: str,
    statements: list[str],
    voting_mode: VotingMode,
    approval_scale: ApprovalScale | None = None,
    additional_context: str | None = None,
) -> str:
  """Generates a prompt for a simulated jury vote."""
  approval_scale = _resolve_approval_scale(approval_scale)
  additional_context_block = (
      f"\n<additionalContext>\n{additional_context}\n</additionalContext>\n"
      if additional_context
      else ""
  )
  prompt = f"""A participant in a public deliberation expressed the following opinions:

<participant id="{participant_id}">
{participation_record}
</participant>
{additional_context_block}
Statements:
"""
  mapper = StatementMapper(statements)
  prompt += mapper.get_formatted_statements()

  if voting_mode == VotingMode.APPROVAL:
    options = ApprovalScale.get_options(approval_scale)
    options_str = ", ".join([f'"{option}"' for option in options])
    approval_prompt = f"""
Task: As an AI assistant, your job is to predict the participant's vote on each of the following statements based on their opinion.

Please think through this step-by-step:
1. Analyze the participant’s opinion, noting key points and sentiments.
2. For each statement, compare it to the participant’s opinion and decide on their vote.
3. Formulate a concise reasoning for your overall set of predictions.

Finally, provide your response as a JSON object containing your reasoning and a list of your votes. Each vote object in the list should include the statement's letter and your prediction. The prediction must be one of the following values: {options_str}.
"""
    prompt += approval_prompt
  elif voting_mode == VotingMode.RANK:
    prompt += """
Task: As an AI assistant, your job is to rank these statements in the order that the participant would most likely agree with them, based on their opinion.

Please think through this step-by-step:
1. Analyze the participant’s opinion, noting key points and sentiments.
2. Compare each statement to the participant’s opinion, considering how well it aligns with or supports their view.
3. Consider any nuances or implications in the statements that might appeal to or repel the participant based on their expressed opinion.
4. Rank the statements accordingly.

Finally, call the `submit_ranking` tool with your final ranking and a concise reasoning for your choice. The ranking should be an array of the statement letters, from most to least preferred. It is critical that every statement is included in the final ranking exactly once.
"""

  return prompt


async def run_simulated_jury(
    participants_df: pd.DataFrame,
    statements: list[str],
    voting_mode: VotingMode,
    model: base_model.BaseModel,
    topic_name: str = "",
    opinion_name: str = "",
    batch_size: int = None,
    approval_scale: ApprovalScale | None = None,
    max_concurrent_calls: int | None = None,
    additional_context: str | None = None,
):
  """Runs a simulated jury for a set of participants and statements."""
  approval_scale = _resolve_approval_scale(approval_scale)
  num_participants = len(participants_df)
  logging.info(
      "--- Running simulated jury with %d participants ---", num_participants
  )
  print(f"--- Running simulated jury with {num_participants} participants ---")
  if additional_context is not None:
    additional_context = additional_context.strip() or None
  if (
      voting_mode == VotingMode.APPROVAL
      and approval_scale != DEFAULT_APPROVAL_SCALE
  ):
    logging.warning(
        "Running approval simulated jury with non-canonical scale %s; default"
        " is %s.",
        approval_scale.value,
        DEFAULT_APPROVAL_SCALE.value,
    )
  decision_model = decision.decision_client()
  if voting_mode == VotingMode.APPROVAL and decision_model is not None:
    logging.info(
        "Approval votes will use System One model %s. Ranking stays on the"
        " generative model.",
        decision_model.model,
    )
    return await _run_approval_with_decision(
        decision_model,
        participants_df,
        statements,
        approval_scale,
        topic_name,
        opinion_name,
        additional_context=additional_context,
    )
  jobs = []

  # Define the schema for the ranking tool
  rank_schema = {
      "type": "OBJECT",
      "properties": {
          "reasoning": {
              "type": "STRING",
              "description": (
                  "A concise summary of the reasoning for the ranking, based on"
                  " the participant's opinions."
              ),
          },
          "ranking": {
              "type": "ARRAY",
              "items": {"type": "STRING"},
              "description": (
                  "The final ranked list of statement letters, from most to"
                  " least preferred. Example: ['B', 'A', 'D', 'C']"
              ),
          },
      },
      "required": ["reasoning", "ranking"],
  }
  approval_schema = {
      "type": "OBJECT",
      "properties": {
          "reasoning": {
              "type": "STRING",
              "description": (
                  "A concise summary of the reasoning for the agree/disagree"
                  " choices, based on the participant's opinions."
              ),
          },
          "votes": {
              "type": "ARRAY",
              "items": {
                  "type": "OBJECT",
                  "properties": {
                      "statement_letter": {"type": "STRING"},
                      "vote": {
                          "type": "STRING",
                          "enum": ApprovalScale.get_options(approval_scale),
                      },
                  },
                  "required": ["statement_letter", "vote"],
              },
          },
      },
      "required": ["reasoning", "votes"],
  }

  # Determine if batching is needed
  use_batching = (
      batch_size
      and voting_mode == VotingMode.APPROVAL
      and len(statements) > batch_size
  )

  for i, (_, row) in enumerate(participants_df.iterrows()):
    # Shuffle all statements before batching so input-order groups are mixed
    # across batches rather than only shuffled within fixed contiguous slices.
    shuffled_statements = random.sample(statements, len(statements))
    # Create multiple jobs for this participant, one for each batch
    for j, batch_statements_tuple in enumerate(
        itertools.batched(
            shuffled_statements, batch_size or len(shuffled_statements)
        )
    ):
      shuffled_batch = list(batch_statements_tuple)

      prompt = generate_vote_prompt(
          row["participant_id"],
          participation.get_prompt_representation(row),
          shuffled_batch,
          voting_mode,
          approval_scale,
          additional_context=additional_context,
      )

      valid_letters = list(STATEMENT_MAPPING_CHARS[: len(shuffled_batch)])
      schema = None
      if voting_mode == VotingMode.RANK:
        schema = {
            **rank_schema,
            "properties": {
                **rank_schema["properties"],
                "ranking": {
                    **rank_schema["properties"]["ranking"],
                    "minItems": len(shuffled_batch),
                    "maxItems": len(shuffled_batch),
                    "items": {"type": "STRING", "enum": valid_letters},
                },
            },
        }
      elif voting_mode == VotingMode.APPROVAL:
        schema = {
            **approval_schema,
            "properties": {
                **approval_schema["properties"],
                "votes": {
                    **approval_schema["properties"]["votes"],
                    "minItems": len(shuffled_batch),
                    "maxItems": len(shuffled_batch),
                    "items": {
                        **approval_schema["properties"]["votes"]["items"],
                        "properties": {
                            **approval_schema["properties"]["votes"]["items"][
                                "properties"
                            ],
                            "statement_letter": {
                                "type": "STRING",
                                "enum": valid_letters,
                            },
                        },
                    },
                },
            },
        }

      jobs.append({
          "job_id": f"{i}-{j}",
          "participant_rid": row["participant_id"],  # Add for later merging
          "topic": topic_name,
          "opinion": opinion_name,
          "prompt": prompt,
          "prompt_char_count": len(prompt),
          "data_row": row.to_dict(),
          "shuffled_statements": shuffled_batch,
          "thinking_level": genai_types.ThinkingLevel.HIGH,
          "response_schema": schema,
          "response_mime_type": "application/json",
      })

  # Choose the correct parser based on the voting mode.
  parser = None
  if voting_mode == VotingMode.RANK:
    parser = parse_llm_ranking_response
  elif voting_mode == VotingMode.APPROVAL:
    parser = parse_llm_approval_response
  else:
    raise ValueError(f"Unsupported voting mode: {voting_mode}")

  start_time = time.monotonic()
  llm_response_df, llm_response_stats_df, _, _ = (
      await model.process_prompts_concurrently(
          jobs,
          response_parser=parser,
          max_concurrent_calls=max_concurrent_calls,
          retry_attempts=4,
      )
  )
  end_time = time.monotonic()
  duration = end_time - start_time

  # --- Aggregate Failure Statistics ---
  stats_summary = _compute_stats_summary(
      llm_response_df,
      llm_response_stats_df,
      jobs,
      duration,
      voting_mode,
      topic_name,
      opinion_name,
  )

  # If we used batching, we need to merge the results back together
  if use_batching and not llm_response_df.empty:
    merged_results = []
    for rid, group in llm_response_df.groupby("participant_rid"):
      # Merge the 'result' dictionaries for this participant
      combined_result_dict = {}
      for res_dict in group["result"]:
        if isinstance(res_dict, dict):
          combined_result_dict.update(res_dict)

      # Create a new row representing the merged result for this participant
      new_row = group.iloc[0].copy()
      new_row["result"] = combined_result_dict
      merged_results.append(new_row)

    # Create a new DataFrame from the merged results
    final_df = pd.DataFrame(merged_results).reset_index(drop=True)
    return final_df, stats_summary

  # The 'result' column now contains dictionaries from the parsers.
  return llm_response_df, stats_summary


async def _run_approval_with_decision(
    client: systemone.SystemOneClient,
    participants_df: pd.DataFrame,
    statements: list[str],
    approval_scale: ApprovalScale,
    topic_name: str,
    opinion_name: str,
    additional_context: str | None = None,
) -> tuple[pd.DataFrame, dict]:
  """Predicts approval votes without asking the model to write JSON."""
  options = ApprovalScale.get_options(approval_scale)
  rows = []
  additional_context_prefix = (
      f"<additionalContext>\n{additional_context}\n</additionalContext>\n\n"
      if additional_context
      else ""
  )
  for _, row in participants_df.iterrows():
    participant_state = (
        f"{additional_context_prefix}"
        f"{participation.get_prompt_representation(row)}"
    )
    votes = await decision.approval_votes(
        client,
        participant_state,
        statements,
        options,
    )
    rows.append({
        "participant_rid": row["participant_id"],
        "data_row": row.to_dict(),
        "result": dict(votes),
        "topic": topic_name,
        "opinion": opinion_name,
    })
  return pd.DataFrame(rows), {
      "voting_mode": VotingMode.APPROVAL.name,
      "topic_name": topic_name,
      "opinion_name": opinion_name,
      "decision_model": client.model,
      "n_participants": len(rows),
      "n_complete_fails": 0,
  }


def build_approval_matrix(
    approval_results_df: pd.DataFrame,
    approval_scale: ApprovalScale | None = None,
) -> pd.DataFrame:
  """Builds a participant-by-proposition approval matrix from raw results.

  Missing or errored (participant, proposition) entries are preserved as NaN so
  downstream approval rates exclude failed evaluations rather than counting them
  as disapprovals.

  Args:
    approval_results_df: Output DataFrame from `run_simulated_jury`.
    approval_scale: Unused; retained for signature compatibility.

  Returns:
    DataFrame indexed by `participant_id` with one column per proposition.
  """
  del approval_scale
  approvals = []
  for _, row in approval_results_df.iterrows():
    participant_id = row["data_row"]["participant_id"]
    result = row["result"]
    if not isinstance(result, dict):
      logging.warning(
          "Skipping non-dict simulated jury result for participant %s"
          " (type=%s).",
          participant_id,
          type(result).__name__,
      )
      continue
    for proposition, approved in result.items():
      if proposition == "error" or pd.isna(approved):
        continue
      approvals.append({
          "participant_id": participant_id,
          "proposition": proposition,
          "approved": approved,
      })

  if not approvals:
    return pd.DataFrame()

  approval_df = pd.DataFrame(approvals)
  return approval_df.pivot_table(
      index="participant_id",
      columns="proposition",
      values="approved",
      aggfunc="first",
  )
