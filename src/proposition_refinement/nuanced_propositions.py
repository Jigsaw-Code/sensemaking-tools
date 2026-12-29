"""Library for combining propositions from different topics to find common ground."""

import re
from typing import Any

import pandas as pd

from src.models import base_model

DEFAULT_NUM_COMBINATIONS = 30


def generate_combination_prompt(
    propositions_by_topic: dict[str, list[str]],
    num_combinations: int = DEFAULT_NUM_COMBINATIONS,
    additional_context: str | None = None,
) -> str:
  """Generates a prompt for combining propositions from different topics.

  Args:
    propositions_by_topic: Mapping from topic name to its selected propositions.
    num_combinations: Number of synthesized candidate propositions to request.
    additional_context: Optional background framing wrapped in
      ``<additionalContext>`` tags.

  Returns:
    Formatted prompt string for the generative model.

  Raises:
    ValueError: If ``num_combinations`` is less than 1.
  """
  if num_combinations < 1:
    raise ValueError(f"num_combinations must be >= 1, got {num_combinations}.")
  prompt = f"""You are an expert in political science and public deliberation. Your task is to synthesize new, concise, and compelling propositions that reflect points common ground between different perspectives.

Below are a series of propositions, grouped by topic, that emerged from an AI faciliated discussion amongst a large group of participants. These propositions have been identified as being particularly likely to serve as points of common ground emerging from the discussion.

**Propositions by Topic:**
"""
  for topic, propositions in propositions_by_topic.items():
    prompt += f"\n**Topic: {topic}**\n"
    for i, proposition in enumerate(propositions, 1):
      prompt += f"{i}. {proposition}\n"

  if additional_context:
    prompt += (
        f"\n<additionalContext>\n  {additional_context}\n</additionalContext>\n"
    )

  prompt += f"""\n**Your Task:**\n
Generate {num_combinations} new propositions that combine ideas from different topics in ways that are likely to result in interesting, and importantly NEW, points of common ground. The goal is to create statements that are greater than the sum of their parts and more likely to find broad agreement than any single idea from the simple topics above.

**Instructions:**

1.  **Identify Tradeoffs and Synergies:** Look for opportunities to create "win-win" scenarios or to find a middle ground between competing values. For example, how can the desire for "freedom from government" be reconciled with the need for "physical safety and security"? How can "economic opportunity" be balanced with "responsibility and respect for others"?
2.  **Synthesize, Don't Just Concatenate:** Do not simply join two propositions together. Instead, synthesize the underlying ideas into a new, coherent statement.
3.  **Maintain a Declarative Style:** The new propositions should be written as concise, declarative statements. They should sound like plausible conclusions from a large-scale deliberative process.
4.  **Frame as Fact:** Write each proposition as a factual statement, not as a belief or opinion (e.g., say 'X is a priority' rather than 'We believe X should be a priority').
5.  **Capture the Collective View:** The statements should reflect the collective perspective of the people, grounded in the provided topics.
6.  **Focus on Common Ground:** The new propositions should be framed in a way that is likely to appeal to a broad range of people, even those with different starting points.
7.  **Keep it Simple and Clear:** The propositions should be easy to understand for a general audience and expressedly plainly in simple and easy to understand terms, avoiding running on with jargon or overly complex language, while still reflecting nuanced and thoughtful perspectives.
8.  *Novel:** Make sure the proposition are NEW. Each one should be distinct from the individual simple propositions by topic, and be addative to the collection of comments as a whole.

**Provide your answer as a numbered list of {num_combinations} new propositions.**
"""
  return prompt


def parse_nuanced_propositions(resp: dict, job: dict) -> list[str]:
  """Parses the LLM response into a list of propositions."""
  response_text = resp["text"]
  if not response_text:
    return []
  return [
      cleaned
      for line in response_text.splitlines()
      if (cleaned := _strip_proposition_numbering(line))
  ]


def _strip_proposition_numbering(text: str) -> str:
  """Removes leading numbered-list prefixes (e.g. ``'1. '``) and whitespace."""
  return re.sub(r"^\s*\d+\.\s*", "", text).strip()


def extract_nuanced_propositions(
    results_df: Any,
    stats_df: Any = None,
) -> list[str]:
  """Extracts synthesized propositions from ``combine_propositions`` outputs.

  Parses both list and newline-delimited numbered-string results, strips
  leading ``"1. "`` numbering, and raises a clear error if the underlying LLM
  call returned an error payload or recorded a complete failure instead of
  silently falling back to an empty list.

  Args:
    results_df: First element returned by ``combine_propositions`` (a pandas
      DataFrame containing a ``result`` column), or ``None``.
    stats_df: Optional second element returned by ``combine_propositions``
      (a pandas DataFrame containing an ``is_complete_failure`` column).

  Returns:
    Ordered list of non-empty proposition strings.

  Raises:
    RuntimeError: If ``stats_df`` or ``results_df`` indicates
      ``is_complete_failure`` or if ``results_df`` contains an error dict.
    ValueError: If the ``result`` cell has an unsupported type.
  """
  for label, frame in (("stats_df", stats_df), ("results_df", results_df)):
    if (
        isinstance(frame, pd.DataFrame)
        and not frame.empty
        and "is_complete_failure" in frame.columns
        and bool(frame["is_complete_failure"].fillna(False).any())
    ):
      raise RuntimeError(
          f"combine_propositions failed ({label} recorded"
          " is_complete_failure=True)."
      )

  if (
      not isinstance(results_df, pd.DataFrame)
      or results_df.empty
      or "result" not in results_df.columns
  ):
    return []

  raw = results_df.iloc[0]["result"]
  if isinstance(raw, dict):
    if "error" in raw or raw.get("is_complete_failure"):
      raise RuntimeError(
          f"combine_propositions returned an error: {raw.get('error', raw)}"
      )
    raise ValueError(
        f"Unexpected dict result from combine_propositions: {raw!r}"
    )

  if raw is None:
    return []
  if isinstance(raw, float) and pd.isna(raw):
    return []

  if isinstance(raw, list):
    return [
        cleaned
        for item in raw
        if (cleaned := _strip_proposition_numbering(str(item)))
    ]

  if isinstance(raw, str):
    return [
        cleaned
        for line in raw.splitlines()
        if (cleaned := _strip_proposition_numbering(line))
    ]

  raise ValueError(
      f"Unexpected result type from combine_propositions: {type(raw).__name__}"
  )


async def combine_propositions(
    propositions_by_topic: dict[str, list[str]],
    model: base_model.BaseModel,
    additional_context: str | None = None,
    num_combinations: int = DEFAULT_NUM_COMBINATIONS,
):
  """Combines propositions from different topics to find common ground.

  Args:
    propositions_by_topic: Mapping from topic name to its selected propositions.
    model: Generative ``BaseModel`` instance used to synthesize combinations.
    additional_context: Optional background context passed into the prompt.
    num_combinations: Number of synthesized candidate propositions to generate.

  Returns:
    Tuple returned by ``model.process_prompts_concurrently``.
  """
  prompt = generate_combination_prompt(
      propositions_by_topic,
      num_combinations=num_combinations,
      additional_context=additional_context,
  )

  return await model.process_prompts_concurrently(
      [{"prompt": prompt, "topic": "na"}],
      response_parser=parse_nuanced_propositions,
      max_concurrent_calls=3,
  )
