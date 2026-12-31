# Copyright 2025 Google LLC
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

"""Utilities for processing and formatting topic modeling data for categorization runners."""

import argparse
from collections import Counter, defaultdict
import datetime
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.models import base_model
from src.models import custom_types


def max_concurrent_calls_arg(value: str) -> int:
  """Argparse `type=` for a `--max_concurrent_calls` flag.

  Delegates to base_model.validate_max_concurrent_calls so the CLI and the
  models share a single definition of a valid value, and converts failures to
  ArgumentTypeError so argparse shows the specific reason.

  Args:
      value: The raw command-line string.

  Returns:
      The parsed integer, which is >= 1.

  Raises:
      argparse.ArgumentTypeError: If `value` is not an integer >= 1.
  """
  try:
    return base_model.validate_max_concurrent_calls(int(value))
  except (TypeError, ValueError) as e:
    raise argparse.ArgumentTypeError(
        f"invalid value {value!r}: must be an integer >= 1."
    ) from e


def positive_int_arg(value: str) -> int:
  """Argparse `type=` validator requiring an integer >= 1.

  Args:
      value: The raw command-line string.

  Returns:
      The parsed integer, which is >= 1.

  Raises:
      argparse.ArgumentTypeError: If `value` is not an integer >= 1.
  """
  try:
    parsed = int(value)
  except (TypeError, ValueError) as e:
    raise argparse.ArgumentTypeError(
        f"invalid value {value!r}: must be an integer >= 1."
    ) from e
  if parsed < 1:
    raise argparse.ArgumentTypeError(
        f"invalid value {value!r}: must be an integer >= 1."
    )
  return parsed


def setup_logging(log_level_str: str, output_dir: Optional[str] = None) -> str:
  """Configures logging to both console and multi-level files.

  Args:
      log_level_str: The desired console logging level (e.g., "INFO").
      output_dir: Optional directory to store the .logs folder.

  Returns:
      The path to the created log directory.
  """
  log_level = getattr(logging, log_level_str.upper(), logging.INFO)

  # Root logger configuration
  logger = logging.getLogger()
  logger.setLevel(logging.DEBUG)  # Catch all levels; handlers will filter.

  # Remove any existing handlers (like those from basicConfig)
  for handler in logger.handlers[:]:
    logger.removeHandler(handler)

  # Console Handler
  console_handler = logging.StreamHandler()
  console_handler.setLevel(log_level)
  formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
  console_handler.setFormatter(formatter)
  logger.addHandler(console_handler)

  # Suppress noisy HTTP requests logs from libraries unless in DEBUG mode
  if log_level_str.upper() != "DEBUG":
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)

  # File Handlers setup
  timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
  base_log_dir = os.path.join(output_dir, ".logs") if output_dir else ".logs"
  log_dir = os.path.join(base_log_dir, timestamp)
  os.makedirs(log_dir, exist_ok=True)

  levels = {
      "debug": logging.DEBUG,
      "info": logging.INFO,
      "warning": logging.WARNING,
      "error": logging.ERROR,
  }

  for name, level in levels.items():
    file_handler = logging.FileHandler(os.path.join(log_dir, f"{name}.log"))
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

  logging.info(f"Logging initialized. Files are saved in: {log_dir}")
  return log_dir


def estimate_tokens(text: str) -> int:
  """Heuristic estimation of tokens."""
  return _estimate_tokens(len(text))


def _estimate_tokens(char_length: int) -> int:
  """Heuristic estimation of tokens."""
  return int(char_length / 4)


def filter_large_statements(
    statements: List[custom_types.Statement],
    token_limit: int = 1000000,
) -> Tuple[List[custom_types.Statement], List[custom_types.Statement]]:
  """Filters out statements that exceed the token limit.

  Args:
      statements: List of statements to filter.
      token_limit: Maximum number of tokens allowed per statement.

  Returns:
      Tuple of (valid_statements, skipped_statements).
  """
  valid_statements = []
  skipped_statements = []

  for s in statements:
    # Calculate total length for token estimation.
    total_len = len(s.text)
    if s.quotes:
      # Add length of each quote + 1 space for each quote
      total_len += sum(len(q.text) + 1 for q in s.quotes)

    if _estimate_tokens(total_len) > token_limit:
      skipped_statements.append(s)
    else:
      valid_statements.append(s)

  return valid_statements, skipped_statements


def format_output_language_instruction(output_language: str) -> str:
  """Formats a prompt instruction directing the LLM to generate text in output_language.

  Args:
    output_language: Target language name or code (e.g., 'Spanish', 'French').

  Returns:
    An instruction string to include in the prompt's additional context.
  """
  return (
      "**Output Language Requirement:** Write all generated human-facing text"
      " (including topic names, opinion statements, propositions, summaries,"
      " reasoning, and bracketed quote clarifications) in"
      f" {output_language}. Keep all JSON keys, XML tags, and the reserved"
      ' fallback category name "Other" in English.'
  )


def get_additional_context(
    args: argparse.Namespace,
    default_context: Optional[str] = None,
    *,
    flag_name: str = "additional_context",
    include_output_language: bool = True,
) -> Optional[str]:
  """Extracts additional context from argparse arguments.

  Optionally appends output language instructions when
  ``include_output_language`` is True.

  Args:
    args: Parsed command-line arguments.
    default_context: Default context string if neither ``--<flag_name>`` nor
      ``--<flag_name>_file`` is provided.
    flag_name: Base attribute/CLI flag name (default ``"additional_context"``).
      Reads ``args.<flag_name>`` and ``args.<flag_name>_file``.
    include_output_language: Whether to append ``--output_language`` /
      ``OUTPUT_LANGUAGE`` instructions to the returned context. Set to False for
      prompts (such as simulated juries) where forcing an output language is
      undesirable.

  Returns:
    The combined additional context string, or None if no context (or enabled
    output language) is specified.

  Raises:
    ValueError: If both ``--<flag_name>`` and ``--<flag_name>_file`` are set.
  """
  file_flag_name = f"{flag_name}_file"
  additional_context = getattr(args, flag_name, None)
  additional_context_file = getattr(args, file_flag_name, None)

  if additional_context and additional_context_file:
    raise ValueError(
        f"Cannot specify both --{flag_name} and --{file_flag_name}"
    )

  if additional_context_file:
    with open(additional_context_file, "r", encoding="utf-8") as f:
      additional_context = f.read().strip()

  if not additional_context and default_context:
    additional_context = default_context

  if include_output_language:
    raw_output_language = getattr(args, "output_language", None)
    if not isinstance(raw_output_language, str):
      raw_output_language = None
    output_language = raw_output_language or os.getenv("OUTPUT_LANGUAGE")
    if output_language and output_language.strip():
      lang_instruction = format_output_language_instruction(
          output_language.strip()
      )
      if additional_context:
        additional_context = f"{additional_context}\n\n{lang_instruction}"
      else:
        additional_context = lang_instruction

  return additional_context


def add_additional_context_args(
    parser: argparse.ArgumentParser,
    help_str: str = "Optional additional context to be added to the prompt.",
    *,
    flag_name: str = "additional_context",
    file_help_str: Optional[str] = None,
    include_output_language: bool = True,
) -> None:
  """Adds flags for additional context and optionally output language.

  Args:
      parser: The ArgumentParser instance to add arguments to.
      help_str: The help string for the ``--<flag_name>`` argument.
      flag_name: Base CLI flag name (default ``"additional_context"``).
        Registers ``--<flag_name>`` and ``--<flag_name>_file``.
      file_help_str: Optional help string for ``--<flag_name>_file``.
      include_output_language: Whether to register ``--output_language``. Set to
        False for prompts (such as simulated juries) where output language
        instructions should not be injected.
  """
  parser.add_argument(
      f"--{flag_name}",
      type=str,
      help=help_str,
  )
  parser.add_argument(
      f"--{flag_name}_file",
      type=str,
      help=(
          file_help_str
          or f"Path to a file containing {flag_name.replace('_', ' ')}."
      ),
  )
  if include_output_language:
    parser.add_argument(
        "--output_language",
        type=str,
        help=(
            "Language for generated human-facing outputs (e.g., 'Spanish',"
            " 'French'). If not provided, falls back to the OUTPUT_LANGUAGE"
            " environment variable."
        ),
    )


def write_dicts_to_csv(
    csv_rows: List[Dict[str, Any]], output_file_path: str
) -> None:
  """Writes a list of dictionaries to a CSV file."""
  if not csv_rows:
    logging.warning("No data to write to CSV.")
    return

  file_path = os.path.expanduser(output_file_path)

  output_dir = os.path.dirname(file_path)
  if output_dir:
    os.makedirs(output_dir, exist_ok=True)

  df = pd.DataFrame(csv_rows)

  preferred_order = [
      "participant_id",
      "survey_text",
      "response_text",
      "quote_with_brackets",
      "quote",
      "topics",
      "topic",
      "opinion",
  ]
  all_columns = df.columns.tolist()
  headers = [h for h in preferred_order if h in all_columns]
  remaining_keys = sorted([k for k in all_columns if k not in headers])
  headers.extend(remaining_keys)

  df[headers].to_csv(file_path, index=False)
  logging.info(f"CSV file written successfully to {file_path}.")


def concat_topics(topics: Optional[List[custom_types.Topic]]) -> str:
  """Returns topics and opinions concatenated together like

  "Topic1:Opinion1;Topic2:Opinion2"
  Handles up to 2 levels of nesting (topic:opinion).
  """
  pairs_array: List[str] = []

  for topic in topics:
    # Check if it's a NestedTopic AND has non-empty subtopics (opinions) to process
    if isinstance(topic, custom_types.NestedTopic) and topic.subtopics:
      pairs_array.extend(
          f"{topic.name}:{opinion_item.name}"
          for opinion_item in topic.subtopics
      )
    else:
      # Treat as a flat topic if it's a FlatTopic or a NestedTopic with no subtopics
      pairs_array.append(f"{topic.name}")

  return ";".join(pairs_array)


def parse_topics_string(topics_string: str) -> List[custom_types.Topic]:
  """Parse a topics string (e.g., from a CSV) into a list of Topic objects.

  Args:
      topics_string: A string in the format "Topic1:Opinion1;Topic2:Opinion2".

  Returns:
      A list of Topic objects (NestedTopic for topics with opinions, or
      FlatTopic).
  """
  if not topics_string:
    return []

  # parsed_structure will store: topic_name -> [opinion_names]
  parsed_structure: Dict[str, List[str]] = defaultdict(list)

  topic_entries = topics_string.split(";")
  for entry in topic_entries:
    # Only split the string at the first colon.
    parts = entry.strip().split(":", 1)
    topic_name = parts[0]
    if not topic_name:
      continue  # Skip empty entries part before first colon.

    opinions = parsed_structure[topic_name]
    if len(parts) == 2:  # Topic with opinion: "TopicName:OpinionName"
      opinion_name = parts[1]
      opinions.append(opinion_name)

  final_topics: List[custom_types.Topic] = []
  for topic_name, opinions_list in parsed_structure.items():
    if not opinions_list:  # No opinions, it's a FlatTopic.
      final_topics.append(custom_types.FlatTopic(name=topic_name))
    else:
      # This topic has opinions, so it's a NestedTopic with FlatTopic children.
      opinions = [
          custom_types.FlatTopic(name=opinion_name)
          for opinion_name in sorted(set(opinions_list))
      ]  # Sort for consistency.
      final_topics.append(
          custom_types.NestedTopic(name=topic_name, subtopics=opinions)
      )

  # Sort final topics by name for consistent output.
  final_topics.sort(key=lambda t: t.name)
  return final_topics


def generate_and_save_topic_tree(
    topic_tree_data: List[Dict[str, Any]],
    output_file_base: str,
    tree_title: str = "Topic Tree",
) -> None:
  """Generates a topic tree summary, saves it to a TXT file,

  and prints a formatted version to the console.
  """
  # First, let's calculate the counts and prepare for sorting
  for topic in topic_tree_data:
    # Since the same quote could appear in multiple opinions,
    # we need to create a set of unique quotes and get it's length
    # to calculate total_quotes in the topic.
    topic_quotes_set = set()
    for opinion in topic["opinions"]:
      # all quotes in the opinion are unique, so the count is the array length
      quotes_for_opinion = opinion.get("quotes", [])
      opinion["count"] = len(quotes_for_opinion)
      topic_quotes_set.update(quotes_for_opinion)
    topic["total_quotes"] = len(topic_quotes_set)

  # Sort topics by total quotes
  sorted_topics = sorted(
      topic_tree_data, key=lambda t: t["total_quotes"], reverse=True
  )

  output_lines = []
  topic_counter = 1
  for topic in sorted_topics:
    output_lines.append(
        f"{topic_counter}."
        f" {topic['topic_name']} ({topic['total_quotes']} quotes)"
    )
    topic_counter += 1

    # Sort opinions by count
    sorted_opinions = sorted(
        topic["opinions"], key=lambda o: o["count"], reverse=True
    )
    opinion_counter = 1
    for opinion in sorted_opinions:
      output_lines.append(
          f"  {opinion_counter}."
          f" {opinion['opinion_text']} ({opinion['count']} quotes)"
      )
      opinion_counter += 1

  topic_tree_string = "\n".join(output_lines)

  # Calculate and add the total number of unique opinions
  unique_opinions = Counter()
  for topic in topic_tree_data:
    for opinion in topic["opinions"]:
      unique_opinions[opinion["opinion_text"]] += 1
  unique_opinions_string = (
      f"\n\nTotal number of unique opinions: {len(unique_opinions)}"
  )

  # Prepare content for TXT file
  txt_file_content = topic_tree_string + unique_opinions_string

  # Write TXT file
  output_txt_file = f"{output_file_base}.txt"
  with open(output_txt_file, "w", encoding="utf-8") as txtfile:
    txtfile.write(txt_file_content)

  # Print to console
  print(f"\n--- {tree_title} ---")
  print(topic_tree_string)
  print(unique_opinions_string)

  # Log file saving messages
  logging.info(f"Topic tree in text format saved to {output_txt_file}")
