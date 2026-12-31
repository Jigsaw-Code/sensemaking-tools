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

"""
This script processes survey data from two CSV files (round 1 and round 2)
to generate a world model of propositions.

Example Usage:
  python3 -m src.propositions.proposition_generator \
    --prop_count=5 \
    --r1_input_file=/path/to/r1_data.csv \
    --r2_input_file=/path/to/r2_data.csv \
    --output_dir=/path/to/output \
    --gemini_api_key=your-api-key \
    --output_file_name=world_model \
    --save_prompt \
    --sample_print_shard_count=1 \
    --sample_save_dir=/path/to/print \
    --sample_save_file_name=prompt_sample
"""

import argparse
import asyncio
import csv
import logging
import os
import pickle
import re
import typing

import pandas as pd
from src import prompts
from src import runner_utils
from src.models import base_model
from src.models import genai_model
from src.models import model_factory
from src.propositions import input_csv_validation
from src.propositions import prompts_util
from src.propositions import world_model_util


async def _get_r2_data_by_opinion(
    df: pd.DataFrame,
    opinion: str,
) -> pd.DataFrame:
  """
  Filters and restructures a DataFrame to extract data for a specific opinion.

  Args:
      df: The input DataFrame with ranking data.
      opinion: The opinion string to filter by.

  Returns:
      A new DataFrame with 'opinion' and 'vote' columns for the specified opinion.
      Returns an empty DataFrame if the opinion is not found.
  """
  gallery_nums = []

  # Find the column containing the opinion name to identify the ranking number
  for col in df.columns:
    # Check if the opinion exists in the current column
    try:
      col_data = df[col]
      is_string_and_contains_opinion = (
          pd.api.types.is_string_dtype(col_data)
          and col_data.head(1).str.contains(opinion, case=False).any()
      )
      if is_string_and_contains_opinion:
        # Build the regex pattern dynamically using the prefix
        gallery_match = re.search(r"question_(\d+)_opinion", col)
        if gallery_match:
          gallery_nums.append(gallery_match.group(1))

    except Exception as e:
      logging.error(
          f"Error when comparing column: {col} to opinion: {opinion}: {e}"
      )
      continue

  # If the topic wasn't found, return an empty DataFrame
  if len(gallery_nums) == 0:
    logging.warning(f"Opinion '{opinion}' not found in the R2 DataFrame.")
    return pd.DataFrame(columns=["opinion", "vote"])

  # Filter the DataFrame to get only the rows for the specified opinion
  filtered_columns = ["participant_id"]
  # Track the answer columns to use to filter the rows down if there is no data.
  answer_columns = []
  for i in gallery_nums:
    filtered_columns.append(f"question_{i}")
    filtered_columns.append(f"answer_{i}")
    if f"answer_{i}_agrees" in df.columns:
      filtered_columns.append(f"answer_{i}_agrees")
    answer_columns.append(f"answer_{i}")

  restructured_data = df[filtered_columns].copy()
  restructured_data.dropna(subset=answer_columns, how="all", inplace=True)

  # Create and return the final DataFrame
  return pd.DataFrame(restructured_data)


def _is_other_opinion(opinions: pd.Series) -> pd.Series:
  """Returns a boolean mask for opinions matching 'other' (case-insensitive).

  Leading and trailing whitespace is ignored when matching opinion labels.
  """
  return opinions.astype(str).str.strip().str.lower() == "other"


async def analyze_and_allocate_by_opinion(
    r1_df: pd.DataFrame,
    r2_df: pd.DataFrame,
    topic_column_name: str,
    opinion_column_name: str,
    num_propositions_to_allocate: int = 5,
    make_every_opinion_same: bool = False,
    include_other_opinions: bool = False,
) -> pd.DataFrame:
  """Splits R1 data by (topic, opinion) pairs and allocates proposition counts.

  Args:
      r1_df: The input pandas DataFrame for round 1.
      r2_df: The input pandas DataFrame for round 2.
      topic_column_name: The name of the column from R1 data containing the
        topics.
      opinion_column_name: The name of the column from R1 data containing the
        opinions to split by.
      num_propositions_to_allocate: The total number of propositions to allocate
        across all (topic, opinion) pairs, allocated proportionately by child
        DataFrame length unless `make_every_opinion_same` is True.
      make_every_opinion_same: Whether to give every (topic, opinion) pair
        `num_propositions_to_allocate` allocations.
      include_other_opinions: Whether to include opinions named 'Other'
        (case-insensitive, ignoring surrounding whitespace).

  Returns:
      A DataFrame with columns 'topic', 'opinion', 'r1_df_length',
      'r2_df_length', 'allocations', 'r1_df', and 'r2_df'.

  Raises:
      ValueError: If `topic_column_name` or `opinion_column_name` is not found
        in `r1_df`.
  """
  if topic_column_name not in r1_df.columns:
    raise ValueError(
        f"Column '{topic_column_name}' not found in the DataFrame."
    )
  if opinion_column_name not in r1_df.columns:
    raise ValueError(
        f"Column '{opinion_column_name}' not found in the DataFrame."
    )

  r1_df_filtered = r1_df.dropna(subset=[topic_column_name, opinion_column_name])
  if not include_other_opinions and not r1_df_filtered.empty:
    r1_df_filtered = r1_df_filtered[
        ~_is_other_opinion(r1_df_filtered[opinion_column_name])
    ]

  # Group by (topic, opinion) pairs so identically named opinions under
  # different topics are allocated independently.
  temp_df_info: list[dict[str, typing.Any]] = []

  for (topic, opinion), group_df in r1_df_filtered.groupby(
      [topic_column_name, opinion_column_name], sort=False
  ):
    r1_filtered_df = group_df.copy()

    r2_filtered_df = await _get_r2_data_by_opinion(
        r2_df.copy(),
        opinion,
    )

    temp_df_info.append({
        "topic": topic,
        "opinion": opinion,
        "r1_df_length": len(r1_filtered_df),
        "r2_df_length": len(r2_filtered_df),
        "r1_df": r1_filtered_df,
        "r2_df": r2_filtered_df,
    })

  if not temp_df_info:
    logging.warning("No valid DataFrames found after splitting by opinion.")
    return pd.DataFrame()

  result_df = pd.DataFrame(temp_df_info)

  if make_every_opinion_same:
    result_df["allocations"] = num_propositions_to_allocate
  else:
    if result_df["r1_df_length"].sum() == 0:
      logging.warning(
          "All child DataFrames have a length of 0. Cannot perform weighted"
          " sampling."
      )
      # Fallback to uniform sampling if no lengths, or return empty if no
      # examples.
      if num_propositions_to_allocate > 0:
        logging.warning(
            "Falling back to uniform random sampling as all weights are zero."
        )
        sampled_indices = result_df.sample(
            n=num_propositions_to_allocate, replace=True
        ).index
      else:
        return pd.DataFrame()
    else:
      sampled_indices = result_df.sample(
          n=num_propositions_to_allocate,
          weights="r1_df_length",
          replace=True,
      ).index

    # Tally the allocations.
    allocation_counts = sampled_indices.value_counts()
    result_df["allocations"] = (
        result_df.index.map(allocation_counts).fillna(0).astype(int)
    )

  result_df = result_df[[
      "topic",
      "opinion",
      "r1_df_length",
      "r2_df_length",
      "allocations",
      "r1_df",
      "r2_df",
  ]]

  # Sort for better readability.
  result_df = result_df.sort_values(by="topic", ascending=False, kind="stable")

  logging.info(
      "Generated %d total examples, distributed by opinion length.",
      num_propositions_to_allocate,
  )
  logging.info(
      "\nCombined Allocation Summary (Sorted by Child DataFrame Length"
      " Descending):"
  )
  logging.info(
      "\n%s",
      result_df[
          ["topic", "opinion", "r1_df_length", "r2_df_length", "allocations"]
      ].to_string(index=False),
  )

  # Verify total allocations
  total_allocated = result_df["allocations"].sum()
  logging.info("\nTotal examples allocated: %d", total_allocated)

  return result_df


def _save_sample_prompt_text(
    preamble: str,
    r1_prompt: str,
    r2_prompt: str,
    print_save_dir: str,
    print_save_file_name: str,
    r1_char_length: int = 4000,
    r2_char_length: int = 3000,
):
  """
  Save a sample of the prompt text to a file. This method will print the
  full preamble but it will shorten the r1 and r2 prompts.

  Args:
      preamble (str): The preamble text.
      r1_prompt (str): The R1 prompt text.
      r2_prompt (str): The R2 prompt text.
      footer (str): The footer text.
      print_save_dir (str): The directory to save the print file.
      print_save_file_name (str): The file name for the print file.
      r1_char_length (int): The maximum number of characters to print for R1.
      r2_char_length (int): The maximum number of characters to print for R2.
  """
  print_file_contents = "=" * 50
  print_file_contents += "\n" + preamble
  print_file_contents += "=" * 20
  print_file_contents += "\n" + "\tR1"
  print_file_contents += "\n" + "=" * 20
  print_file_contents += (
      "\n" + r1_prompt[:r1_char_length] + "..." + r1_prompt[-11:]
  )
  if r2_prompt and len(r2_prompt) > 0:
    print_file_contents += "=" * 20
    print_file_contents += "\n" + "\tR2"
    print_file_contents += "\n" + "=" * 20
    print_file_contents += (
        "\n" + r2_prompt[:r2_char_length] + "..." + r2_prompt[-11:]
    )
  print_file_contents += "=" * 50

  if print_save_dir:
    os.makedirs(print_save_dir, exist_ok=True)
  with open(
      os.path.join(
          print_save_dir,
          print_save_file_name + ".txt",
      ),
      "w",
  ) as f:
    f.write(print_file_contents)


def build_arg_parser() -> argparse.ArgumentParser:
  """Builds the command-line argument parser for proposition generation."""
  parser = argparse.ArgumentParser(
      description="Build a world model from survey data."
  )
  parser.add_argument(
      "--prop_count",
      type=int,
      default=5,
      help=(
          "Maximum number of new propositions to generate per opinion"
          " (excluding the verbatim original when --include_opinion is set)."
          " Passing 0 with --include_opinion returns opinions verbatim without"
          " calling the model."
      ),
  )
  parser.add_argument(
      "--r1_input_file",
      type=str,
      required=True,
      help="The input CSV file for round 1 data.",
  )
  parser.add_argument(
      "--r2_input_file",
      type=str,
      required=False,
      help="The input CSV file for round 2 data.",
  )
  parser.add_argument(
      "--output_dir",
      type=str,
      required=True,
      help="The output directory for the generated files.",
  )
  parser.add_argument(
      "--gemini_api_key",
      type=str,
      default=None,
      help=(
          "The Gemini API key. If not provided, it will be read from the"
          " GEMINI_API_KEY environment variable."
      ),
  )
  parser.add_argument(
      "--output_file_name",
      type=str,
      default="world_model",
      help=(
          "The output file name (without file format) for the generated world"
          " model."
      ),
  )
  parser.add_argument(
      "--model_name",
      type=str,
      default="gemini-3.5-flash",
      help="The name of the generative model to use.",
  )
  parser.add_argument(
      "-c",
      "--max_concurrent_calls",
      type=runner_utils.max_concurrent_calls_arg,
      default=None,
      help="Maximum number of concurrent LLM API calls.",
  )
  parser.add_argument(
      "--log_level",
      type=str,
      default="INFO",
      choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
      help="Set the logging level.",
  )
  parser.add_argument(
      "--save_prompt",
      action="store_true",
      help="Save a sample of the prompt text.",
  )
  parser.add_argument(
      "--reasoning",
      action="store_true",
      help="Include reasoning for each generated proposition.",
  )
  parser.add_argument(
      "--sample_save_dir",
      type=str,
      default="src/testdata/prompts",
      help="The output directory for the generated print file.",
  )
  parser.add_argument(
      "--sample_save_file_name",
      type=str,
      default="prompt_sample",
      help="The file name for the prompt print file.",
  )
  parser.add_argument(
      "--sample_print_shard_count",
      type=int,
      default=1,
      help="How many topics to print a sample for.",
  )
  parser.add_argument(
      "--include_opinion",
      action=argparse.BooleanOptionalAction,
      default=True,
      help=(
          "Whether to include the verbatem opinion text in the final"
          " set of statements generated."
      ),
  )
  parser.add_argument(
      "--include_other_opinions",
      action="store_true",
      help=(
          "Whether to include opinions named 'Other' when generating"
          " propositions."
      ),
  )
  runner_utils.add_additional_context_args(
      parser,
      help_str="Optional additional context to be added to the prompt.",
  )
  return parser


async def generate_propositions(
    df_r1: pd.DataFrame,
    df_r2: pd.DataFrame | None = None,
    *,
    model: base_model.BaseModel | None = None,
    prop_count: int = 5,
    reasoning: bool = False,
    include_opinion: bool = True,
    include_other_opinions: bool = False,
    additional_context: str | None = None,
    max_concurrent_calls: int | None = None,
    save_prompt: bool = False,
    sample_save_dir: str = "src/testdata/prompts",
    sample_save_file_name: str = "prompt_sample",
    sample_print_shard_count: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Generates propositions per (topic, opinion) group from categorized survey data.

  Args:
    df_r1: Validated Round 1 DataFrame containing ``participant_id``, ``topic``,
      ``opinion``, and ``quote`` columns.
    df_r2: Optional Round 2 DataFrame.
    model: Generative ``BaseModel`` instance. May be ``None`` only when
      ``include_opinion=True`` and ``prop_count=0``.
    prop_count: Maximum number of new propositions to generate per opinion
      (excluding the verbatim original when ``include_opinion`` is True).
      Passing 0 with ``include_opinion=True`` returns opinions verbatim without
      calling the model.
    reasoning: Whether to request reasoning alongside each proposition.
    include_opinion: Whether to ensure the verbatim opinion text is included in
      each group's propositions.
    include_other_opinions: Whether to include opinions named ``Other``.
    additional_context: Optional background framing context for prompts.
    max_concurrent_calls: Optional concurrency cap for LLM calls.
    save_prompt: Whether to write sample prompts to disk for inspection.
    sample_save_dir: Directory used when ``save_prompt`` is True.
    sample_save_file_name: Base filename used when ``save_prompt`` is True.
    sample_print_shard_count: Number of shards to print when ``save_prompt`` is
      True.

  Returns:
    Tuple ``(merged_df, llm_response_stats)`` matching the world model output
    schema saved by ``main()``, with an additional ``has_parsed_llm_output``
    boolean column recording whether each group had a non-empty parsed
    proposition list prior to any ``include_opinion`` backfill.

  Raises:
    ValueError: If ``prop_count`` is negative, ``prop_count == 0`` with
      ``include_opinion=False``, or ``model`` is ``None`` when LLM execution is
      required.
  """
  if prop_count < 0 or (prop_count == 0 and not include_opinion):
    raise ValueError(
        "prop_count must be >= 1 (or 0 when include_opinion is True)."
    )
  effective_r2 = df_r2 if df_r2 is not None else pd.DataFrame()
  split_dfs = await analyze_and_allocate_by_opinion(
      df_r1,
      effective_r2,
      "topic",
      "opinion",
      prop_count,
      make_every_opinion_same=True,
      include_other_opinions=include_other_opinions,
  )
  if split_dfs.empty:
    return pd.DataFrame(), pd.DataFrame([{"combined_tokens": 0}])

  if include_opinion and prop_count == 0:
    logging.info(
        "Optimization triggered: prop_count=0 and include_opinion=True."
        " Returning opinions verbatim without model execution."
    )
    llm_response_rows = []
    for _, row in split_dfs.iterrows():
      opinion = row["opinion"]
      props_data = [{"proposition": opinion}]
      if reasoning:
        props_data[0][
            "reasoning"
        ] = "Original opinion returned verbatim due to optimization."
      props_df = pd.DataFrame(props_data)
      llm_response_rows.append({
          "topic": row["topic"],
          "opinion": opinion,
          "propositions": props_df,
          "has_parsed_llm_output": True,
          "total_token_used": 0,
          "prompt_token_count": 0,
          "candidates_token_count": 0,
          "tool_use_prompt_token_count": 0,
          "thoughts_token_count": 0,
      })
    llm_response = pd.DataFrame(llm_response_rows)
    llm_response_stats = pd.DataFrame([{"combined_tokens": 0}])
  else:
    if model is None:
      raise ValueError(
          "model must be provided unless include_opinion=True and prop_count=0."
      )
    all_prompts = []
    for index, row in split_dfs.iterrows():
      preamble = prompts.proposition_generation_generate_preamble_prompt(
          opinion_list=split_dfs["opinion"].tolist(),
          additional_context=additional_context,
      )
      instructions_prompt = (
          prompts.proposition_generation_generate_instructions_prompt(
              number_of_propositions=prop_count,
              reasoning=reasoning,
              include_opinion=include_opinion,
          )
      )
      r1_prompt = prompts.proposition_generation_generate_r1_prompt_string(
          df=row["r1_df"],
          user_id_column_name="participant_id",
          topic_column_name="topic",
          opinion_column_name="opinion",
          quote_column_name="quote",
      )
      r2_prompt = prompts.proposition_generation_generate_r2_prompt_string(
          df=row["r2_df"],
          include_non_gov_sections=False,
      )
      prompt = preamble + instructions_prompt + r1_prompt + r2_prompt

      schema_items: dict[str, typing.Any] = {"type": "STRING"}
      if reasoning:
        schema_items = {
            "type": "OBJECT",
            "properties": {
                "statement": {"type": "STRING"},
                "reasoning": {"type": "STRING"},
            },
            "required": ["statement", "reasoning"],
        }

      all_prompts.append({
          "topic": row["topic"],
          "opinion": row["opinion"],
          "prompt": prompt,
          "allocations": row["allocations"],
          "stats": {
              "combined_tokens": model.estimate_token_count_needed(
                  prompt=prompt, run_name=row["opinion"][:20]
              )
          },
          "system_prompt": (
              "You are assisting us in forming consensus opinions on an"
              " important question."
          ),
          "response_mime_type": "application/json",
          "response_schema": {
              "type": "ARRAY",
              "items": schema_items,
          },
      })

      if save_prompt and index < sample_print_shard_count + 1:
        file_name = (
            sample_save_file_name
            if sample_print_shard_count == 1
            else f"{sample_save_file_name}_T{index}"
        )
        _save_sample_prompt_text(
            preamble + instructions_prompt,
            r1_prompt,
            r2_prompt,
            sample_save_dir,
            file_name,
        )

    effective_concurrency = (
        max_concurrent_calls
        if max_concurrent_calls is not None
        else len(all_prompts)
    )
    (
        llm_response,
        llm_response_stats,
        _,
        _,
    ) = await model.process_prompts_concurrently(
        all_prompts,
        prompts_util.parse_proposition_response_json_reasoning
        if reasoning
        else prompts_util.parse_proposition_response_json,
        effective_concurrency,
    )
    if (
        "propositions" not in llm_response.columns
        and "result" in llm_response.columns
    ):
      expected_prop_cols = (
          ["proposition", "reasoning"] if reasoning else ["proposition"]
      )
      llm_response["propositions"] = llm_response["result"].apply(
          lambda r: r
          if isinstance(r, pd.DataFrame) and "proposition" in r.columns
          else pd.DataFrame(columns=expected_prop_cols)
      )
    llm_response["has_parsed_llm_output"] = llm_response["propositions"].apply(
        lambda df: bool(
            isinstance(df, pd.DataFrame)
            and not df.empty
            and "proposition" in df.columns
            and (
                df["proposition"].notna()
                & df["proposition"].astype(str).str.strip().ne("")
            ).any()
        )
    )

  if include_opinion:
    for index, row in llm_response.iterrows():
      propositions_df = row["propositions"]
      opinion = row["opinion"]
      if opinion not in propositions_df["proposition"].values:
        new_row_data = {"proposition": opinion}
        if reasoning:
          new_row_data["reasoning"] = (
              "Original opinion added because it was not present in the LLM"
              " response."
          )
        new_row = pd.DataFrame([new_row_data])
        llm_response.at[index, "propositions"] = pd.concat(
            [propositions_df, new_row], ignore_index=True
        )

  logging.info(
      f"Total tokens used across {len(split_dfs)} calls:"
      f" {llm_response_stats['combined_tokens'].sum()}"
  )
  logging.info(f"\nStats: \n{llm_response_stats.to_string(index=False)}")

  merged_df = pd.merge(
      split_dfs,
      llm_response[[
          "topic",
          "opinion",
          "propositions",
          "has_parsed_llm_output",
          "total_token_used",
          "prompt_token_count",
          "candidates_token_count",
          "tool_use_prompt_token_count",
          "thoughts_token_count",
      ]],
      on=["topic", "opinion"],
      how="left",
  )
  merged_df["has_parsed_llm_output"] = merged_df["has_parsed_llm_output"].map(
      lambda v: bool(v) if pd.notna(v) else False
  )
  return merged_df, llm_response_stats


async def main():
  """Main function to run the world model builder."""
  args = build_arg_parser().parse_args()

  if args.prop_count < 0 or (args.prop_count == 0 and not args.include_opinion):
    raise ValueError(
        "--prop_count must be >= 1 (or 0 when --include_opinion is set)."
    )

  logging.basicConfig(
      level=args.log_level.upper(),
      format="%(asctime)s - %(levelname)s - %(message)s",
  )

  additional_context = runner_utils.get_additional_context(args)

  logging.info("Starting world model builder.")
  logging.info("Reading input files.")

  # Validate R1 data
  df_r1 = world_model_util.read_csv_to_dataframe(args.r1_input_file)
  logging.info("Validating Round 1 data.")
  missing_col_r1 = input_csv_validation.is_r1_df_missing_required_column(df_r1)
  if missing_col_r1:
    raise ValueError(
        f"Round 1 data is missing required column: {missing_col_r1}"
    )

  # Validate R2 data
  if args.r2_input_file:
    df_r2 = world_model_util.read_csv_to_dataframe(args.r2_input_file)
    logging.info("Validating Round 2 data.")
    missing_col_r2 = input_csv_validation.is_r2_df_missing_required_column(
        df_r2
    )
    if missing_col_r2:
      raise ValueError(
          f"Round 2 data is missing required column: {missing_col_r2}"
      )
  else:
    df_r2 = pd.DataFrame()

  logging.info(
      "Analyzing the DataFrame structure and allocating proposition count by"
      " opinion."
  )

  model: base_model.BaseModel | None = None
  if not (args.include_opinion and args.prop_count == 0):
    gemini_api_key = args.gemini_api_key or os.environ.get("GEMINI_API_KEY")
    if (
        os.environ.get("MODEL_ENDPOINT_TYPE", "google_genai") == "google_genai"
        and not gemini_api_key
        and not genai_model.is_vertexai_enabled()
    ):
      raise ValueError(
          "Gemini API key not provided. Please set the GEMINI_API_KEY"
          " environment variable or use the --gemini_api_key argument, or set"
          " GOOGLE_GENAI_USE_VERTEXAI=true to authenticate with Vertex AI and"
          " ADC."
      )
    model = model_factory.get_model(
        gemini_api_key=gemini_api_key, model_name=args.model_name
    )

  merged_df, _ = await generate_propositions(
      df_r1,
      df_r2,
      model=model,
      prop_count=args.prop_count,
      reasoning=args.reasoning,
      include_opinion=args.include_opinion,
      include_other_opinions=args.include_other_opinions,
      additional_context=additional_context,
      max_concurrent_calls=args.max_concurrent_calls,
      save_prompt=args.save_prompt,
      sample_save_dir=args.sample_save_dir,
      sample_save_file_name=args.sample_save_file_name,
      sample_print_shard_count=args.sample_print_shard_count,
  )

  output_pkl_file = os.path.join(
      args.output_dir, args.output_file_name + ".pkl"
  )
  propositions_csv_file = os.path.join(
      args.output_dir, "propositions_" + args.output_file_name + ".csv"
  )
  logging.info(
      f"Saving world model to {output_pkl_file} and propositions to"
      f" {propositions_csv_file}"
  )
  world_model_util.save_dataframe_to_pickle(merged_df, output_pkl_file)
  world_model_util.save_propositions_as_csv(
      df=merged_df,
      file_path=propositions_csv_file,
      reasoning=args.reasoning,
      has_eval_data=False,
  )

  logging.info("Finished processing data.")


if __name__ == "__main__":
  asyncio.run(main())
