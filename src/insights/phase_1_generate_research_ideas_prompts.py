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

"""
Creates prompts for research tasks from a CSV containing quotes or rows
categorized by topic and a target proposal column.

Jurisdiction context and the available local files and tools are read from
the pipeline config given by `--config` (see `insights_prompts.load_config`).

Example usage:
python3 -m src.insights.phase_1_generate_research_ideas_prompts \
  --input_csv categorized_without_other_filtered.csv \
  --output_csv <output_csv> \
  --proposal_column proposal \
  --config <config.json> \
  --gemini_api_key <gemini_api_key>
"""

import argparse
import asyncio
import json
import os
import pandas as pd

from src.models import genai_model
from src.insights import insights_prompts


def validate_proposal_column(df: pd.DataFrame, proposal_column: str) -> None:
  """Validates that the target proposal column exists in the DataFrame."""
  if proposal_column not in df.columns:
    raise ValueError(
        f"Input CSV must contain the specified proposal column '{proposal_column}'."
    )


async def generate_research_ideas_prompts(
    config: insights_prompts.Config,
    topic_proposal_df: pd.DataFrame,
    model: genai_model.GenaiModel,
    max_concurrent_calls: int | None = None,
) -> pd.Series:
  """Generates research ideas prompts for grouped topics and proposals."""
  prompt_objs = []
  for _, row in topic_proposal_df.iterrows():
    topic = row["topic"]
    proposal = row["proposal"]
    quotes_val = row.get("quotes", "[]")
    quotes = json.loads(quotes_val) if isinstance(quotes_val, str) else quotes_val
    prompt_objs.append({
        "prompt": insights_prompts.get_research_ideas_prompt(
            config,
            topic=topic,
            proposal=proposal,
            quotes=quotes,
        ),
        "topic": topic,
        "proposal": proposal,
    })
  response_df = await insights_prompts.generate_text_in_parallel(
      model, prompt_objs, max_concurrent_calls=max_concurrent_calls
  )
  return response_df["result"]


async def main(args):
  config = insights_prompts.load_config(args.config)
  model = genai_model.GenaiModel(
      model_name=args.model_name,
      gemini_api_key=args.gemini_api_key,
  )

  # Input CSV can have 1 row per quote or 1 row per proposal
  all_quotes_df = pd.read_csv(args.input_csv)
  validate_proposal_column(all_quotes_df, args.proposal_column)

  if args.proposal_column != "proposal":
    all_quotes_df = all_quotes_df.copy()
    all_quotes_df["proposal"] = all_quotes_df[args.proposal_column]

  # Group quotes by topic then proposal, aggregating quotes if available.
  if "quote" in all_quotes_df.columns:
    topic_proposal_df = (
        all_quotes_df.groupby(["topic", "proposal"])
        .agg({"quote": lambda s: json.dumps(list(s))})
        .reset_index()
        .rename(columns={"quote": "quotes"})
    )
  else:
    topic_proposal_df = (
        all_quotes_df[["topic", "proposal"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    topic_proposal_df["quotes"] = "[]"

  topic_proposal_df["research_ideas_prompt"] = (
      await generate_research_ideas_prompts(
          config,
          topic_proposal_df,
          model,
          max_concurrent_calls=args.concurrency,
      )
  )

  topic_proposal_df.to_csv(args.output_csv, index=False)
  print(f"Successfully processed. Output written to {args.output_csv}")


def get_args():
  """Parses command-line arguments."""
  parser = argparse.ArgumentParser(
      description="Generates research prompts for a CSV of categorized proposals."
  )
  parser.add_argument(
      "--input_csv",
      required=True,
      help="Path to the input CSV file.",
  )
  parser.add_argument(
      "--output_csv", required=True, help="Path to save the output CSV file."
  )
  parser.add_argument(
      "--proposal_column",
      type=str,
      required=True,
      help="Name of the column in --input_csv containing the proposal text.",
  )
  parser.add_argument(
      "--config",
      default="",
      help="Optional path to the pipeline config JSON.",
  )
  parser.add_argument(
      "--gemini_api_key",
      required=False,
      help=(
          "Google AI Studio API Key. If not provided, uses GEMINI_API_KEY env"
          " var."
      ),
  )
  parser.add_argument(
      "--model_name",
      type=str,
      default="gemini-3.8-flash",
      help="The name of the AI model to use. Default: gemini-3.8-flash.",
  )
  parser.add_argument(
      "--concurrency",
      type=int,
      default=None,
      help="Maximum number of concurrent API calls.",
  )
  return parser.parse_args()


if __name__ == "__main__":
  asyncio.run(main(get_args()))
