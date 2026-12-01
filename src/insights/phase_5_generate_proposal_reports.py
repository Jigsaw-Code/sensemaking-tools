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

"""Composes proposal reports from verified insights and Phase 2 quotes.

Example usage:
python3 -m src.insights.phase_5_generate_proposal_reports \
  --insights_csv <phase_4_verified_insights.csv> \
  --deep_research_csv <phase_2_deep_research.csv> \
  --data_commons_csv <phase_2_data_commons_research.csv> \
  --file_agent_csv <phase_2_file_agent_research.csv> \
  --output_csv <phase_5_proposal_reports.csv> \
  --config <config.json> \
  --gemini_api_key <gemini_api_key>
"""

import argparse
import asyncio
import os

from src.insights import insights_prompts
from src.insights import phase_3_generate_structured_insights
import pandas as pd
from src.models import genai_model


async def main(args: argparse.Namespace) -> pd.DataFrame:
  """Composes proposal reports from verified insights and writes output CSV.

  Args:
    args: Parsed command-line arguments from `get_args`.

  Returns:
    The composed proposal reports DataFrame written to `args.output_csv`.
  """
  config = insights_prompts.load_config(args.config)
  model = genai_model.GenaiModel(
      model_name=args.model_name,
      gemini_api_key=args.gemini_api_key,
  )
  research_df = phase_3_generate_structured_insights.load_research_inputs(
      phase_3_generate_structured_insights.collect_research_inputs(args)
  )
  insights_df = pd.read_csv(args.insights_csv)
  print(f"Loaded {len(insights_df)} verified insights from {args.insights_csv}")
  return await phase_3_generate_structured_insights.run_reports_stage(
      args,
      config,
      model,
      research_df,
      insights_df,
      reports_csv=args.output_csv,
      checkpoint_file=f"{args.output_csv}.checkpoint.jsonl",
  )


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
  """Parses command-line arguments.

  Args:
    argv: Arguments to parse; defaults to `sys.argv[1:]`.

  Returns:
    The parsed arguments.
  """
  parser = argparse.ArgumentParser(
      description=(
          "Composes proposal reports from verified insights and Phase 2"
          " research CSVs."
      )
  )
  parser.add_argument(
      "--insights_csv",
      required=True,
      help="Path to the verified insights CSV (from Phase 4).",
  )
  parser.add_argument(
      "--deep_research_csv",
      action="append",
      default=[],
      help=(
          "Deep Research CSV(s). Repeat the flag or separate paths with commas."
      ),
  )
  parser.add_argument(
      "--data_commons_csv",
      action="append",
      default=[],
      help=(
          "Data Commons CSV(s). Repeat the flag or separate paths with commas."
      ),
  )
  parser.add_argument(
      "--file_agent_csv",
      action="append",
      default=[],
      help="File Agent CSV(s). Repeat the flag or separate paths with commas.",
  )
  parser.add_argument(
      "--output_csv",
      required=True,
      help="Path to save the composed proposal reports CSV.",
  )
  parser.add_argument(
      "--config",
      default="",
      help="Optional path to the pipeline config JSON.",
  )
  parser.add_argument(
      "--gemini_api_key",
      required=False,
      default=os.environ.get("GEMINI_API_KEY", ""),
      help="Google AI Studio API Key.",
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
      default=10,
      help="Maximum number of concurrent LLM API calls. Default: 10.",
  )
  return parser.parse_args(argv)


if __name__ == "__main__":
  asyncio.run(main(get_args()))
