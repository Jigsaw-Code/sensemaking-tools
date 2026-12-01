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

"""Runs the File Agent using prompts from a CSV.

Example usage:
python3 -m src.insights.phase_2_run_file_agent \
  --input_csv <input_csv> \
  --output_csv <output_csv> \
  --config <config.json> \
  --gcp_project <gcp_project>

Input CSV must contain `topic`, `proposal`, and `research_ideas_prompt`.
The pipeline config given by `--config` supplies `gcs_folder_path`,
`file_sources` (each entry with non-empty `description` and `source_url`),
and optional `tools`.

If the File Agent configuration is absent or incomplete (empty
`file_sources`, empty `gcs_folder_path`, empty `description` or `source_url`,
or omitted `--gcp_project`), the script logs a warning explaining why, writes
`--output_csv` with empty `research_output` and `status="skipped"`, and exits
without calling GCS or Google Cloud Managed Agents. When configuration is complete, a malformed
`gcs_folder_path` raises `ValueError` and any declared file missing under
`<gcs_folder_path>sources/` raises `FileNotFoundError`.

Before submitting interactions, each configured file is staged server-side from
`<gcs_folder_path>sources/<name>` to `<gcs_folder_path>runs/<run_id>/data/<name>`,
which is mounted read-write at `DATA_DIR` inside each Managed Agents remote
sandbox, and `<gcs_folder_path>runs/<run_id>/work/` is mounted at
`SANDBOX_WORK_ROOT`.

If `--output_csv` already exists with matching row count, completed rows (with
non-empty `research_output`) are kept, incomplete rows reuse any existing
`interaction_id` and `run_id` rather than launching duplicate jobs.

Output CSV contains the original columns plus `interaction_id`, `run_id`,
`sandbox_work_dir`, `research_output`, `status`, `error`, and `source`
(`file_agent`).
"""

import argparse
import concurrent.futures
import logging
import os
import time
import uuid

from src.insights import insights_prompts
from src.insights import prepare_file_sources
from google import genai
from google.cloud import storage
from google.genai import types
import pandas as pd
import tqdm

# Attempts per Interactions API request, including the first. The client
# retries transient errors (408, 429, 5xx) with exponential backoff.
MAX_REQUEST_ATTEMPTS = 5
# Seconds between polls of a running File Agent interaction.
POLL_INTERVAL_SECONDS = 15

# Remote sandbox root directory backed by `<gcs_folder_path>runs/<run_id>/work/`.
# Row `i` runs with `sandbox_work_dir = f"{SANDBOX_WORK_ROOT}/row_{i}"`.
SANDBOX_WORK_ROOT = "/workspace/runs"

# Subfolder layout under `config.gcs_folder_path` for one pipeline run. For
# example, with `config.gcs_folder_path = "gs://city-bucket/springfield/"` and
# `run_id = "20261112_210000_ab12cd34"`:
#   sources/                      canonical inputs uploaded by prepare_file_sources
#   runs/<run_id>/data/           snapshot copied per run, mounted at DATA_DIR
#   runs/<run_id>/work/.keep      placeholder so work/ mounts at SANDBOX_WORK_ROOT
RUNS_DIR = "runs"
RUN_DATA_DIR = "data"
RUN_WORK_DIR = "work"
WORK_KEEP_OBJECT = ".keep"

TERMINAL_ERROR_STATUSES = (
    "failed",
    "cancelled",
    "incomplete",
    "budget_exceeded",
)

REQUIRED_INPUT_COLUMNS = ("topic", "proposal", "research_ideas_prompt")


def get_skip_reason(config: insights_prompts.Config, gcp_project: str) -> str:
  """Returns why the File Agent is not configured to run, or empty string.

  Args:
    config: The loaded pipeline configuration.
    gcp_project: Google Cloud project ID passed via `--gcp_project`.

  Returns:
    A human-readable skip reason when `file_sources`, `gcs_folder_path`, file
    metadata (`description` / `source_url`), or `--gcp_project` is empty, or
    an empty string when all prerequisites are populated.
  """
  if not config.file_sources:
    return "no file_sources configured in the pipeline config."
  if not config.gcs_folder_path:
    return "no gcs_folder_path configured in the pipeline config."
  incomplete = []
  for name, entry in config.file_sources.items():
    if not entry["description"] or not entry["source_url"]:
      incomplete.append(name)
  if incomplete:
    return (
        "file_sources entries missing description or source_url: "
        + ", ".join(incomplete)
        + "."
    )
  if not gcp_project:
    return "--gcp_project is not set."
  return ""


def stage_run_files(
    storage_client: storage.Client,
    config: insights_prompts.Config,
    run_id: str,
) -> tuple[str, str]:
  """Stages configured GCS source files and the work folder for one run.

  Verifies every file in `config.file_sources` exists under
  `<gcs_folder_path>sources/` before copying anything to `runs/<run_id>/data/`,
  then writes an empty placeholder object under `runs/<run_id>/work/`.

  Args:
    storage_client: Cloud Storage client with access to the target bucket.
    config: Validated pipeline configuration.
    run_id: Identifier isolating this run's GCS folders.

  Returns:
    A tuple `(data_gcs_uri, work_gcs_uri)`, each ending with `/`.

  Raises:
    FileNotFoundError: If one or more configured files are missing in GCS.
  """
  bucket_name, base_path = prepare_file_sources.parse_gcs_folder_path(
      config.gcs_folder_path
  )
  bucket = storage_client.bucket(bucket_name)

  source_blobs = []
  missing = []
  for name in config.file_sources:
    file_name = os.path.basename(name)
    source_object = f"{base_path}{prepare_file_sources.SOURCES_DIR}/{file_name}"
    source_blob = bucket.blob(source_object)
    if not source_blob.exists():
      missing.append(
          f"{prepare_file_sources.GCS_PREFIX}{bucket_name}/{source_object}"
      )
    else:
      source_blobs.append((file_name, source_blob))

  if missing:
    raise FileNotFoundError("Missing GCS source file(s): " + ", ".join(missing))

  run_data_prefix = f"{base_path}{RUNS_DIR}/{run_id}/{RUN_DATA_DIR}/"
  run_work_prefix = f"{base_path}{RUNS_DIR}/{run_id}/{RUN_WORK_DIR}/"
  for file_name, source_blob in source_blobs:
    bucket.copy_blob(
        source_blob, bucket, new_name=f"{run_data_prefix}{file_name}"
    )
  bucket.blob(f"{run_work_prefix}{WORK_KEEP_OBJECT}").upload_from_string(b"")

  gcs_root = f"{prepare_file_sources.GCS_PREFIX}{bucket_name}/"
  return f"{gcs_root}{run_data_prefix}", f"{gcs_root}{run_work_prefix}"


def build_sandbox_environment(data_gcs_uri: str, work_gcs_uri: str) -> dict:
  """Builds the Managed Agents remote sandbox environment configuration."""
  return {
      "type": "remote",
      "sources": [
          {
              "type": "gcs",
              "source": data_gcs_uri,
              "target": insights_prompts.DATA_DIR,
          },
          {
              "type": "gcs",
              "source": work_gcs_uri,
              "target": SANDBOX_WORK_ROOT,
          },
      ],
      "network": {"allowlist": [{"domain": "*"}]},
  }


def ran_sandbox_command(interaction) -> bool:
  """Whether any `run_command` tool call completed with exit code 0.

  The File Agent inspects the mounted files in `DATA_DIR` by running commands
  in its remote sandbox (`FunctionResultStep` with `name == "run_command"`
  and `result.ExitCode == 0`). `FunctionResultStep.is_error` remains `None`
  when a command exits non-zero, and `FunctionResultStep.result` is a union
  (`FunctionResultStepResult | list | str`), so `ExitCode` is read from
  `step.result`.

  Args:
    interaction: A completed interaction returned by the Interactions API.

  Returns:
    True if at least one `run_command` call exited with code 0.
  """
  for step in interaction.steps or []:
    if (
        step.type == "function_result"
        and step.name == "run_command"
        and not step.is_error
        and getattr(step.result, "ExitCode", None) == 0
    ):
      return True
  return False


def process_single_file_agent_row(
    config: insights_prompts.Config,
    index: int,
    topic: str,
    proposal: str,
    research_ideas_prompt: str,
    interaction_id: str,
    environment: dict,
    client: genai.Client,
    file_agent: str,
    timeout_seconds: int,
) -> tuple[int, str, str, str, str, str]:
  """Runs or resumes one File Agent task and returns the row result tuple.

  Submits a new background interaction when `interaction_id` is empty, then
  polls until terminal status. Exceptions are caught per row so remaining rows
  continue running.

  Args:
    config: The pipeline configuration.
    index: Zero-based row index, used to isolate `sandbox_work_dir`.
    topic: Proposal topic.
    proposal: Proposal text.
    research_ideas_prompt: Phase 1 research ideas prompt for this proposal.
    interaction_id: Existing interaction ID to resume, or empty string.
    environment: Managed Agents remote sandbox configuration dict.
    client: Configured Google Cloud GenAI client.
    file_agent: File Agent name passed to the Interactions API.
    timeout_seconds: Maximum polling duration in seconds.

  Returns:
    Tuple `(index, interaction_id, output_text, sandbox_work_dir, status,
    error)`. On failure `output_text` is empty.
  """
  sandbox_work_dir = f"{SANDBOX_WORK_ROOT}/row_{index}"
  try:
    if not interaction_id:
      prompt = insights_prompts.get_file_agent_prompt(
          config,
          topic=topic,
          proposal=proposal,
          sandbox_work_dir=sandbox_work_dir,
          research_ideas_prompt=research_ideas_prompt,
      )
      interaction = client.interactions.create(
          input=prompt,
          agent=file_agent,
          background=True,
          tools=[{"type": "code_execution"}],
          environment=environment,
      )
      interaction_id = interaction.id

    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
      interaction = client.interactions.get(interaction_id)
      if interaction.status == "completed":
        if not ran_sandbox_command(interaction):
          return (
              index,
              interaction_id,
              "",
              sandbox_work_dir,
              "failed",
              (
                  "File Agent completed without running any successful sandbox"
                  " command."
              ),
          )
        output_text = interaction.output_text
        if not output_text or not output_text.strip():
          return (
              index,
              interaction_id,
              "",
              sandbox_work_dir,
              "failed",
              "File Agent completed with empty output.",
          )
        return (
            index,
            interaction_id,
            output_text,
            sandbox_work_dir,
            "completed",
            "",
        )
      if interaction.status in TERMINAL_ERROR_STATUSES:
        return (
            index,
            interaction_id,
            "",
            sandbox_work_dir,
            interaction.status,
            f"File Agent ended with status {interaction.status!r}.",
        )
      time.sleep(POLL_INTERVAL_SECONDS)
  except Exception as e:  # pylint: disable=broad-exception-caught
    # Isolates a failing row so remaining rows keep running and checkpoint.
    logging.error("File Agent failed for row %d: %s", index, e)
    return index, interaction_id, "", sandbox_work_dir, "failed", str(e)

  return (
      index,
      interaction_id,
      "",
      sandbox_work_dir,
      "failed",
      f"File Agent timed out after {timeout_seconds} seconds.",
  )


def main(args: argparse.Namespace) -> None:
  """Runs the File Agent across all incomplete rows of `--input_csv`."""
  logging.basicConfig(
      level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
  )

  df = pd.read_csv(args.input_csv)
  missing_columns = [
      col for col in REQUIRED_INPUT_COLUMNS if col not in df.columns
  ]
  if missing_columns:
    raise ValueError(
        "Input CSV missing required column(s): " + ", ".join(missing_columns)
    )
  input_cols = list(REQUIRED_INPUT_COLUMNS)
  df[input_cols] = df[input_cols].fillna("")

  result_columns = [
      "interaction_id",
      "run_id",
      "sandbox_work_dir",
      "research_output",
      "status",
      "error",
  ]
  for col in result_columns:
    if col not in df.columns:
      df[col] = ""
  df["source"] = "file_agent"

  if os.path.exists(args.output_csv):
    existing_df = pd.read_csv(args.output_csv)
    if len(existing_df) == len(df):
      for col in result_columns:
        if col in existing_df.columns:
          df[col] = existing_df[col]

  # Empty CSV cells load as NaN; use "" so missing values are always falsy.
  df[result_columns] = df[result_columns].fillna("")

  already_done = 0
  for val in df["research_output"]:
    if val:
      already_done += 1
  if already_done == len(df):
    logging.info("All %d rows already completed; skipping staging.", len(df))
    df.to_csv(args.output_csv, index=False)
    return

  config = insights_prompts.load_config(args.config)
  skip_reason = get_skip_reason(config, args.gcp_project)
  if skip_reason:
    logging.warning("Skipping File Agent: %s", skip_reason)
    df.loc[df["research_output"] == "", "status"] = "skipped"
    df.to_csv(args.output_csv, index=False)
    return

  run_id = ""
  for val in df["run_id"]:
    if val:
      run_id = val
      break
  if not run_id:
    run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
  df["run_id"] = run_id

  data_gcs_uri, work_gcs_uri = stage_run_files(storage.Client(), config, run_id)
  environment = build_sandbox_environment(data_gcs_uri, work_gcs_uri)
  client = genai.Client(
      vertexai=True,
      project=args.gcp_project,
      location=args.gcp_location,
      http_options=types.HttpOptions(
          retry_options=types.HttpRetryOptions(attempts=MAX_REQUEST_ATTEMPTS)
      ),
  )

  logging.info(
      "Starting File Agent run %s for %d rows with max concurrency %d"
      " (%d/%d already completed)...",
      run_id,
      len(df),
      args.max_concurrency,
      already_done,
      len(df),
  )

  futures = []
  pbar = tqdm.tqdm(
      total=len(df), initial=already_done, desc="File Agent Progress"
  )
  with concurrent.futures.ThreadPoolExecutor(
      max_workers=args.max_concurrency
  ) as executor:
    for i, row in df.reset_index(drop=True).iterrows():
      if row["research_output"]:
        continue
      futures.append(
          executor.submit(
              process_single_file_agent_row,
              config,
              i,
              row["topic"],
              row["proposal"],
              row["research_ideas_prompt"],
              row["interaction_id"],
              environment,
              client,
              args.file_agent,
              args.timeout_seconds,
          )
      )

    for future in concurrent.futures.as_completed(futures):
      (
          idx,
          interaction_id,
          output_text,
          sandbox_work_dir,
          status,
          error,
      ) = future.result()
      df.at[idx, "interaction_id"] = interaction_id
      df.at[idx, "sandbox_work_dir"] = sandbox_work_dir
      df.at[idx, "research_output"] = output_text
      df.at[idx, "status"] = status
      df.at[idx, "error"] = error
      pbar.update(1)
      df.to_csv(args.output_csv, index=False)

  pbar.close()
  logging.info("Successfully processed. Output written to %s", args.output_csv)


def get_args() -> argparse.Namespace:
  """Parses command-line arguments."""
  parser = argparse.ArgumentParser(
      description="Run the File Agent on topic and proposal pairs."
  )
  parser.add_argument(
      "--input_csv", required=True, help="Path to the input CSV file."
  )
  parser.add_argument(
      "--output_csv", required=True, help="Path to save the output CSV file."
  )
  parser.add_argument(
      "--config",
      default="",
      help="Optional path to the pipeline config JSON.",
  )
  parser.add_argument(
      "--gcp_project",
      default="",
      help=(
          "GCP project ID used for Google Cloud Managed Agents File Agent"
          " interactions. Omit to skip the File Agent with a warning."
      ),
  )
  parser.add_argument(
      "--gcp_location",
      default="global",
      help=(
          "Google Cloud location for Managed Agents File Agent interactions."
          " Default: global."
      ),
  )
  parser.add_argument(
      "--file_agent",
      default="antigravity-preview-05-2026",
      help=(
          "Name of the Gemini File Agent. Default: antigravity-preview-05-2026."
      ),
  )
  parser.add_argument(
      "--timeout_seconds",
      type=int,
      default=2700,
      help=(
          "Seconds to wait for one File Agent interaction before timing out."
          " Default: 2700."
      ),
  )
  parser.add_argument(
      "--max_concurrency",
      type=int,
      default=5,
      help="Maximum concurrent File Agent workers. Default: 5.",
  )
  return parser.parse_args()


if __name__ == "__main__":
  main(get_args())
