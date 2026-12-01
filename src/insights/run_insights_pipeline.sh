#!/bin/bash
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


set -e  # exit on failures without echoing credentials (avoid -x).

# Ensure we are in the root of the repo
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || (cd "$SCRIPT_DIR/../.." && pwd))"
cd "$REPO_ROOT" || exit 1

INPUT_CSV=""
OUTPUT_DIR=""
CONFIG=""
GCP_LOCATION="global"
PYTHON_BIN="python3"
MODEL_NAME="gemini-3.8-flash"
DR_AGENT="deep-research-preview-04-2026"
FILE_AGENT_MODEL_NAME="antigravity-preview-05-2026"
DC_MODEL_NAME="gemini-3.7-flash"
PROPOSAL_COLUMN="proposal"

usage() {
  echo "Usage: $0 --input_csv <path> --output_dir <dir> [options]"
  echo ""
  echo "Required environment variables:"
  echo "  GEMINI_API_KEY                  Gemini API key"
  echo ""
  echo "Optional environment variables:"
  echo "  DC_API_KEY                      Data Commons API key (required when data_commons.place_dcid is set)"
  echo "  GCP_PROJECT                     GCP project for File Agent and Managed Agents"
  echo ""
  echo "Required flags:"
  echo "  --input_csv <path>              Input CSV with topic and proposal columns"
  echo "  --output_dir <dir>              Directory for pipeline outputs"
  echo ""
  echo "Optional flags:"
  echo "  --config <path>                 Pipeline config JSON (omit for Deep Research only)"
  echo "  --gcp_location <location>       Google Cloud location for Managed Agents (default: global)"
  echo "  --proposal_column <col>         Input CSV proposal column (default: proposal)"
  echo "  --model_name <model>            Gemini model for Phases 1, 3, 4, 5 (default: gemini-3.8-flash)"
  echo "  --dr_agent <agent>              Deep Research agent (default: deep-research-preview-04-2026)"
  echo "  --dc_model_name <model>         Data Commons model (default: gemini-3.7-flash)"
  echo "  --file_agent_model_name <agent> File Agent and verification agent (default: antigravity-preview-05-2026)"
  echo "  --python_bin <path>             Python executable (default: python3)"
}

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --input_csv) INPUT_CSV="$2"; shift ;;
    --output_dir) OUTPUT_DIR="$2"; shift ;;
    --config) CONFIG="$2"; shift ;;
    --gcp_location) GCP_LOCATION="$2"; shift ;;
    --proposal_column) PROPOSAL_COLUMN="$2"; shift ;;
    --model_name) MODEL_NAME="$2"; shift ;;
    --dr_agent) DR_AGENT="$2"; shift ;;
    --dc_model_name) DC_MODEL_NAME="$2"; shift ;;
    --file_agent_model_name) FILE_AGENT_MODEL_NAME="$2"; shift ;;
    --python_bin) PYTHON_BIN="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown parameter passed: $1"; usage; exit 1 ;;
  esac
  shift
done

if [ -z "$INPUT_CSV" ] || [ -z "$OUTPUT_DIR" ]; then
  echo "Error: --input_csv and --output_dir are required."
  usage
  exit 1
fi

if [ -z "$GEMINI_API_KEY" ]; then
  echo "Error: GEMINI_API_KEY environment variable is required."
  exit 1
fi

# Pipeline config, passed to every phase via --config.
# Which steps run is decided by what the config declares:
#   - data_commons.place_dcid present                -> Data Commons runs
#   - file_sources + gcs_folder_path + GCP_PROJECT   -> File Agent runs
# Deep Research always runs.
if [ -n "$CONFIG" ]; then
  echo "Using config: $CONFIG"
else
  echo "No --config provided; running Deep Research only."
fi
read -r RUN_DATA_COMMONS RUN_FILE_AGENT < <("$PYTHON_BIN" - "$CONFIG" <<'EOF'
import sys
from src.insights import insights_prompts
config = insights_prompts.load_config(sys.argv[1])
print(
    int(bool(config.data_commons.get("place_dcid"))),
    int(bool(config.file_sources and config.gcs_folder_path)),
)
EOF
)
if [ "$RUN_DATA_COMMONS" -eq 1 ] && [ -z "$DC_API_KEY" ]; then
  echo "Error: DC_API_KEY environment variable is required when data_commons.place_dcid is set in config."
  exit 1
fi
if [ "$RUN_FILE_AGENT" -eq 1 ] && [ -z "$GCP_PROJECT" ]; then
  echo "Warning: file_sources and gcs_folder_path are configured, but GCP_PROJECT is unset; skipping File Agent."
  RUN_FILE_AGENT=0
fi
echo "Pathways: deep_research=1 data_commons=$RUN_DATA_COMMONS file_agent=$RUN_FILE_AGENT"

mkdir -p "$OUTPUT_DIR"

# Intermediate and final output files
PHASE_1_OUTPUT="${OUTPUT_DIR}/phase_1_prompts.csv"
PHASE_2_DEEP_OUTPUT="${OUTPUT_DIR}/phase_2_deep_research.csv"
PHASE_2_DC_OUTPUT="${OUTPUT_DIR}/phase_2_data_commons_research.csv"
PHASE_2_FILE_AGENT_OUTPUT="${OUTPUT_DIR}/phase_2_file_agent_research.csv"
PHASE_3_OUTPUT="${OUTPUT_DIR}/phase_3_structured_insights.csv"
PHASE_4_OUTPUT="${OUTPUT_DIR}/phase_4_verified_insights.csv"
PHASE_5_OUTPUT="${OUTPUT_DIR}/phase_5_proposal_reports.csv"

if [ -f "$PHASE_1_OUTPUT" ]; then
  echo "Phase 1 output already exists at $PHASE_1_OUTPUT, skipping generation."
else
  echo "Running Phase 1: Generating research ideas prompts..."
  "$PYTHON_BIN" -m src.insights.phase_1_generate_research_ideas_prompts \
    --input_csv "$INPUT_CSV" \
    --output_csv "$PHASE_1_OUTPUT" \
    --proposal_column "$PROPOSAL_COLUMN" \
    --config "$CONFIG" \
    --gemini_api_key "$GEMINI_API_KEY" \
    --model_name "$MODEL_NAME"
fi

# Deep Research natively skips already-completed rows and retries failed ones.
echo "Running Phase 2 (Pathway 1): Running Deep Research..."
"$PYTHON_BIN" -m src.insights.phase_2_run_deep_research \
  --input_csv "$PHASE_1_OUTPUT" \
  --output_csv "$PHASE_2_DEEP_OUTPUT" \
  --config "$CONFIG" \
  --gemini_api_key "$GEMINI_API_KEY" \
  --dr_agent "$DR_AGENT"

# Research CSV flags for Phases 3 and 5, one per pathway that ran.
RESEARCH_CSV_ARGS=(--deep_research_csv "$PHASE_2_DEEP_OUTPUT")

if [ "$RUN_DATA_COMMONS" -eq 1 ]; then
  if [ -f "$PHASE_2_DC_OUTPUT" ]; then
    echo "Phase 2 (Pathway 2) output already exists at $PHASE_2_DC_OUTPUT, skipping generation."
  else
    echo "Running Phase 2 (Pathway 2): Running Data Commons Research..."
    "$PYTHON_BIN" -m src.insights.phase_2_run_datacommons_research \
      --input_csv "$PHASE_1_OUTPUT" \
      --output_csv "$PHASE_2_DC_OUTPUT" \
      --config "$CONFIG" \
      --gemini_api_key "$GEMINI_API_KEY" \
      --model_name "$DC_MODEL_NAME" \
      --max_concurrency 2
  fi
  RESEARCH_CSV_ARGS+=(--data_commons_csv "$PHASE_2_DC_OUTPUT")
else
  echo "Skipping Phase 2 (Pathway 2): no data_commons place configured."
fi

FILE_AGENT_VERIFY_ARGS=()
if [ "$RUN_FILE_AGENT" -eq 1 ]; then
  # File Agent natively skips already-completed rows and resumes incomplete ones.
  echo "Running Phase 2 (Pathway 3): Running File Agent Research..."
  "$PYTHON_BIN" -m src.insights.phase_2_run_file_agent \
    --input_csv "$PHASE_1_OUTPUT" \
    --output_csv "$PHASE_2_FILE_AGENT_OUTPUT" \
    --config "$CONFIG" \
    --gcp_project "$GCP_PROJECT" \
    --gcp_location "$GCP_LOCATION" \
    --file_agent "$FILE_AGENT_MODEL_NAME"
  RESEARCH_CSV_ARGS+=(--file_agent_csv "$PHASE_2_FILE_AGENT_OUTPUT")
  FILE_AGENT_VERIFY_ARGS=(--file_agent_metadata_csv "$PHASE_2_FILE_AGENT_OUTPUT")
else
  echo "Skipping Phase 2 (Pathway 3): File Agent prerequisites not configured."
fi

if [ -f "$PHASE_3_OUTPUT" ]; then
  echo "Phase 3 insights output already exists at $PHASE_3_OUTPUT, skipping generation."
else
  echo "Running Phase 3: Generating structured insights..."
  "$PYTHON_BIN" -m src.insights.phase_3_generate_structured_insights \
    --stage insights \
    "${RESEARCH_CSV_ARGS[@]}" \
    --output_csv "$PHASE_3_OUTPUT" \
    --config "$CONFIG" \
    --gemini_api_key "$GEMINI_API_KEY" \
    --model_name "$MODEL_NAME"
fi

VERIFY_ARGS=(
  --input_csv "$PHASE_3_OUTPUT"
  --output_csv "$PHASE_4_OUTPUT"
  --config "$CONFIG"
  "${FILE_AGENT_VERIFY_ARGS[@]}"
  --gemini_api_key "$GEMINI_API_KEY"
  --model_name "$MODEL_NAME"
  --sandbox_agent "$FILE_AGENT_MODEL_NAME"
)
if [ -n "$GCP_PROJECT" ]; then
  VERIFY_ARGS+=(
    --gcp_project "$GCP_PROJECT"
    --gcp_location "$GCP_LOCATION"
  )
fi
echo "Running Phase 4: Verifying citation traces..."
"$PYTHON_BIN" -m src.insights.phase_4_verify_citations "${VERIFY_ARGS[@]}"

echo "Running Phase 5: Composing proposal reports from verified insights..."
"$PYTHON_BIN" -m src.insights.phase_5_generate_proposal_reports \
  --insights_csv "$PHASE_4_OUTPUT" \
  "${RESEARCH_CSV_ARGS[@]}" \
  --output_csv "$PHASE_5_OUTPUT" \
  --config "$CONFIG" \
  --gemini_api_key "$GEMINI_API_KEY" \
  --model_name "$MODEL_NAME"

echo "Pipeline complete. Results are in $OUTPUT_DIR"
