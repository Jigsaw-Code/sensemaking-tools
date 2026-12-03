#!/usr/bin/env bash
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
#
# Track A (Create): Public Goal Discovery, Playoff Bracket & Schulze-PAV Ranking.
#
# Executes the end-to-end public goals workflow from a two-column survey CSV
# (`participant_id`, `survey_text`):
#   1. Categorize open-text responses into nested topics, opinions, and quotes.
#   2. Generate candidate public goal propositions per opinion.
#   3. Run the opinion -> topic playoff bracket, semantic deduplication, and
#      nuanced goal synthesis (`src.proposition_refinement.main`).
#   4. Export the top deduplicated per-topic goals to CSV (`src.world_model.main`).
#   5. Run a final cross-topic Simulated Jury + Schulze-PAV ranking
#      (`src.simulated_jury.main`).
#
# Usage:
#   bash src/workflows/predictive_agreement/run_public_goals.sh \
#     --input_csv /path/to/survey_responses.csv \
#     --output_dir /path/to/public_goals_run

set -euo pipefail

INPUT_CSV=""
OUTPUT_DIR=""
ADDITIONAL_CONTEXT_FILE=""
JURY_CONTEXT_FILE=""
PROP_COUNT="5"
PROPOSITIONS_PER_OPINION="3"
FINAL_PROPOSITIONS_PER_TOPIC="3"
DEDUPLICATION_METHOD="rank_filling"
EXPORT_QUERY="selected_by_topic"
GROUP_BY=""

CATEGORIZATION_MODEL="gemini-3.5-flash"
PROPOSITION_MODEL="gemini-3.5-flash"
REFINEMENT_MODEL="gemini-3.5-flash"
JURY_MODEL="gemini-3.5-flash-lite"
JURY_SIZE="1.0"
MAX_CONCURRENT_CALLS="50"
GEMINI_API_KEY_ARG="${GEMINI_API_KEY:-}"

usage() {
  cat >&2 <<EOF
Usage: $0 \\
  --input_csv <survey_responses.csv> \\
  --output_dir <run_dir> \\
  [--additional_context_file <context.md>] \\
  [--jury_context_file <jury_context.md>] \\
  [--prop_count 5] \\
  [--propositions_per_opinion 3] \\
  [--final_propositions_per_topic 3] \\
  [--deduplication_method rank_filling|topic_based] \\
  [--export_query selected_by_topic|selected_propositions] \\
  [--group_by <optional_category_column>] \\
  [--categorization_model gemini-3.5-flash] \\
  [--proposition_model gemini-3.5-flash] \\
  [--refinement_model gemini-3.5-flash] \\
  [--jury_model gemini-3.5-flash-lite] \\
  [--jury_size 1.0] \\
  [--max_concurrent_calls 50] \\
  [--gemini_api_key <key>]
EOF
}

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --input_csv) INPUT_CSV="$2"; shift ;;
    --output_dir) OUTPUT_DIR="$2"; shift ;;
    --additional_context_file) ADDITIONAL_CONTEXT_FILE="$2"; shift ;;
    --jury_context_file) JURY_CONTEXT_FILE="$2"; shift ;;
    --prop_count) PROP_COUNT="$2"; shift ;;
    --propositions_per_opinion) PROPOSITIONS_PER_OPINION="$2"; shift ;;
    --final_propositions_per_topic) FINAL_PROPOSITIONS_PER_TOPIC="$2"; shift ;;
    --deduplication_method) DEDUPLICATION_METHOD="$2"; shift ;;
    --export_query) EXPORT_QUERY="$2"; shift ;;
    --group_by) GROUP_BY="$2"; shift ;;
    --categorization_model) CATEGORIZATION_MODEL="$2"; shift ;;
    --proposition_model) PROPOSITION_MODEL="$2"; shift ;;
    --refinement_model) REFINEMENT_MODEL="$2"; shift ;;
    --jury_model) JURY_MODEL="$2"; shift ;;
    --jury_size) JURY_SIZE="$2"; shift ;;
    --max_concurrent_calls) MAX_CONCURRENT_CALLS="$2"; shift ;;
    --gemini_api_key) GEMINI_API_KEY_ARG="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown parameter: $1" >&2; usage; exit 1 ;;
  esac
  shift
done

if [[ -z "${INPUT_CSV}" || -z "${OUTPUT_DIR}" ]]; then
  usage
  exit 1
fi

if [[ ! -f "${INPUT_CSV}" ]]; then
  echo "Error: Input CSV not found: ${INPUT_CSV}" >&2
  exit 1
fi

if [[ -z "${GEMINI_API_KEY_ARG}" ]]; then
  echo "Error: Provide --gemini_api_key or set GEMINI_API_KEY." >&2
  exit 1
fi

export GEMINI_API_KEY="${GEMINI_API_KEY_ARG}"

CATEGORIZED_DIR="${OUTPUT_DIR}/01_categorized"
PROPOSITIONS_DIR="${OUTPUT_DIR}/02_propositions"
REFINED_DIR="${OUTPUT_DIR}/03_refined_world_model"
EXPORT_DIR="${OUTPUT_DIR}/04_selected_goals"
JURY_DIR="${OUTPUT_DIR}/05_simulated_jury"

mkdir -p \
  "${CATEGORIZED_DIR}" \
  "${PROPOSITIONS_DIR}" \
  "${REFINED_DIR}" \
  "${EXPORT_DIR}" \
  "${JURY_DIR}"

ADDITIONAL_CONTEXT_FLAGS=()
if [[ -n "${ADDITIONAL_CONTEXT_FILE}" ]]; then
  ADDITIONAL_CONTEXT_FLAGS=(
    --additional_context_file "${ADDITIONAL_CONTEXT_FILE}"
  )
fi

REFINER_JURY_CONTEXT_FLAGS=()
JURY_CONTEXT_FLAGS=()
if [[ -n "${JURY_CONTEXT_FILE}" ]]; then
  REFINER_JURY_CONTEXT_FLAGS=(
    --additional_jury_context_file "${JURY_CONTEXT_FILE}"
  )
  JURY_CONTEXT_FLAGS=(--additional_context_file "${JURY_CONTEXT_FILE}")
fi

GROUP_BY_FLAGS=()
if [[ -n "${GROUP_BY}" ]]; then
  GROUP_BY_FLAGS=(--group_by "${GROUP_BY}")
fi

echo "[Stage 1/5] Categorizing open-text responses..."
python3 -m src.categorization_runner \
  --input_file "${INPUT_CSV}" \
  --output_dir "${CATEGORIZED_DIR}" \
  --model_name "${CATEGORIZATION_MODEL}" \
  --gemini_api_key "${GEMINI_API_KEY_ARG}" \
  --max_concurrent_calls "${MAX_CONCURRENT_CALLS}" \
  ${ADDITIONAL_CONTEXT_FLAGS[@]+"${ADDITIONAL_CONTEXT_FLAGS[@]}"}

echo "[Stage 2/5] Generating candidate public goal propositions..."
python3 -m src.propositions.proposition_generator \
  --r1_input_file "${CATEGORIZED_DIR}/categorized_without_other_filtered.csv" \
  --output_dir "${PROPOSITIONS_DIR}" \
  --output_file_name "public_goals_world_model" \
  --prop_count "${PROP_COUNT}" \
  --model_name "${PROPOSITION_MODEL}" \
  --gemini_api_key "${GEMINI_API_KEY_ARG}" \
  --no-include_opinion \
  ${ADDITIONAL_CONTEXT_FLAGS[@]+"${ADDITIONAL_CONTEXT_FLAGS[@]}"}

echo "[Stage 3/5] Running opinion -> topic playoff bracket & semantic deduplication..."
python3 -m src.proposition_refinement.main \
  --input_pkl "${PROPOSITIONS_DIR}/public_goals_world_model.pkl" \
  --output_pkl "${REFINED_DIR}/refined_world_model.pkl" \
  --propositions_per_opinion "${PROPOSITIONS_PER_OPINION}" \
  --final_propositions_per_topic "${FINAL_PROPOSITIONS_PER_TOPIC}" \
  --deduplication_method "${DEDUPLICATION_METHOD}" \
  --run_pav_selection \
  --approval_batch_size 1 \
  --jury_size "${JURY_SIZE}" \
  --simulated_jury_model_name "${JURY_MODEL}" \
  --nuanced_propositions_model_name "${REFINEMENT_MODEL}" \
  --gemini_api_key "${GEMINI_API_KEY_ARG}" \
  ${ADDITIONAL_CONTEXT_FLAGS[@]+"${ADDITIONAL_CONTEXT_FLAGS[@]}"} \
  ${REFINER_JURY_CONTEXT_FLAGS[@]+"${REFINER_JURY_CONTEXT_FLAGS[@]}"}

echo "[Stage 4/5] Exporting selected public goals to CSV..."
python3 -m src.world_model.main \
  "${REFINED_DIR}/refined_world_model.pkl" \
  --query "${EXPORT_QUERY}" \
  --top_n_topic "${FINAL_PROPOSITIONS_PER_TOPIC}" \
  --output_format csv \
  > "${EXPORT_DIR}/selected_goals.csv"

echo "[Stage 5/5] Running final cross-topic Simulated Jury + Schulze-PAV ranking..."
python3 -m src.simulated_jury.main \
  --participants_csv "${INPUT_CSV}" \
  --statements_csv "${EXPORT_DIR}/selected_goals.csv" \
  --statement_column proposition \
  --output_csv "${JURY_DIR}/goals_schulze_pav_results.csv" \
  --output_approval_matrix_csv "${JURY_DIR}/goals_approval_matrix.csv" \
  --model_name "${JURY_MODEL}" \
  --gemini_api_key "${GEMINI_API_KEY_ARG}" \
  --voting_mode schulze_pav \
  --approval_scale agree_disagree_neither \
  --approval_batch_size 1 \
  --jury_size "${JURY_SIZE}" \
  --max_concurrent_calls "${MAX_CONCURRENT_CALLS}" \
  ${GROUP_BY_FLAGS[@]+"${GROUP_BY_FLAGS[@]}"} \
  ${JURY_CONTEXT_FLAGS[@]+"${JURY_CONTEXT_FLAGS[@]}"}

echo "Public goals pipeline completed. Outputs in ${OUTPUT_DIR}."
