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
# Track B (Debate -> Rank): Actionable Proposal Refinement & MinMax Bridging.
#
# Composes core `src/` CLIs directly (no extra bridge scripts required):
#   - Transcript mode (`--transcript_txt`):
#       1. Summarize breakout room transcripts (`src.transcripts.summarize_rooms`).
#       2. Classify per-proposal stances (`src.transcripts.stance_classifier`).
#       3. Synthesize segment feedback dossiers for the full slate
#          (`src.transcripts.segment_synthesis --proposal_slate --output_dir`).
#   - Pre-built feedback mode (`--feedback_dir`):
#       Skips stages 1-3 and feeds existing `<proposal_id>.md` dossiers
#       directly into agentic refinement.
#   4. Refine proposals with optional local reference corpus and export both
#      JSON (for audits) and a flattened candidate CSV
#      (`src.proposition_refinement.agentic.refiner --output_dir --output_csv`).
#   5. Simplify baseline + refined proposals to plain English
#      (`src.proposition_simplification_runner`).
#   6. Evaluate candidates on a Simulated Jury with MinMax bridging and
#      per-segment approval rates (`src.simulated_jury.main`).
#
# Usage (from breakout transcripts):
#   bash src/workflows/predictive_agreement/run_actionable_proposals.sh \
#     --participants_csv /path/to/participants.csv \
#     --proposal_slate /path/to/proposal_slate.csv \
#     --transcript_txt /path/to/breakout_transcripts.txt \
#     --segment_columns "seg_dim_a_group_1,seg_dim_a_group_2" \
#     --segment_specs_json /path/to/segment_specs.json \
#     --output_dir /path/to/refinement_run
#
# Usage (from pre-built feedback dossiers):
#   bash src/workflows/predictive_agreement/run_actionable_proposals.sh \
#     --participants_csv /path/to/participants.csv \
#     --proposal_slate /path/to/proposal_slate.csv \
#     --feedback_dir /path/to/feedback_dossiers \
#     --segment_columns "seg_dim_a_group_1,seg_dim_a_group_2" \
#     --output_dir /path/to/refinement_run

set -euo pipefail

PARTICIPANTS_CSV=""
PROPOSAL_SLATE=""
OUTPUT_DIR=""
SEGMENT_COLUMNS_RAW=""
SEGMENT_SPECS_JSON=""
TRANSCRIPT_TXT=""
FEEDBACK_DIR=""
CORPUS_DIR=""
ADDITIONAL_CONTEXT_FILE=""
PARTICIPANT_ID_COLUMN="participant_id"
SYNTHESIS_STRUCTURE="worldview_synthesis"

TRANSCRIPT_MODEL="gemini-3.1-pro-preview"
STANCE_MODEL="gemini-3.7-flash"
SYNTHESIS_MODEL="gemini-3.5-flash-lite"
SYNTHESIS_CONCURRENCY="2"
REFINEMENT_MODEL="gemini-3.8-flash"
MIN_VARIATIONS="3"
MAX_VARIATIONS="10"
MAX_CONCURRENT_SESSIONS="4"
MAX_REFINEMENT_ATTEMPTS="6"
REFINEMENT_TIMEOUT_SECONDS="600"
SIMPLIFIER_MODEL="gemini-3.5-flash-lite"
MAX_FKGL="9.5"
MAX_SENTENCES="6"
MAX_SIMPLIFY_ATTEMPTS="5"
SIMPLIFIER_CONCURRENCY="20"
JURY_MODEL="gemini-3.5-flash-lite"
JURY_SIZE="1.0"
STANCE_BATCH_SIZE="10"
STANCE_CONCURRENCY="5"
JURY_CONCURRENCY="50"
GEMINI_API_KEY_ARG="${GEMINI_API_KEY:-}"

usage() {
  cat >&2 <<EOF
Usage: $0 \\
  --participants_csv <participants.csv> \\
  --proposal_slate <proposal_slate.csv|.json> \\
  --output_dir <run_dir> \\
  --segment_columns "<col1,col2,...>" \\
  (--transcript_txt <transcripts.txt> | --feedback_dir <dossiers_dir>) \\
  [--segment_specs_json <segment_specs.json>] \\
  [--corpus_dir <reference_corpus_dir>] \\
  [--additional_context_file <context.md>] \\
  [--participant_id_column participant_id] \\
  [--structure worldview_synthesis|subtree_top_quotes|subtree_all_quotes|flat_quotes] \\
  [--transcript_model gemini-3.1-pro-preview] \\
  [--stance_model gemini-3.7-flash] \\
  [--synthesis_model gemini-3.5-flash-lite] \\
  [--synthesis_concurrency 2] \\
  [--refinement_model gemini-3.8-flash] \\
  [--min_variations 3] \\
  [--max_variations 10] \\
  [--simplifier_model gemini-3.5-flash-lite] \\
  [--jury_model gemini-3.5-flash-lite] \\
  [--jury_size 1.0] \\
  [--jury_concurrency 50] \\
  [--gemini_api_key <key>]
EOF
}

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --participants_csv) PARTICIPANTS_CSV="$2"; shift ;;
    --proposal_slate|--slate_json) PROPOSAL_SLATE="$2"; shift ;;
    --output_dir) OUTPUT_DIR="$2"; shift ;;
    --segment_columns) SEGMENT_COLUMNS_RAW="$2"; shift ;;
    --segment_specs_json) SEGMENT_SPECS_JSON="$2"; shift ;;
    --transcript_txt) TRANSCRIPT_TXT="$2"; shift ;;
    --feedback_dir) FEEDBACK_DIR="$2"; shift ;;
    --corpus_dir) CORPUS_DIR="$2"; shift ;;
    --additional_context_file) ADDITIONAL_CONTEXT_FILE="$2"; shift ;;
    --participant_id_column) PARTICIPANT_ID_COLUMN="$2"; shift ;;
    --structure) SYNTHESIS_STRUCTURE="$2"; shift ;;
    --transcript_model) TRANSCRIPT_MODEL="$2"; shift ;;
    --stance_model) STANCE_MODEL="$2"; shift ;;
    --synthesis_model) SYNTHESIS_MODEL="$2"; shift ;;
    --synthesis_concurrency) SYNTHESIS_CONCURRENCY="$2"; shift ;;
    --refinement_model) REFINEMENT_MODEL="$2"; shift ;;
    --min_variations) MIN_VARIATIONS="$2"; shift ;;
    --max_variations) MAX_VARIATIONS="$2"; shift ;;
    --max_concurrent_sessions) MAX_CONCURRENT_SESSIONS="$2"; shift ;;
    --max_refinement_attempts) MAX_REFINEMENT_ATTEMPTS="$2"; shift ;;
    --refinement_timeout_seconds) REFINEMENT_TIMEOUT_SECONDS="$2"; shift ;;
    --simplifier_model) SIMPLIFIER_MODEL="$2"; shift ;;
    --max_fkgl) MAX_FKGL="$2"; shift ;;
    --max_sentences) MAX_SENTENCES="$2"; shift ;;
    --max_simplify_attempts) MAX_SIMPLIFY_ATTEMPTS="$2"; shift ;;
    --simplifier_concurrency) SIMPLIFIER_CONCURRENCY="$2"; shift ;;
    --jury_model) JURY_MODEL="$2"; shift ;;
    --jury_size) JURY_SIZE="$2"; shift ;;
    --jury_concurrency) JURY_CONCURRENCY="$2"; shift ;;
    --gemini_api_key) GEMINI_API_KEY_ARG="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown parameter: $1" >&2; usage; exit 1 ;;
  esac
  shift
done

if [[ -z "${PARTICIPANTS_CSV}" || -z "${PROPOSAL_SLATE}" \
      || -z "${OUTPUT_DIR}" || -z "${SEGMENT_COLUMNS_RAW}" ]]; then
  usage
  exit 1
fi

if [[ -n "${TRANSCRIPT_TXT}" && -n "${FEEDBACK_DIR}" ]]; then
  echo "Error: Specify either --transcript_txt or --feedback_dir, not both." >&2
  exit 1
fi

if [[ -z "${TRANSCRIPT_TXT}" && -z "${FEEDBACK_DIR}" ]]; then
  echo "Error: Provide either --transcript_txt or --feedback_dir." >&2
  exit 1
fi

if [[ ! -f "${PARTICIPANTS_CSV}" ]]; then
  echo "Error: Participants CSV not found: ${PARTICIPANTS_CSV}" >&2
  exit 1
fi

if [[ ! -f "${PROPOSAL_SLATE}" ]]; then
  echo "Error: Proposal slate file not found: ${PROPOSAL_SLATE}" >&2
  exit 1
fi

if [[ -z "${GEMINI_API_KEY_ARG}" ]]; then
  echo "Error: Provide --gemini_api_key or set GEMINI_API_KEY." >&2
  exit 1
fi

# Parse comma- or space-separated segment column names into a bash array.
NORMALIZED_SEGMENTS="${SEGMENT_COLUMNS_RAW//,/ }"
read -r -a SEGMENT_COLS <<< "${NORMALIZED_SEGMENTS}"
if [[ "${#SEGMENT_COLS[@]}" -eq 0 ]]; then
  echo "Error: --segment_columns must list at least one column name." >&2
  exit 1
fi

export GEMINI_API_KEY="${GEMINI_API_KEY_ARG}"

TRANSCRIPTS_DIR="${OUTPUT_DIR}/01_transcripts"
SYNTHESIS_DIR="${OUTPUT_DIR}/02_segment_synthesis"
REFINEMENT_DIR="${OUTPUT_DIR}/03_agentic_refinement"
SESSIONS_DIR="${REFINEMENT_DIR}/agent_sessions"
SIMPLIFIED_DIR="${OUTPUT_DIR}/04_simplified_proposals"
SIMJURY_DIR="${OUTPUT_DIR}/05_simulated_jury"

mkdir -p \
  "${REFINEMENT_DIR}" \
  "${SESSIONS_DIR}" \
  "${SIMPLIFIED_DIR}" \
  "${SIMJURY_DIR}"

if [[ -n "${TRANSCRIPT_TXT}" ]]; then
  if [[ ! -f "${TRANSCRIPT_TXT}" ]]; then
    echo "Error: Transcript file not found: ${TRANSCRIPT_TXT}" >&2
    exit 1
  fi
  mkdir -p "${TRANSCRIPTS_DIR}" "${SYNTHESIS_DIR}"

  echo "[Stage 1/6] Summarizing breakout room transcripts..."
  python3 -m src.transcripts.summarize_rooms \
    --transcript "${TRANSCRIPT_TXT}" \
    --output "${TRANSCRIPTS_DIR}/room_summaries.json" \
    --model "${TRANSCRIPT_MODEL}"

  echo "[Stage 2/6] Classifying participant stances across proposals..."
  python3 -m src.transcripts.stance_classifier \
    --room_summaries "${TRANSCRIPTS_DIR}/room_summaries.json" \
    --proposals "${PROPOSAL_SLATE}" \
    --output "${TRANSCRIPTS_DIR}/stance_classifications.json" \
    --model "${STANCE_MODEL}" \
    --max_batch_size "${STANCE_BATCH_SIZE}" \
    --max_concurrent_calls "${STANCE_CONCURRENCY}"

  SEGMENT_SPECS_FLAGS=()
  if [[ -n "${SEGMENT_SPECS_JSON}" ]]; then
    SEGMENT_SPECS_FLAGS=(--segment_specs_json "${SEGMENT_SPECS_JSON}")
  fi

  echo "[Stage 3/6] Synthesizing segment feedback dossiers for full slate..."
  python3 -m src.transcripts.segment_synthesis \
    --room_summaries "${TRANSCRIPTS_DIR}/room_summaries.json" \
    --classifications "${TRANSCRIPTS_DIR}/stance_classifications.json" \
    --proposal_slate "${PROPOSAL_SLATE}" \
    --participants_csv "${PARTICIPANTS_CSV}" \
    --participant_id_column "${PARTICIPANT_ID_COLUMN}" \
    --segment_columns "${SEGMENT_COLS[@]}" \
    --structure "${SYNTHESIS_STRUCTURE}" \
    --output_dir "${SYNTHESIS_DIR}" \
    --model "${SYNTHESIS_MODEL}" \
    --max_concurrent_calls "${SYNTHESIS_CONCURRENCY}" \
    ${SEGMENT_SPECS_FLAGS[@]+"${SEGMENT_SPECS_FLAGS[@]}"}

  ACTIVE_FEEDBACK_DIR="${SYNTHESIS_DIR}"
else
  if [[ ! -e "${FEEDBACK_DIR}" ]]; then
    echo "Error: Feedback path not found: ${FEEDBACK_DIR}" >&2
    exit 1
  fi
  echo "[Stages 1-3/6] Skipped; using pre-built feedback at ${FEEDBACK_DIR}."
  ACTIVE_FEEDBACK_DIR="${FEEDBACK_DIR}"
fi

if [[ "${PARTICIPANT_ID_COLUMN}" != "participant_id" ]]; then
  echo "Warning: src.simulated_jury.main expects a 'participant_id' column" \
       "in --participants_csv (custom --participant_id_column applies to" \
       "segment_synthesis only)." >&2
fi

ADDITIONAL_CONTEXT_FLAGS=()
if [[ -n "${ADDITIONAL_CONTEXT_FILE}" ]]; then
  ADDITIONAL_CONTEXT_FLAGS=(
    --additional_context_file "${ADDITIONAL_CONTEXT_FILE}"
  )
fi

REFINER_OPTIONAL_FLAGS=()
if [[ "${#ADDITIONAL_CONTEXT_FLAGS[@]}" -gt 0 ]]; then
  REFINER_OPTIONAL_FLAGS+=("${ADDITIONAL_CONTEXT_FLAGS[@]}")
fi
if [[ -n "${CORPUS_DIR}" ]]; then
  REFINER_OPTIONAL_FLAGS+=(--corpus_dir "${CORPUS_DIR}")
fi

echo "[Stage 4/6] Running agentic proposal refinement (JSON + flattened CSV)..."
python3 -m src.proposition_refinement.agentic.refiner \
  --input_proposals "${PROPOSAL_SLATE}" \
  --feedback_dir "${ACTIVE_FEEDBACK_DIR}" \
  --output_dir "${REFINEMENT_DIR}" \
  --output_csv "${REFINEMENT_DIR}/refined_candidates.csv" \
  --save_dir "${SESSIONS_DIR}" \
  --model_name "${REFINEMENT_MODEL}" \
  --gemini_api_key "${GEMINI_API_KEY_ARG}" \
  --min_variations "${MIN_VARIATIONS}" \
  --max_variations "${MAX_VARIATIONS}" \
  --max_concurrent_sessions "${MAX_CONCURRENT_SESSIONS}" \
  --max_attempts "${MAX_REFINEMENT_ATTEMPTS}" \
  --timeout_seconds "${REFINEMENT_TIMEOUT_SECONDS}" \
  --require_verified_drafts \
  --decompose_stacked \
  ${REFINER_OPTIONAL_FLAGS[@]+"${REFINER_OPTIONAL_FLAGS[@]}"}

echo "[Stage 5/6] Simplifying baseline and refined candidates to plain English..."
python3 -m src.proposition_simplification_runner \
  --input_csv "${REFINEMENT_DIR}/refined_candidates.csv" \
  --output_csv "${SIMPLIFIED_DIR}/refined_candidates_simplified.csv" \
  --proposition_column proposition \
  --model_name "${SIMPLIFIER_MODEL}" \
  --gemini_api_key "${GEMINI_API_KEY_ARG}" \
  --max_fkgl "${MAX_FKGL}" \
  --max_sentences "${MAX_SENTENCES}" \
  --max_attempts "${MAX_SIMPLIFY_ATTEMPTS}" \
  --max_concurrent_calls "${SIMPLIFIER_CONCURRENCY}" \
  ${ADDITIONAL_CONTEXT_FLAGS[@]+"${ADDITIONAL_CONTEXT_FLAGS[@]}"}

echo "[Stage 6/6] Evaluating candidates on Simulated Jury with MinMax bridging..."
python3 -m src.simulated_jury.main \
  --participants_csv "${PARTICIPANTS_CSV}" \
  --statements_csv "${SIMPLIFIED_DIR}/refined_candidates_simplified.csv" \
  --statement_column post_simplified_statement \
  --group_by proposal_id \
  --output_csv "${SIMJURY_DIR}/simulated_jury_bridging_results.csv" \
  --output_approval_matrix_csv "${SIMJURY_DIR}/approval_matrix.csv" \
  --model_name "${JURY_MODEL}" \
  --gemini_api_key "${GEMINI_API_KEY_ARG}" \
  --voting_mode approval \
  --approval_scale agree_disagree_neither \
  --approval_batch_size 1 \
  --jury_size "${JURY_SIZE}" \
  --segment_columns "${SEGMENT_COLS[@]}" \
  --bridging_metric minmax \
  --include_segment_rates \
  --max_concurrent_calls "${JURY_CONCURRENCY}" \
  ${ADDITIONAL_CONTEXT_FLAGS[@]+"${ADDITIONAL_CONTEXT_FLAGS[@]}"}

echo "Actionable proposals pipeline completed. Outputs in ${OUTPUT_DIR}."
