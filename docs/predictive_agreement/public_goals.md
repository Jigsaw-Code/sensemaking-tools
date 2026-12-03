# Public Goal Discovery

> Part of the [Predictive Agreement](README.md) guide suite. For Simulated Jury configuration and Schulze-PAV concepts, see [Simulated Juries and Social Choice](simulated_juries_and_social_choice.md). Once top-ranked goals have been translated into concrete draft proposals, continue to [Actionable Proposal Refinement](actionable_proposals.md).

Use this **Create**-phase workflow after an open-text public survey to identify shared community themes and rank candidate public goals across respondents. Every stage reads standard named-column CSVs or world-model pickles and runs directly via `python3 -m src.*` so you can inspect intermediate artifacts (such as the discovered topic tree) before proceeding.

## Input Data Schema

### Survey Responses CSV (`survey_responses.csv`)

One row per survey respondent containing their open-text responses. Expected columns are `participant_id` and `survey_text`. If you include additional demographic columns for Simulated Jury voting, omit metadata that is unlikely to help the model understand individual participants or predict their preferences (e.g., ZIP codes).

```csv
participant_id,survey_text
p_001,"We need reliable crosstown bus service and safer sidewalks near schools."
p_002,"Expanding neighborhood parks and keeping trails lit at night should come first."
```

### Optional Context Framing Files

- **Consultation Context (`context.md`):** Optional plain-text or Markdown file passed via `--additional_context_file` describing the topic, geographic scope, and drafting instructions for categorization, goal generation, and refinement (for example, focusing outputs on parks and transit priorities rather than unrelated issues).
- **Jury Voting Context (`jury_context.md`):** Optional separate framing file passed to `src.simulated_jury.main --additional_context_file` to clarify what the model is predicting votes on (for instance, treating statements as broad community goals rather than detailed legislation). Omit it if no extra jury framing is needed.

## Quick Start: End-to-End Runner

To run all five stages below in sequence, use [run_public_goals.sh](../../src/workflows/predictive_agreement/run_public_goals.sh) from the repository root:

```bash
# Run public goal discovery end-to-end through cross-topic Schulze-PAV ranking.
bash src/workflows/predictive_agreement/run_public_goals.sh \
  --input_csv /path/to/survey_responses.csv \
  --output_dir /path/to/public_goals_run \
  --additional_context_file /path/to/context.md \
  --jury_context_file /path/to/jury_context.md \
  --prop_count 5
```

Both `--additional_context_file` and `--jury_context_file` are optional and can be omitted. For production consultations where you want to inspect intermediate artifacts (such as the discovered topic tree or exported goals CSV) between stages, run the individual commands below.

## Stage-by-Stage Workflow

Set an output root directory (e.g., `OUT_DIR=/path/to/public_goals_run`) and run each stage from the repository root with `GEMINI_API_KEY` exported.

### Categorize Open-Text Survey Responses

Reads `survey_responses.csv` (`participant_id`, `survey_text`) and writes nested topic/opinion assignments to `01_categorized/categorized_without_other_filtered.csv` along with a human-readable topic tree (`categorized_with_other_topic_tree.txt`). Review the topic tree and residual `Other` rate before advancing.

```bash
# Categorize open-text responses using default "supports" opinion matching.
python3 -m src.categorization_runner \
  --input_file /path/to/survey_responses.csv \
  --output_dir /path/to/public_goals_run/01_categorized \
  --model_name gemini-3.5-flash \
  --gemini_api_key "${GEMINI_API_KEY}" \
  --max_concurrent_calls 50 \
  --additional_context_file /path/to/context.md
```

### Generate Candidate Public Goal Propositions

Reads `01_categorized/categorized_without_other_filtered.csv` and writes a world-model pickle (`02_propositions/public_goals_world_model.pkl`) and flat candidate CSV (`propositions_public_goals_world_model.csv`). Passing `--no-include_opinion` keeps generated goals self-contained rather than echoing raw opinion headers.

```bash
# Generate candidate public goal propositions per opinion.
python3 -m src.propositions.proposition_generator \
  --r1_input_file /path/to/public_goals_run/01_categorized/categorized_without_other_filtered.csv \
  --output_dir /path/to/public_goals_run/02_propositions \
  --output_file_name public_goals_world_model \
  --prop_count 5 \
  --model_name gemini-3.5-flash \
  --gemini_api_key "${GEMINI_API_KEY}" \
  --no-include_opinion \
  --additional_context_file /path/to/context.md
```

### Refine, Deduplicate, and Run the Playoff Bracket

Reads `02_propositions/public_goals_world_model.pkl` and executes a multi-round playoff bracket to narrow candidate goals from individual opinions up to non-redundant per-topic winners (plus optional cross-topic nuanced goals) in `03_refined_world_model/refined_world_model.pkl`:

- **Initial Approval Pass:** Predicts approval votes once across all unique candidate goals (`--approval_batch_size 1`) and caches the matrix for downstream rounds.
- **Opinion-Level Round:** For each `(topic, opinion)` group with more than `--propositions_per_opinion` candidates (default `3`), runs a ranking Simulated Jury (`Schulze-PAV` when `--run_pav_selection` is set) and advances the top `k` to its parent topic.
- **Topic-Level Round:** Pools advancing candidates within each `topic` (deduplicating exact text) and runs a topic-level ranking Simulated Jury (`Schulze-PAV` reusing the initial approval matrix).
- **Per-Topic Semantic Deduplication:** Applies `--deduplication_method` (`rank_filling` by default, or `topic_based`) to select `--final_propositions_per_topic` (default `3`) non-redundant winners per topic so near-duplicate phrasings do not consume multiple slots.
- **Cross-Topic Nuanced Synthesis & Ranking:** Synthesizes cross-opinion nuanced goals from the topic winners and scores/ranks them separately.

```bash
# Run the opinion -> topic playoff bracket, semantic deduplication, and nuanced synthesis.
python3 -m src.proposition_refinement.main \
  --input_pkl /path/to/public_goals_run/02_propositions/public_goals_world_model.pkl \
  --output_pkl /path/to/public_goals_run/03_refined_world_model/refined_world_model.pkl \
  --propositions_per_opinion 3 \
  --final_propositions_per_topic 3 \
  --deduplication_method rank_filling \
  --run_pav_selection \
  --approval_batch_size 1 \
  --jury_size 1.0 \
  --simulated_jury_model_name gemini-3.5-flash-lite \
  --nuanced_propositions_model_name gemini-3.5-flash \
  --gemini_api_key "${GEMINI_API_KEY}" \
  --additional_context_file /path/to/context.md \
  --additional_jury_context_file /path/to/jury_context.md
```

### Export Selected Public Goals

Reads `03_refined_world_model/refined_world_model.pkl` and exports the deduplicated per-topic winners to CSV (`04_selected_goals/selected_goals.csv`). Use `--query selected_by_topic --top_n_topic 3` when feeding into a final cross-topic Simulated Jury (helping keep the candidate pool within the 52-statement ranking limit), or `--query selected_propositions` to include both per-topic winners and synthesized nuanced goals.

```bash
mkdir -p /path/to/public_goals_run/04_selected_goals

# Export the top 3 deduplicated public goals per topic to CSV.
python3 -m src.world_model.main \
  /path/to/public_goals_run/03_refined_world_model/refined_world_model.pkl \
  --query selected_by_topic \
  --top_n_topic 3 \
  --output_format csv \
  > /path/to/public_goals_run/04_selected_goals/selected_goals.csv
```

### Final Cross-Topic Ranking with Simulated Jury + Schulze-PAV

Because `src.proposition_refinement.main` already ranked and deduplicated goals *within* each topic, this final stage pits the exported topic winners against one another **across topics** to produce a single overarching slate balancing strongest overall support with broad representation (`05_simulated_jury/goals_schulze_pav_results.csv` and `goals_approval_matrix.csv`).

Omit `--group_by` when your exported pool has 52 or fewer goals (`MAX_STATEMENTS_FOR_RANKING = 52`). If your consultation spans more than 52 cross-topic goals, add a broader domain/category column to `selected_goals.csv` (for example, grouping topics into two or three high-level themes) and pass `--group_by <category_column>`.

```bash
# Run a final cross-topic Simulated Jury + Schulze-PAV ranking across exported topic winners.
python3 -m src.simulated_jury.main \
  --participants_csv /path/to/survey_responses.csv \
  --statements_csv /path/to/public_goals_run/04_selected_goals/selected_goals.csv \
  --statement_column proposition \
  --output_csv /path/to/public_goals_run/05_simulated_jury/goals_schulze_pav_results.csv \
  --output_approval_matrix_csv /path/to/public_goals_run/05_simulated_jury/goals_approval_matrix.csv \
  --model_name gemini-3.5-flash-lite \
  --gemini_api_key "${GEMINI_API_KEY}" \
  --voting_mode schulze_pav \
  --approval_scale agree_disagree_neither \
  --approval_batch_size 1 \
  --jury_size 1.0 \
  --max_concurrent_calls 50 \
  --additional_context_file /path/to/jury_context.md
```

## Next Steps

- Understand how Schulze-PAV balances strongest overall support with broad representation in [Simulated Juries and Social Choice](simulated_juries_and_social_choice.md).
- Once organizers translate top-ranked goals into an initial slate of concrete proposals and collect deliberation or survey feedback, move to [Actionable Proposal Refinement](actionable_proposals.md).
- Return to the [Predictive Agreement Overview](README.md).
