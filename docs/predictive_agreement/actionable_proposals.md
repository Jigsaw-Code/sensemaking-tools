# Actionable Proposal Refinement

> Part of the [Predictive Agreement](README.md) guide suite. See [Public Goal Discovery](public_goals.md) for the upstream **Create** phase, and [Simulated Juries and Social Choice](simulated_juries_and_social_choice.md) for how candidate revisions are scored across demographic groups.

Communities often agree on high-level public goals (such as safer streets or cooler neighborhoods) while strongly disagreeing on the concrete mechanisms used to deliver them. Initial proposal drafts frequently trigger concerns around cost, fairness, neighborhood impacts, or legal authority.

This **Debate → Rank** workflow connects structured participant reactions (from small-group breakout discussions or surveys) and local municipal reference documents directly to an iterative drafting agent, readability-asserted plain-English editing, and Simulated Jury bridging selection. Every stage composes directly via `python3 -m src.*` commands with standard named-column CSV and JSON files.

## Input Data Schemas

All stages read standard named columns and JSON keys rather than positional spreadsheet indices.

### Proposal Slate (`proposal_slate.csv` or `.json`)

A flat CSV (recommended for consistency with other tabular inputs) of initial actionable proposals drafted by organizers. Expected columns are a filename-safe `proposal_id`, `title`, and `text` (falling back to `statement` or `proposition`), plus an optional `topic` column:

```csv
proposal_id,title,text,topic
bus_frequency,"Frequent Crosstown Buses","Run crosstown buses every 15 minutes during weekday peak hours using existing transit operating funds.",Mobility
shade_trees,"Neighborhood Shade Trees","Plant 500 shade trees along hot residential sidewalks with a three-year watering plan.",Parks
```

A `.json` file (top-level array or `{"proposals": [...]}` object with the same keys) is also accepted across all stages and additionally supports optional nested `companion_proposals` for comparative deliberation bundles in `src.proposition_refinement.agentic.refiner`.

### Participants CSV (`participants.csv`)

One row per deliberation or survey participant used for segment synthesis and Simulated Jury voting. Expected columns are `participant_id` (matching speaker identifiers in breakout transcripts and expected by `src.simulated_jury.main`), `survey_text` (or structured survey columns supported by `src/participation.py`), and one binary `0`/`1` indicator column for every demographic segment passed via `--segment_columns` (or a single categorical `--segment_column`). Omit metadata that is unlikely to help the model understand individual participants or predict their preferences (e.g., ZIP codes), as participant rows are passed into Simulated Jury prompts:

```csv
participant_id,survey_text,seg_dim_a_group_1,seg_dim_a_group_2,seg_dim_b_group_1,seg_dim_b_group_2
p_001,"Faster transit matters most to my commute.",1,0,1,0
p_002,"Protect side-street bus routes and neighborhood trees.",0,1,0,1
```

### Optional Segment Specifications JSON (`segment_specs.json`)

Optional JSON metadata mapping your binary segment column names to human-readable labels, descriptions, and shared segmentation context for `segment_synthesis`:

```json
{
  "segmentation_context": "Overlapping binary participant segment indicators spanning two example demographic dimensions.",
  "segments": [
    {
      "id": "seg_dim_a_group_1",
      "label": "Dimension A - Group 1",
      "description": "Participants belonging to Group 1 along Dimension A."
    },
    {
      "id": "seg_dim_a_group_2",
      "label": "Dimension A - Group 2",
      "description": "Participants belonging to Group 2 along Dimension A."
    }
  ]
}
```

### Breakout Transcripts (`breakout_transcripts.txt`) or Pre-Built Feedback Dossiers (`--feedback_dir`)

Choose whichever feedback input matches your consultation:

- **Breakout transcripts:** Plain-text deliberation transcript partitioned into rooms by `===== Room: ... =====` headers, with each utterance prefixed by the speaker's `participant_id`:

```text
===== Room: 1 =====
Topic: Mobility
Members: p_001, p_002

p_001: Running buses every 15 minutes would help, especially with live arrival signs at stops.
p_002: I like faster main routes, but only if we do not cut service on neighborhood side routes.
```

- **Pre-built feedback dossiers (survey fast-path):** If you collected structured survey votes and open-text rationales instead of breakout transcripts, skip the three transcript stages below. Write one `<proposal_id>.md` Markdown dossier per proposal into a folder and pass `--feedback_dir` directly to `src.proposition_refinement.agentic.refiner`:

```markdown
# Feedback Dossier: Frequent Crosstown Buses (`bus_frequency`)

**Draft Proposal:** Run crosstown buses every 15 minutes during weekday peak hours using existing transit operating funds.

## Segment: Dimension A - Group 1
- **Support:** Commuters welcome 15-minute peak headways and want real-time arrival displays at bus stops.
- **Concerns / Conditions:** Prioritize routes serving major job centers.

## Segment: Dimension A - Group 2
- **Support:** Supportive in principle if core commuter routes become more reliable.
- **Concerns / Conditions:** Skeptical that funding peak routes from existing operating dollars will cut neighborhood side-street bus service; wants an explicit guarantee protecting local routes.
```

## Quick Start: End-to-End Runner

To run the full proposal refinement and bridging pipeline in one command, use [run_actionable_proposals.sh](../../src/workflows/predictive_agreement/run_actionable_proposals.sh) from the repository root.

Starting from breakout transcripts:

```bash
# Run actionable proposal refinement end-to-end from breakout transcripts.
bash src/workflows/predictive_agreement/run_actionable_proposals.sh \
  --participants_csv /path/to/participants.csv \
  --proposal_slate /path/to/proposal_slate.csv \
  --transcript_txt /path/to/breakout_transcripts.txt \
  --segment_columns "seg_dim_a_group_1,seg_dim_a_group_2,seg_dim_b_group_1,seg_dim_b_group_2" \
  --segment_specs_json /path/to/segment_specs.json \
  --corpus_dir /path/to/reference_corpus \
  --additional_context_file /path/to/context.md \
  --output_dir /path/to/refinement_run
```

Or skip transcript processing and start directly from pre-built per-proposal feedback dossiers (`--feedback_dir`):

```bash
# Run actionable proposal refinement starting from pre-built feedback dossiers.
bash src/workflows/predictive_agreement/run_actionable_proposals.sh \
  --participants_csv /path/to/participants.csv \
  --proposal_slate /path/to/proposal_slate.csv \
  --feedback_dir /path/to/feedback_dossiers \
  --segment_columns "seg_dim_a_group_1,seg_dim_a_group_2,seg_dim_b_group_1,seg_dim_b_group_2" \
  --corpus_dir /path/to/reference_corpus \
  --output_dir /path/to/refinement_run
```

To inspect intermediate feedback dossiers or refined variations between stages, run each `python3 -m src.*` stage individually below.

## Turning Deliberation Transcripts into Feedback Dossiers

Skip these three stages if you already prepared per-proposal `<proposal_id>.md` dossiers for `--feedback_dir`.

### Summarize Breakout Room Transcripts (`src.transcripts.summarize_rooms`)

Moderated small-group breakouts produce long multi-speaker transcripts where individual viewpoints are scattered across turns. `summarize_rooms` condenses each room into faithful, per-participant first-person statements keyed by `participant_id` (`01_transcripts/room_summaries.json`).

```bash
# Summarize each breakout room transcript into per-participant first-person statements.
python3 -m src.transcripts.summarize_rooms \
  --transcript /path/to/breakout_transcripts.txt \
  --output /path/to/refinement_run/01_transcripts/room_summaries.json \
  --model gemini-3.1-pro-preview
```

### Classify Per-Proposal Stances (`src.transcripts.stance_classifier`)

Evaluates each participant statement against every focal proposal in `proposal_slate.csv` (or `.json`) and assigns a structured stance label (`support`, `critique`, `suggestion`, `observation`, or `unrelated`) in `01_transcripts/stance_classifications.json`, keeping off-topic remarks out of each proposal's feedback dossier.

```bash
# Classify participant deliberation statements relative to each proposal in the slate.
python3 -m src.transcripts.stance_classifier \
  --room_summaries /path/to/refinement_run/01_transcripts/room_summaries.json \
  --proposals /path/to/proposal_slate.csv \
  --output /path/to/refinement_run/01_transcripts/stance_classifications.json \
  --model gemini-3.7-flash \
  --max_batch_size 10 \
  --max_concurrent_calls 5
```

### Synthesize Segment-Conditioned Feedback Dossiers (`src.transcripts.segment_synthesis`)

Joins classified participant statements with `participants.csv` and optional `segment_specs.json` to render one `<proposal_id>.md` feedback dossier per proposal across the entire slate (`--proposal_slate` + `--output_dir`). Single-proposal synthesis (`--proposal_json` + `--output`) is also supported when iterating on one draft.

Supported `--structure` formats:

- **`worldview_synthesis` (default):** Synthesizes each demographic segment's priorities, primary friction points, and concrete conditions for support.
- **`subtree_top_quotes`:** Clusters statements into topic/stance subtrees and highlights representative top quotes per segment.
- **`subtree_all_quotes`:** Retains every categorized quote inside each segment's topic/stance subtree for maximum auditability.
- **`flat_quotes`:** Renders a flat, unclustered list of classified quotes per segment (no LLM calls; fast for inspection or small pilots).

```bash
# Synthesize segment-conditioned Markdown feedback dossiers for every proposal in the slate.
python3 -m src.transcripts.segment_synthesis \
  --room_summaries /path/to/refinement_run/01_transcripts/room_summaries.json \
  --classifications /path/to/refinement_run/01_transcripts/stance_classifications.json \
  --proposal_slate /path/to/proposal_slate.csv \
  --participants_csv /path/to/participants.csv \
  --participant_id_column participant_id \
  --segment_columns seg_dim_a_group_1 seg_dim_a_group_2 seg_dim_b_group_1 seg_dim_b_group_2 \
  --segment_specs_json /path/to/segment_specs.json \
  --structure worldview_synthesis \
  --output_dir /path/to/refinement_run/02_segment_synthesis \
  --model gemini-3.5-flash-lite \
  --max_concurrent_calls 2
```

Inspect the generated `<proposal_id>.md` dossiers in `02_segment_synthesis/` before running refinement.

## Corpus-Grounded Agentic Proposal Refinement (`src.proposition_refinement.agentic.refiner`)

Runs an iterative refinement agent (requiring the optional `google-antigravity` SDK) over each proposal using its feedback dossier and an optional local reference corpus (`--corpus_dir` containing municipal charters, codes, budgets, or statutes).

Key safeguards built into the refiner:

- **Corpus Grounding (`--corpus_dir`):** Gives the agent read-only search and read tools over your local reference documents to check whether proposed funding sources, authorities, or safeguards are feasible.
- **Draft Verification & Atomic Decomposition (`--require_verified_drafts`, `--decompose_stacked`):** Enforces verification passes on every candidate and splits multi-part rewrites into focused, standalone variations so each candidate tests a clear design trade-off.
- **Dual Output & Session Traces (`--output_dir`, `--output_csv`, `--save_dir`):** Writes per-proposal and combined JSON (`refined_variations.json`) for audits, optionally writes a flattened baseline + variations CSV (`--output_csv`) ready for simplification and Simulated Jury evaluation, and persists SQLite session traces under `--save_dir`.

```bash
# Generate verified, focused proposal revisions and export both JSON and a flattened candidate CSV.
python3 -m src.proposition_refinement.agentic.refiner \
  --input_proposals /path/to/proposal_slate.csv \
  --feedback_dir /path/to/refinement_run/02_segment_synthesis \
  --corpus_dir /path/to/reference_corpus \
  --output_dir /path/to/refinement_run/03_agentic_refinement \
  --output_csv /path/to/refinement_run/03_agentic_refinement/refined_candidates.csv \
  --save_dir /path/to/refinement_run/03_agentic_refinement/agent_sessions \
  --model_name gemini-3.8-flash \
  --gemini_api_key "${GEMINI_API_KEY}" \
  --min_variations 3 \
  --max_variations 10 \
  --require_verified_drafts \
  --decompose_stacked \
  --additional_context_file /path/to/context.md
```

## Plain-English Simplification (`src.proposition_simplification_runner`)

Edits every baseline and refined candidate in `refined_candidates.csv` into plain English while enforcing deterministic checks on Flesch-Kincaid Grade Level (`--max_fkgl`) and sentence count (`--max_sentences`), retrying automatically up to `--max_attempts` while preserving the substantive mechanism of each proposal.

```bash
# Simplify baseline and refined candidate proposals to plain English with readability assertions.
python3 -m src.proposition_simplification_runner \
  --input_csv /path/to/refinement_run/03_agentic_refinement/refined_candidates.csv \
  --output_csv /path/to/refinement_run/04_simplified_proposals/refined_candidates_simplified.csv \
  --proposition_column proposition \
  --model_name gemini-3.5-flash-lite \
  --gemini_api_key "${GEMINI_API_KEY}" \
  --max_fkgl 9.5 \
  --max_sentences 6 \
  --max_attempts 5 \
  --max_concurrent_calls 20
```

## Simulated Jury & MinMax Bridging (`src.simulated_jury.main`)

Prompts the model to predict participant votes on the simplified baselines and variations (`post_simplified_statement`) from past participation data (using `--jury_size 1.0` to include as many voices as possible, `--approval_scale agree_disagree_neither` — or whichever scale matches your live survey — and `--approval_batch_size 1` for pointwise evaluation), ranks candidates per `proposal_id` by `--bridging_metric minmax` (or `gic_geomean` / `gic_product`) so no demographic segment is negatively affected without the opportunity to dissent, includes per-segment approval columns (`--include_segment_rates`), and saves the full approval matrix (`--output_approval_matrix_csv`) for offline inspection.

```bash
# Predict participant votes and rank baseline vs. refined proposals with MinMax bridging.
python3 -m src.simulated_jury.main \
  --participants_csv /path/to/participants.csv \
  --statements_csv /path/to/refinement_run/04_simplified_proposals/refined_candidates_simplified.csv \
  --statement_column post_simplified_statement \
  --group_by proposal_id \
  --output_csv /path/to/refinement_run/05_simulated_jury/simulated_jury_bridging_results.csv \
  --output_approval_matrix_csv /path/to/refinement_run/05_simulated_jury/approval_matrix.csv \
  --model_name gemini-3.5-flash-lite \
  --gemini_api_key "${GEMINI_API_KEY}" \
  --voting_mode approval \
  --approval_scale agree_disagree_neither \
  --approval_batch_size 1 \
  --jury_size 1.0 \
  --segment_columns seg_dim_a_group_1 seg_dim_a_group_2 seg_dim_b_group_1 seg_dim_b_group_2 \
  --bridging_metric minmax \
  --include_segment_rates \
  --max_concurrent_calls 50
```

## Optional Post-Hoc Quality Audits

Before fielding top-ranked revisions in a live validation survey, run two independent LLM autoraters over `refined_variations.json` and the persisted SQLite sessions under `agent_sessions/`:

- **Directive Compliance Audit (`directive_autorater`):** Checks seed anchoring, atomicity, and drafting directive compliance.
- **Corpus Grounding Audit (`grounding_autorater`):** Replays tool outputs recorded in `--sessions_dir` to verify that factual, fiscal, or statutory claims are supported by the reference files the agent read.

```bash
# Audit refined proposals for seed anchoring, atomicity, and drafting directive compliance.
python3 -m src.proposition_refinement.agentic.directive_autorater \
  --input_path /path/to/refinement_run/03_agentic_refinement/refined_variations.json \
  --output_path /path/to/refinement_run/06_audits/directive_verdicts.json \
  --model_name gemini-3.8-flash \
  --gemini_api_key "${GEMINI_API_KEY}"

# Audit refined proposals against corpus tool results recovered from persisted agent sessions.
python3 -m src.proposition_refinement.agentic.grounding_autorater \
  --input_path /path/to/refinement_run/03_agentic_refinement/refined_variations.json \
  --sessions_dir /path/to/refinement_run/03_agentic_refinement/agent_sessions \
  --output_path /path/to/refinement_run/06_audits/grounding_verdicts.json \
  --model_name gemini-3.8-flash \
  --gemini_api_key "${GEMINI_API_KEY}"
```

## Related Guides

- Understand Simulated Jury configuration options and choosing between Schulze-PAV, MinMax, and Group-Informed Consensus in [Simulated Juries and Social Choice](simulated_juries_and_social_choice.md).
- See [Public Goal Discovery](public_goals.md) for the upstream **Create** workflow.
- Return to the [Predictive Agreement Overview](README.md).
