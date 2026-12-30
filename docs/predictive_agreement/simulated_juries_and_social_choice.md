# Simulated Juries and Social Choice

This guide explains how Simulated Juries forecast resident approval across candidate goals or proposal revisions, and how to choose the right social-choice aggregation method for each stage of a consultation. For runnable commands and schemas, see [Public Goal Discovery](public_goals.md) and [Actionable Proposal Refinement](actionable_proposals.md).

## What Is a Simulated Jury?

In large civic consultations, we would like to be able to generate far more candidate public goals or proposal amendments than we can reasonably ask every participant to evaluate in a single live survey. A **Simulated Jury** (`src.simulated_jury.main`) bridges that gap by prompting a model to predict how each participant would vote on every candidate statement based on their past participation data (survey responses and optional deliberation records).

Simulated Juries are a screening and prioritization tool, not a replacement for live public validation. They let partners identify the highest-consensus goals or most promising bridging amendments to carry forward into a live **Rank** survey.

## Core Simulated Jury Configuration

The canonical configuration used across Predictive Agreement workflows follows five operational principles:

- **Broad Participant Representation (`--jury_size`):** As a general principle, include as many voices as possible in the simulated jury so demographic segments remain well-represented (`--jury_size 1.0` evaluates all available participants). For very large datasets — or quick smoke tests — you can pass a smaller fraction or integer count to keep token costs manageable.
- **Relevant Participant Metadata:** Because participant rows are passed directly into Simulated Jury prompts, omit metadata that is unlikely to help the model understand individual participants or predict their preferences (e.g., ZIP codes).
- **Matching the Live Voting Scale (`--approval_scale`):** In general, configure `--approval_scale` to match the specific voting scale participants will actually see in your live survey. When starting fresh, `agree_disagree_neither` (`"Agree"`, `"Disagree"`, `"Neither Agree nor Disagree"`) is recommended: it stays simple while still allowing participants to opt out of agree/disagree if they are unsure. Full trinary predictions are preserved in raw outputs, and binarization into approved vs. unapproved occurs only at the downstream social-choice aggregation step.
- **Pointwise Evaluation (`--approval_batch_size 1`):** Evaluates one statement per prompt rather than batching many statements together, reducing cross-statement anchoring and list-order effects. You can set this higher to increase throughput during quick testing or iteration.
- **Optional Voting Context (`--additional_context_file`):** Accepts a plain-text or Markdown framing file clarifying what the model is predicting votes on — for example, distinguishing broad community priorities in [Public Goal Discovery](public_goals.md) from concrete municipal proposals in [Actionable Proposal Refinement](actionable_proposals.md).

## Choosing a Social-Choice Method

Different phases of a consultation have different selection goals. `src.simulated_jury.main` supports three `--voting_mode` options plus demographic bridging metrics from `src/social_choice/bridging.py`:

| Stage / Goal | Recommended Configuration | What It Optimizes |
| --- | --- | --- |
| Selecting a slate of broad public goals balancing strong overall support with broad representation | `--voting_mode schulze_pav` (optionally with `--group_by topic`) | Balances strongest overall support (selecting the pairwise Condorcet winner first via Schulze) with broad representation (adding complementary goals via PAV that proportionally represent distinct voter coalitions). |
| Selecting the strongest bridging revision of a single proposal | `--voting_mode approval --bridging_metric minmax --segment_columns ... --group_by proposal_id` | Finds the variation that lifts support among the least-supportive demographic segment while preserving broad agreement. |
| Optimizing simultaneous support across all segments | `--voting_mode approval --bridging_metric gic_geomean` (or `gic_product`) | Rewards variations with strong approval across every segment rather than focusing solely on the single lowest segment. |
| Strongest overall preference among options | `--voting_mode ranking` | Aggregates predicted rankings using the Schulze method to identify the strongest overall preference without PAV slate balancing or demographic segment bridging. |

### Schulze-PAV (`--voting_mode schulze_pav`)

When selecting a multi-item slate of community goals, sorting by raw approval rate alone often returns several near-duplicate statements favored by the largest bloc while leaving other residents unrepresented. **Schulze-PAV** combines two complementary social-choice methods:

- **Schulze (Condorcet) Ranking:** Identifies the candidate that beats every other candidate in head-to-head pairwise comparisons (`Rank 1`).
- **Proportional Approval Voting (PAV):** Selects subsequent slots by more heavily weighting voters whose earlier preferences are not yet represented in the slate, ensuring the final slate spans the community's genuine breadth of priorities and perspectives.

Use `--group_by <column>` to compute balanced Schulze-PAV slates within each theme or domain partition independently, or omit `--group_by` for a single overarching slate. Note that ranking modes (`ranking` and `schulze_pav`) support up to **52 candidates per group** (`MAX_STATEMENTS_FOR_RANKING = 52`); for larger initial candidate pools, use the multi-round opinion → topic → deduplication playoff bracket in [Public Goal Discovery](public_goals.md) to narrow candidates before a final cross-topic ranking.

### Approval Voting with Demographic Bridging (`src/social_choice/bridging.py`)

When refining a single actionable proposal, you are usually comparing a baseline draft against several candidate amendments (`--group_by proposal_id`) and want the revision that best bridges demographic divides — ensuring no single demographic segment is negatively affected by a proposal without the opportunity to dissent. Pass either a single categorical column (`--segment_column`) or multiple potentially overlapping binary `0`/`1` indicator columns (`--segment_columns`, with `--min_segment_size` to exclude sparse segments).

Three bridging metrics are computed automatically and available for ranking via `--bridging_metric`:

- **`minmax` (default):** Ranks candidates by `minmax_approval` — the minimum approval rate across all valid demographic segments — and reports the `bottleneck_segment` driving that floor. Ideal when a proposal's main obstacle is sharp opposition from one or more skeptical groups.
- **`gic_product` (Group-Informed Consensus Product):** Ranks candidates by the product of approval rates across all valid segments, heavily penalizing any segment with low support.
- **`gic_geomean` (Group-Informed Consensus Geometric Mean):** Scale-invariant geometric mean of approval rates across valid segments, useful when comparing bridging performance across consultations with different numbers of demographic groups.

Ties in the selected bridging metric are broken deterministically by overall approval rate (`overall_approval`).

## Inspecting Segment Breakdowns and Offline Re-Scoring

Three optional flags make Simulated Jury outputs transparent and reusable:

- **`--include_segment_rates`:** Appends one `segment_<name>` column per
  demographic segment to the results CSV so reviewers can immediately verify
  whether a top-ranked amendment lifted skeptical groups without alienating
  original supporters.
- **`--output_approval_matrix_csv`:** Writes the full participant-by-candidate
  approval matrix to CSV, preserving raw `ApprovalScale` vote labels (such as
  `"Agree"`, `"Disagree"`, and `"Neither Agree nor Disagree"`) with blank cells
  for missing or failed evaluations (excluded from approval rates). Because LLM
  voting is the most expensive stage, saving this matrix lets analysts inspect
  full vote distributions or recompute alternative bridging metrics and segment
  definitions offline (binarize with
  `src.simulated_jury.simulated_jury.binarize_approval_matrix` before passing to
  `src/social_choice/bridging.py`) without making additional model calls.
- **`--cached_approval_matrix`:** Loads a previously saved approval matrix CSV
  and reuses every non-empty `(participant, statement)` cell, simulating only
  missing or blank/`NaN` cells (such as newly added statements, new
  participants, or prior transient failures). Full cache hits in `approval` mode
  skip model initialization altogether. Pair with `--output_approval_matrix_csv`
  (including the same path for in-place backfill) to persist the merged matrix.

## Complete Command Examples

Below are complete `src.simulated_jury.main` commands using our standard production settings (`gemini-3.5-flash-lite`, trinary `agree_disagree_neither` scale, pointwise `--approval_batch_size 1`, full panel `--jury_size 1.0`, and approval-matrix export).

### Ranking Public Goals with Schulze-PAV

```bash
python3 -m src.simulated_jury.main \
  --participants_csv /path/to/survey_responses.csv \
  --statements_csv /path/to/selected_goals.csv \
  --statement_column proposition \
  --group_by topic \
  --output_csv /path/to/output/goals_schulze_pav_results.csv \
  --output_approval_matrix_csv /path/to/output/goals_approval_matrix.csv \
  --model_name gemini-3.5-flash-lite \
  --gemini_api_key "${GEMINI_API_KEY}" \
  --voting_mode schulze_pav \
  --approval_scale agree_disagree_neither \
  --approval_batch_size 1 \
  --jury_size 1.0 \
  --max_concurrent_calls 50 \
  --additional_context_file /path/to/jury_context.md
```

### Ranking Actionable Proposal Revisions with MinMax Bridging

```bash
python3 -m src.simulated_jury.main \
  --participants_csv /path/to/participants.csv \
  --statements_csv /path/to/refined_candidates_simplified.csv \
  --statement_column post_simplified_statement \
  --group_by proposal_id \
  --output_csv /path/to/output/simulated_jury_bridging_results.csv \
  --output_approval_matrix_csv /path/to/output/approval_matrix.csv \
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

## Related Guides

- See [Public Goal Discovery](public_goals.md) for runnable `schulze_pav` commands.
- See [Actionable Proposal Refinement](actionable_proposals.md) for runnable `minmax` bridging commands and upstream proposal refinement.
- Return to the [Predictive Agreement Overview](README.md).
