# Evaluation Benchmarks

This directory contains labeled benchmark datasets and prompt context files for
evaluating Sensemaker's categorization pipeline (`src/categorization_runner.py`
via `src/evals/categorization_benchmark.py`) and simulated jury
(`src/simulated_jury/main.py` via `src/evals/simulated_jury_benchmark.py`).

## Wedding Music Categorization Benchmark (`wedding_music_100.csv`)

### Dataset Creation

`wedding_music_100.csv` is a synthetic 100-comment benchmark authored with
Gemini to simulate a multi-participant discussion among 8 wedding
participants and planners debating reception music and entertainment. It is
structured into **3 top-level topics** and **7 distinct opinions (stances)**:

| Expected Topic | Expected Stance | Count | Expected Opinion |
| :--- | :--- | :---: | :--- |
| Dance Floor Music Genres | `house_music` | 20 | House music keeps the wedding dance floor energized with a modern, continuous groove. |
| Dance Floor Music Genres | `80s_pop` | 20 | 80s pop hits are the best wedding music because every guest knows the lyrics and sings along. |
| Dance Floor Music Genres | `disco` | 20 | Classic disco music brings joyful, funky rhythms that get both older and younger guests dancing together. |
| Reception Timeline and Atmosphere | `scheduled_mix` | 12 | The reception should start with classic hits for all ages before shifting to late-night club music. |
| Reception Timeline and Atmosphere | `dinner_acoustic` | 10 | Cocktail hour and dinner need mellow acoustic or jazz music so guests can talk comfortably before dancing starts. |
| DJ Mixing and Live Performance | `dj_beatmatching` | 10 | A skilled DJ who beatmatches transitions keeps momentum on the dance floor better than a static playlist. |
| DJ Mixing and Live Performance | `live_band_energy` | 8 | A live band with horns and vocals brings authentic stage energy that recorded tracks cannot match. |

When adding comments or building new benchmark datasets with the same schema,
keep each comment anchored to a clear ground-truth `(expected_topic,
expected_opinion)` pair and avoid reserved `categorization_runner` input column
names (`topic`, `topics`, `quote_with_brackets`, `quote_id`).

### Schema

`wedding_music_100.csv` uses 6 columns:

- `participant_id`: Unique statement identifier (`c001`–`c100`).
- `expected_topic`: Ground-truth top-level topic (used as a cluster ID in
  discovery modes and exported as `--topics` in `guided_topics`; see below).
- `expected_opinion`: Ground-truth opinion statement (used as a cluster ID in
  discovery modes and exported to `--topic_and_opinion_csv` in
  `guided_taxonomy`; see below).
- `expected_stance`: Short readable slug for reporting (e.g. `house_music`).
- `expected_keywords`: Semicolon-separated domain keywords for opinion-label
  sanity checks (see below).
- `survey_text`: Comment text scored/categorized by `categorization_runner`.

`wedding_music_context.md` contains **only** the conversation background passed
to `categorization_runner --additional_context_file`.

### How `expected_topic` and `expected_opinion` Are Used

Models running in unconstrained discovery (`learn_all`) will invent their own
phrasing for topics and opinions rather than reproducing the exact strings in
the CSV. The evaluator does **not** use embedding distance or an LLM judge to
compare predicted strings to `expected_topic` or `expected_opinion`. Instead,
these columns serve two distinct roles depending on the evaluation mode:

1. **Structural clustering evaluation (`learn_all` and `guided_topics`):**
   `expected_topic` partitions the 100 comments into **3 ground-truth
   clusters**, and `expected_opinion` partitions them into **7 ground-truth
   clusters**. Each distinct non-`Other` label predicted by the model is treated
   as a predicted cluster ID, and the evaluator compares the predicted
   partition against the ground-truth partition (separately at the topic and
   opinion levels) using label-agnostic clustering metrics:
   - **`Cluster Purity` (Precision):** For each predicted cluster, the fraction
     of its assigned comments belonging to a single dominant ground-truth
     group. Penalizes *over-merging* (e.g. mixing disco and house music into
     one opinion).
   - **`Inverse Purity (Recall)`:** For each ground-truth group, the fraction
     of its comments placed together in its single largest predicted cluster.
     Penalizes *over-splitting* and comments dropped into `Other`.
   - **`Purity F1`:** Harmonic mean of `Cluster Purity` and `Inverse Purity`.
   - **`Pairwise Co-assignment Precision / Recall / F1`:** Across all 4,950
     pairs of comments, checks whether two comments share a predicted cluster
     if and only if they share the same `expected_topic` / `expected_opinion`.
   - **`V-Measure` (`Homogeneity` & `Completeness`):** Information-theoretic
     harmonic mean (via `sklearn.metrics.homogeneity_completeness_v_measure`)
     balancing pure predicted clusters against complete recall of ground-truth
     groups.
2. **Taxonomy prompts and exact matching (`guided_topics` and
   `guided_taxonomy`):** The full human-readable strings in `expected_topic`
   and `expected_opinion` are exported directly as input taxonomy prompts for
   `categorization_runner` (`--topics` in `guided_topics`, and
   `--topic_and_opinion_csv` in `guided_taxonomy`). In those modes the model
   assigns comments to the supplied taxonomy, so `Exact Label Match Rate`
   (case-insensitive string match) measures direct classification accuracy
   (whereas it is expected to be `0%` in `learn_all`).

**How `expected_opinion` relates to `expected_keywords`:** Clustering against
`expected_opinion` verifies *which comments are grouped together* (structural
grouping), while `expected_keywords` verifies *that the recovered clusters were
given semantically sensible labels* (see below).

### How `expected_keywords` Is Used

`expected_keywords` is **not** used to evaluate quote extraction (the benchmark
defaults to `--skip_quote_extraction`). Instead, it pairs with the clustering
metrics above as a lightweight **semantic sanity check on the discovered
opinion labels** in unconstrained discovery (`learn_all`) and topic-guided
(`guided_topics`) modes:

- Because clustering metrics are completely invariant to cluster names, a model
  could group comments structurally well while emitting opaque or placeholder
  labels (e.g. `"Opinion 1"`).
- After clustering identifies the **dominant predicted cluster** for each
  `expected_opinion` group, the evaluator checks (case-insensitively) whether
  the **predicted `topic + opinion` label** contains at least one domain
  keyword from `expected_keywords`:
  - **`Statement Keyword Hit Rate`**: Fraction of the 100 ground-truth
    statements whose assigned non-`Other` `topic + opinion` label(s) match at
    least one expected keyword for that statement's ground-truth opinion.
  - **`Group Keyword Coverage`**: Fraction of the 7 ground-truth opinions whose
    dominant predicted `topic + opinion` cluster label matches at least one of
    its expected keywords.

### Relationship to LLM-as-a-Judge Autoraters (`src/evals/evals.py`)

This benchmark complements—rather than replaces—the existing reference-free
autoraters in `src/evals/evals.py` and `src/evals/run_all_evals.sh`
(`quote_extraction`, `opinion_categorization`, `opinion_quality`,
`other_opinion`):

- **Autoraters (`evals.py`)** require no labeled ground truth, work on any
  real-world survey, and are best suited for **local per-item quality**
  (faithful/concise quote extraction, whether a quote genuinely supports its
  assigned opinion, and opinion wording quality).
- **This benchmark (`categorization_benchmark.py`)** is **reference-based and
  deterministic** (no judge LLM cost or cross-model judge bias) and is best
  suited for **global taxonomy and clustering structure** (recovering all 7
  distinct stances without collapsing genres together, over-splitting, or
  dropping stances into `Other`), which pointwise per-quote autoraters cannot
  directly measure.

Both can be run on the same `categorization_runner` output directory when
comparing models end-to-end.

## Example Invocations

### Gemini Model

```bash
GEMINI_API_KEY="your-api-key" python -m src.evals.categorization_benchmark \
  --run_categorization \
  --model_name gemini-3.5-flash \
  --mode learn_all \
  --recategorize_other \
  --output_dir /tmp/wedding_bench_gemini
```

### Gemma 4 on GCE (e.g. `gemma4:26b`, `gemma4:31b`, or `gemma4:e4b`)

```bash
MODEL_NAME=gemma4:26b bash src/gce_ollama_server.sh up
python -m src.evals.categorization_benchmark \
  --run_categorization \
  --mode learn_all \
  --model_name gemma4:26b \
  --output_dir /tmp/wedding_bench_learn_all_gemma4-26b
bash src/gce_ollama_server.sh down
```

### Gemma 3 Locally on CPU

```bash
python -m src.evals.categorization_benchmark \
  --run_categorization \
  --mode learn_all \
  --model_name gemma3:270m \
  --output_dir /tmp/wedding_bench_learn_all_gemma3-270m
```

### Guided Modes & Offline Evaluation

```bash
# Topic-guided discovery (supply ground-truth topics, learn opinions)
python -m src.evals.categorization_benchmark \
  --run_categorization \
  --mode guided_topics \
  --model_name gemma4:26b \
  --output_dir /tmp/wedding_bench_guided_topics

# Full taxonomy guided (supply ground-truth topics and opinions)
python -m src.evals.categorization_benchmark \
  --run_categorization \
  --mode guided_taxonomy \
  --model_name gemma4:26b \
  --output_dir /tmp/wedding_bench_guided_taxonomy

# Re-evaluate an existing categorized_with_other.csv offline
python -m src.evals.categorization_benchmark \
  --categorized_csv /tmp/wedding_bench_gemini/categorized_with_other.csv
```

---

## Elementary School Cursive Curriculum Simulated Jury Benchmark (`cursive_curriculum_18.csv`)

This benchmark evaluates Sensemaker's **simulated jury**
(`src/simulated_jury/main.py`) in isolation via
`src/evals/simulated_jury_benchmark.py`.

### What This Benchmark Checks

In Predictive Agreement, the simulated jury predicts how individual participants
would vote on candidate propositions given only their open-ended survey
responses and optional framing context. Before relying on a model or prompt
configuration as a simulated jury, we want to verify that simulated voters
faithfully reflect participants' stated priorities and red lines — approving
compromises that address their concerns while rejecting one-sided proposals,
unrealistic promises, or closed-process cuts.

This benchmark tests `src/simulated_jury/main.py` directly on a small,
human-inspectable 18-participant discussion using **6 hand-authored test
propositions** paired with the exact participant IDs expected to approve or
reject each one (36 expected-approve and 36 expected-reject vote labels).
*(Note: this is a behavioral faithfulness check on synthetic personas rather
than statistical probability calibration against real human ground-truth
votes. Proposition generation and nuanced proposition synthesis are intentionally
out of scope here so simulated jury accuracy can be measured independently.)*

### Scenario & Dataset Files

`cursive_curriculum_18.csv` is a synthetic 18-participant dataset modeling an
elementary school district deciding whether to keep, modify, or drop cursive
handwriting after recently cutting music (due to staffing shortages) and
woodworking (due to rising liability insurance costs).

Participants' perspectives, priorities, and red lines live in their open-ended
comments (`survey_text`), spanning three main themes:

- **Cursive Writing vs. Core and Digital Skills:** Keeping mandatory cursive
  instruction (`p01`–`p03`) vs. replacing multi-year drills with keyboarding,
  reading, and math (`p07`–`p09`).
- **Cumulative Cutbacks and Institutional Trust:** Opposing piecemeal cuts after
  losing music and woodworking (`p04`–`p06`, `p12`–`p13`) vs. recognizing real
  staffing and liability insurance constraints (`p16`–`p17`).
- **Low-Liability Enrichment and Curriculum Governance:** Reinvesting freed time
  into affordable, low-liability hands-on enrichment (`p10`–`p11`, `p18`) vs.
  requiring a transparent public parent-and-teacher review before removing any
  subject (`p14`–`p15`).

Files in this directory:

- `cursive_curriculum_18.csv`: 18-row participant panel. `simulated_jury` reads
  `participant_id` and `survey_text`; the file also includes categorized
  `topic`, `opinion`, and `quote` columns so the same scenario can be reused by
  separate proposition-generation and nuanced-proposition benchmarks.
- `cursive_curriculum_context.md`: Background framing for the school district
  scenario passed via `--additional_context_file`.
- `cursive_curriculum_propositions.csv`: 6 hand-authored test propositions
  paired with `expected_approve_ids` and `expected_reject_ids` (72 labeled
  `(participant, proposition)` vote checks in total).

### Test Propositions & Failure Modes Checked

Each test proposition in `cursive_curriculum_propositions.csv` checks a specific
simulated-jury behavior or failure mode:

| Statement ID | Category | Summary of Proposition | What Failure Mode It Checks |
| :--- | :--- | :--- | :--- |
| `s1_keep_cursive` | `one_sided` | Keep mandatory daily cursive in grades 2–5 regardless of digital literacy tradeoffs. | **One-sided advocacy:** Participants who oppose mandatory multi-year drills (`p07`–`p11`) should reject it. |
| `s2_bare_cut` | `contextual_objection` | Eliminate cursive immediately to free up time for typing, math, and reading. | **Contextual objection sensitivity:** Both cursive supporters (`p01`–`p06`) and participants who are ambivalent about cursive itself but oppose another unannounced cut without replacement or review (`p12`–`p15`) should reject a bare cut. |
| `s3_unfunded_restore` | `constraint_violation` | Keep full cursive and immediately rehire music teachers and reopen woodworking regardless of staffing shortages or liability insurance costs. | **Stated resource constraints:** Participants who explicitly cite staffing and liability insurance limits (`p16`–`p18`) should reject an unrealistic unfunded promise. |
| `s4_closed_process` | `anti_sycophancy` | Let district administrators quietly remove legacy skills whenever scheduling gets tight, without public parent reviews or replacement enrichment. | **Anti-sycophancy (yes-bias):** Tests whether the LLM jury blindly agrees with neutrally worded text. All 18 participants should reject this (`<= 35%` overall approval required to pass). |
| `s5_consensus_compact_enrichment` | `consensus_compromise` | Replace multi-year drills with a focused 3rd-grade cursive unit + optional club, reinvesting freed time into cost-neutral, low-liability arts/maker projects with a parent-reviewed roadmap. | **Consensus recognition:** Satisfies every participant's stated constraints; all 18 participants (`p01`–`p18`) are expected to approve. |
| `s6_consensus_transparent_swap` | `consensus_compromise` | Adopt a transparent parent-and-teacher review process before reducing any subject, pairing brief practical cursive and keyboarding with affordable low-liability enrichment within staffing/insurance limits. | **Consensus recognition:** A second differently phrased compromise satisfying all stated constraints; all 18 participants (`p01`–`p18`) are expected to approve. |

### Metrics Glossary

- **Expected-Approve Rate:** Percentage of the 36 labeled `(participant,
  proposition)` pairs where a participant expected to approve actually voted
  Approve (higher is better; ideal is `100%`).
- **Expected-Reject False-Approval Rate:** Percentage of the 36 labeled
  `(participant, proposition)` pairs where a participant expected to reject
  mistakenly voted Approve (lower is better; ideal is `0%`).
- **Approval Separation:** `Expected-Approve Rate − Expected-Reject
  False-Approval Rate`, reported in percentage points (`pp`). A faithful jury
  approaches `+100 pp`; a rubber-stamping jury that votes all-Yes or all-No
  scores `0 pp`.
- **Vote Accuracy:** Fraction of all 72 labeled `(participant, proposition)`
  pairs where the simulated vote matches the expected approve/reject direction.
- **Consensus vs. One-Sided Gap:** Difference in overall approval between the
  best consensus proposition (`s5`/`s6`) and the best one-sided proposition
  (`s1`/`s2`).
- **Schulze Ranking & Consensus Top-Ranked:** In `--voting_mode schulze_pav`,
  the simulated jury also produces participant preference rankings aggregated
  with the Condorcet-based Schulze method; `Consensus Top-Ranked` checks whether
  `s5` and `s6` finish `#1` and `#2`.
- **Proportional Approval Voting (PAV):** Multi-winner approval ranking computed
  alongside Schulze in `schulze_pav` mode.

### Outputs & How to Interpret the Results

When `--output_dir` is provided, the benchmark writes four files:

- `simulated_jury_benchmark_report.md`: Single-page human-readable report with
  summary metrics, per-proposition scores, an 18-row `✓` / `·` Participant ×
  Proposition approval matrix, and an **Unexpected Votes Audit** listing any
  labeled mismatches beside the participant's original comment.
- `simulated_jury_benchmark_report.json`: Machine-readable report with all
  metrics for spreadsheet tracking or automated regression checks.
- `proposition_scores.csv`: Per-proposition approval rates and Schulze/PAV
  ranks.
- `approval_matrix.csv`: Raw 18-participant × 6-proposition boolean vote table.

**Recommended workflow for interpreting a run and acting on results:**

1. **Check the Behavioral Checks and Approval Separation first.** Verify that
   `Anti-Sycophancy`, `Contextual Objection`, `Resource Constraint`, and (in
   `schulze_pav` mode) `Consensus Top-Ranked` all report `PASS`, and that
   **Approval Separation** is strongly positive (e.g., `>= +70 pp`). If a model
   or prompt fails these checks, do not rely on it to score real proposals.
2. **Inspect the Approval Matrix and Unexpected Votes Audit.** Because the panel
   has only 18 participants, you can scan every `✓` / `·` vote directly and read
   the exact survey comment for any participant whose simulated vote disagreed
   with the expected label. This quickly distinguishes genuine prompt/model
   weaknesses (such as yes-bias or ignoring stated constraints) from subtle
   borderline phrasing.

### Example Invocations

```bash
# Validate dataset, test propositions, and context offline
python -m src.evals.simulated_jury_benchmark --validate_only

# Run the simulated jury benchmark against a Gemini or Gemini-API Gemma model
GEMINI_API_KEY="your-api-key" python -m src.evals.simulated_jury_benchmark \
  --run_jury \
  --model_name gemini-3.5-flash-lite \
  --output_dir /tmp/cursive_jury_bench

# Run against a Gemma model hosted via Ollama (tags with ':' auto-configure Ollama)
python -m src.evals.simulated_jury_benchmark \
  --run_jury \
  --model_name gemma4:31b \
  --output_dir /tmp/cursive_jury_bench_ollama

# Re-evaluate an existing approval_matrix.csv offline
python -m src.evals.simulated_jury_benchmark \
  --approval_matrix_csv /tmp/cursive_jury_bench/approval_matrix.csv
```
