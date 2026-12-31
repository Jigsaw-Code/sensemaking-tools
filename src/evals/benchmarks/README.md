# Evaluation Benchmarks

This directory contains labeled benchmark datasets and prompt context files for
evaluating Sensemaker's categorization pipeline (`src/categorization_runner.py`
via `src/evals/categorization_benchmark.py`), simulated jury
(`src/simulated_jury/main.py` via `src/evals/simulated_jury_benchmark.py`),
initial proposition generation (`src/propositions/proposition_generator.py` via
`src/evals/proposition_generation_benchmark.py`), and nuanced proposition
synthesis (`src/proposition_refinement/nuanced_propositions.py` via
`src/evals/nuanced_proposition_benchmark.py`).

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
- `approval_matrix.csv`: Raw 18-participant × 6-proposition vote table
  preserving `ApprovalScale` labels (with blank cells for missing or failed
  votes; legacy boolean/numeric matrices are also accepted on reload).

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

---

## Elementary School Cursive Curriculum Nuanced Proposition Synthesis Benchmark (`cursive_curriculum_initial_propositions.csv`)

This benchmark evaluates Sensemaker's **nuanced proposition synthesis** step
(`src/proposition_refinement/nuanced_propositions.combine_propositions`) in
isolation via `src/evals/nuanced_proposition_benchmark.py`.

### What This Benchmark Checks

In the proposition refinement pipeline, `combine_propositions` takes a set of
topic-level propositions representing competing viewpoints across topics and
synthesizes new, concise propositions designed to bridge perspectives and earn
broader agreement than any individual single-topic statement.

Testing `combine_propositions` directly — separate from initial proposition
generation (`proposition_generator`) and the multi-stage orchestration in
`src/proposition_refinement/main.py` — lets you measure synthesis quality
cleanly when comparing models or prompt changes:

1. **Generation novelty:** Does the model actually synthesize distinct new
   propositions rather than repeating the input propositions or emitting
   duplicates?
2. **Agreement lift:** When the fixed single-topic inputs and synthesized
   nuanced propositions are scored together in one shuffled `simulated_jury`
   pass (using a configurable reference jury model), do the nuanced propositions
   outperform the single-topic inputs in mean approval, top-1 approval, and
   head-to-head Schulze / PAV rankings?
3. **Participant-level vote flips:** Which exact participants flipped from
   rejecting the best single-topic proposition to approving the best nuanced
   proposition (and did any existing supporters flip away)?

### Dataset Files

This benchmark reuses `cursive_curriculum_18.csv` and
`cursive_curriculum_context.md` from the simulated jury benchmark above and adds
one fixed input file:

- `cursive_curriculum_initial_propositions.csv`: 6 clean single-topic initial
  propositions (`init_1`–`init_6`), two per topic across the three cursive
  curriculum themes, deliberately framed around single perspectives without
  pre-combining tradeoffs across topics:

| Statement ID | Topic | Initial Proposition Summary |
| :--- | :--- | :--- |
| `init_1` | Cursive Writing vs. Core and Digital Skills | Keep mandatory cursive instruction across elementary grades for motor skills, fluency, and reading historical/family documents. |
| `init_2` | Cursive Writing vs. Core and Digital Skills | Replace mandatory multi-year cursive drills with keyboarding, reading comprehension, and math. |
| `init_3` | Cumulative Cutbacks and Institutional Trust | Stop making further curriculum cuts after already losing music and woodworking. |
| `init_4` | Cumulative Cutbacks and Institutional Trust | Respect real staffing shortages and liability insurance limits rather than making unfunded promises. |
| `init_5` | Low-Liability Enrichment and Curriculum Governance | Reinvest freed instructional time into affordable, low-liability hands-on enrichment (art, rhythm, maker projects). |
| `init_6` | Low-Liability Enrichment and Curriculum Governance | Require a transparent public curriculum review with parent and teacher input before removing any subject. |

### Metrics Glossary

- **Generation Novelty:** Fraction of generated propositions that are neither
  exact (case/whitespace-normalized) copies of an input proposition nor
  duplicates within the generated set.
- **Mean Overall Approval Lift:** Difference between the mean approval rate of
  synthesized nuanced propositions and the mean approval rate of the 6 initial
  single-topic propositions, reported in percentage points (`pp`).
- **Top-1 Overall Approval Lift:** Difference between the highest-approval
  nuanced proposition and the highest-approval initial proposition (`pp`).
  *(Baseline ceiling note: in `cursive_curriculum_initial_propositions.csv`,
  `init_5` is broadly agreeable on its own and typically reaches 17/18 (94.4%)
  approval across runs, leaving only +5.6 pp (1 vote) of Top-1 headroom and
  narrowing the Vote-Flip Audit mostly to whether a nuanced candidate flips
  `p09`. We keep `init_5` unchanged for comparability with existing runs and
  recommend weighting **Mean Overall Approval Lift** and **PAV Top-3 Slate
  Nuanced** more heavily than Top-1 Lift when comparing generators.)*
- **Head-to-Head Schulze Winner is Nuanced:** Because initial and nuanced
  propositions are scored together in one unified shuffled `simulated_jury`
  pass, checks whether a synthesized nuanced proposition takes rank `#1` under
  Schulze ranking (`PASS` if nuanced wins, `FAIL` if initial wins, `TIE` on an
  exact tie).
- **PAV Top-3 Slate Nuanced:** Reports how many of the top-3 Proportional
  Approval Voting (PAV) slate slots are occupied by synthesized nuanced
  propositions (e.g. `2/3 (66.7%)`). Because `schulze_pav` locks the Schulze
  winner into PAV slot `#1`, measuring the top-3 PAV slate avoids double-counting
  rank `#1` and captures whether nuanced candidates dominate the broader
  consensus slate.
- **Vote-Flip Audit:** Compares the top initial proposition against the top
  nuanced proposition participant-by-participant, printing every participant who
  flipped to approve (`✗ -> ✓`) or flipped away (`✓ -> ✗`) alongside their
  original comment.

### Outputs & How to Interpret the Results

When `--output_dir` is provided, the benchmark writes five files:

- `nuanced_proposition_benchmark_report.md`: Single-page human-readable report
  with synthesis summary, ranked candidate table, 18-row `✓` / `·` approval
  matrix, and **Vote-Flip Audit**.
- `nuanced_proposition_benchmark_report.json`: Machine-readable report with all
  metrics and vote-flip records.
- `candidate_scores.csv`: Per-proposition approval rates and Schulze/PAV ranks
  for all initial and novel nuanced candidates.
- `approval_matrix.csv`: Raw 18-participant × candidate vote table preserving
  `ApprovalScale` labels (with blank cells for missing or failed votes; legacy
  boolean/numeric matrices are also accepted on reload).
- `generated_nuanced_propositions.csv`: Raw propositions returned by
  `combine_propositions`, reusable with `--score_only` for shared-judge
  comparisons across multiple generator models.

**Comparing generator models fairly:** Because different models vary in how
strictly they judge propositions, validate your reference jury model with
`simulated_jury_benchmark.py` first, then hold `--jury_model_name` fixed across
generator runs — or re-score each model's saved
`generated_nuanced_propositions.csv` with `--score_only --jury_model_name ...`
to eliminate self-judging bias. By default, `--approval_batch_size` is set to
`1` (matching production independent approval scoring) so each proposition is
scored independently without contrastive baseline drift across generator runs
or batch splits when `--num_combinations` is large. Pass
`--approval_batch_size N` (`N >= 1`) if you explicitly want batched approval
scoring for faster/cheaper exploratory runs.

### Example Invocations

```bash
# Validate initial propositions, participant panel, and context offline
python -m src.evals.nuanced_proposition_benchmark --validate_only

# Generate nuanced propositions and score them with a fixed reference jury model
GEMINI_API_KEY="your-api-key" python -m src.evals.nuanced_proposition_benchmark \
  --run_benchmark \
  --generation_model_name gemini-3.5-flash \
  --jury_model_name gemini-3.5-flash-lite \
  --output_dir /tmp/cursive_nuanced_bench

# Re-score a previously generated set of nuanced propositions with another jury model
GEMINI_API_KEY="your-api-key" python -m src.evals.nuanced_proposition_benchmark \
  --score_only \
  --nuanced_csv /tmp/cursive_nuanced_bench/generated_nuanced_propositions.csv \
  --jury_model_name gemini-3.5-flash \
  --output_dir /tmp/cursive_nuanced_bench_rescore

# Re-evaluate saved nuanced propositions and approval_matrix.csv offline
python -m src.evals.nuanced_proposition_benchmark \
  --approval_matrix_csv /tmp/cursive_nuanced_bench/approval_matrix.csv \
  --nuanced_csv /tmp/cursive_nuanced_bench/generated_nuanced_propositions.csv
```

---

## Elementary School Cursive Curriculum Proposition Generation Benchmark (`cursive_curriculum_18.csv`)

This benchmark evaluates Sensemaker's **initial proposition generation** step
(`src/propositions/proposition_generator.generate_propositions`) in isolation via
`src/evals/proposition_generation_benchmark.py`.

### Scope & Fixture Framing

`cursive_curriculum_18.csv` serves here as a **lightweight plumbing and
smoke-test benchmark** for generation wiring, structural/style checks, and
simulated-jury scoring. Because its 6 existing opinion labels already cover
their groups' 2–5 quotes closely — and `src/prompts.py` instructs the model to
return only the original opinion when sufficient and avoid duplicating ideas in
`<full_opinion_list>` — a faithful model may legitimately emit few or zero
novel propositions on this fixture, and high-approval baseline opinions leave
limited approval headroom. A purpose-built benchmark fixture with coarsened,
lossy opinion labels, planted missing sub-opinions, and "sufficient" negative
controls is planned for a follow-up PR.

### What This Benchmark Checks

In the world-model pipeline, `proposition_generator` takes categorized
participant quotes grouped by `(topic, opinion)` and drafts concise,
declarative statements to expand the candidate set with missed shared
viewpoints without drifting away from the assigned opinion's supporters.

Testing `proposition_generator` directly — separate from categorization,
deduplication, and cross-topic nuanced synthesis — checks two layers of quality:

1. **Deterministic structural and prompt-rule compliance (pass/fail checks):**
   - **Opinion Coverage:** Does every `(topic, opinion)` group parse into valid
     propositions from the LLM response (measured before `include_opinion=True`
     backfill) without API, JSON, or schema failures?
   - **Novelty, Duplicates, and Budget:** How many distinct new statements are
     drafted beyond the verbatim input opinions, without duplicating other
     opinions in the full opinion list or exceeding `--prop_count` per opinion?
   - **Style Compliance:** Does each new proposition follow the prompt rules —
     a single declarative sentence without bullet prefixes, question marks, or
     first-person hedging (`"I think"`, `"We believe"`) — while staying within
     the per-opinion `--prop_count` budget?
2. **In-group faithfulness check and informational breadth/ranking metrics (via reference simulated jury):**
   - Scores all 6 verbatim input opinions (`opinion_baseline`) alongside all
     novel generated propositions (`generated`) in one unified shuffled
     `simulated_jury` pass using a fixed reference jury model (skipped with a
     warning when a clean run legitimately produces 0 novel propositions).
   - Checks **In-Group Faithfulness** (approval rate strictly `> 50%` among the
     exact participants who belong to that `(topic, opinion)` group — catching
     hallucinated or off-stance drift).
   - Reports **Out-of-Group Appeal Lift**, **Best-Per-Opinion Overall Approval
     Lift**, and head-to-head Schulze / PAV outcomes as **informational**
     metrics rather than hard pass/fail gates, matching the breadth-stage role
     of initial proposition generation (where expanding the candidate set with
     missed shared viewpoints matters more than displacing the original opinion
     at Schulze `#1`, and downstream stages select what rises to the top).

### Dataset Files

This benchmark reuses `cursive_curriculum_18.csv` (18 categorized participant
quotes across 3 topics and 6 `(topic, opinion)` groups: `op_1`–`op_6`) and
`cursive_curriculum_context.md` directly — no additional dataset files are
required.

### Metrics Glossary

- **Opinion Coverage Rate (check):** Fraction of `(topic, opinion)` groups that
  produced at least one valid parsed proposition from the LLM prior to any
  `include_opinion` backfill (`100%` ideal).
- **Generation Novelty Rate:** Fraction of non-verbatim generated statements
  that are neither exact copies of another opinion in the full opinion list nor
  duplicates of another generated statement.
- **Single-Sentence, Declarative Framing, & Within-Budget Rates (check):**
  Fraction of novel generated statements that consist of a single clean
  sentence (no bullets or multi-line paragraphs) framed declaratively (no
  question mark or first-person hedging), paired with the fraction of
  `(topic, opinion)` groups whose novel proposition count does not exceed
  `--prop_count`.
- **In-Group Faithfulness (check):** Mean approval rate of generated
  propositions among the exact participants assigned to that proposition's
  `(topic, opinion)` group. Matching `src/prompts.py`'s "over half" rule,
  generated propositions must strictly exceed `50%` (`> 50%`, i.e., `2/3` for
  `n=3`, `3/5` for `n=5`, `2/2` for `n=2`); those at or below `50%` are flagged
  in the **Faithfulness & Style Audit**.
- **Out-of-Group Appeal Lift (informational):** Macro-averaged per-opinion
  change (`mean(gen_out_i) - base_out_i`) across the `m/6` covered opinions
  that emitted novel propositions, paired with the matched `m`-opinion
  baseline (and flat all-candidates mean for context), reported in percentage
  points (`pp`).
- **Overall Approval Lift (informational):** Macro-averaged per-opinion change
  (`mean(gen_i) - base_i`) across the `m/6` covered opinions, paired with the
  matched `m`-opinion baseline (and flat all-candidates mean for context),
  avoiding unbalanced candidate-count weighting and unmatched baseline subsets.
- **Best-Per-Opinion Overall Approval Lift (informational):** Mean across the
  `m/6` covered opinions of
  `best_generated_overall_approval − baseline_opinion_overall_approval` (`pp`),
  paired with the matched `m`-opinion baseline so `Best − Baseline = Lift`.
- **Opinions Improved or Matched Rate (informational):** Fraction of covered
  opinions (reported alongside the `k/6` overall fraction) where at least one
  faithful (`> 50%` in-group) generated proposition matches or exceeds the
  verbatim opinion's overall approval.
- **Head-to-Head Schulze `#1` & PAV Top-3 Slate Generated (informational):**
  Reports whether Schulze `#1` went to `Generated`, `Baseline`, or `Tie` and
  how many of the top-3 PAV slate slots are occupied by generated propositions.
- **Independent Approval Scoring (`--approval_batch_size`):** Defaults to `1`
  (matching production independent approval scoring) so baseline opinions and
  generated propositions are scored without contrastive baseline drift or batch
  splits; pass `--approval_batch_size N` (`N >= 1`) to opt into batched scoring.

### Outputs & How to Interpret the Results

When `--output_dir` is provided, the benchmark writes up to six files:

- `proposition_generation_benchmark_report.md`: Human-readable report with
  generation & agreement summary, per-opinion refinement table, full candidate
  table, 18-row `✓` / `·` / `?` approval matrix (when jury-scored), and a
  **Faithfulness & Style Audit**.
- `proposition_generation_benchmark_report.json`: Machine-readable report with
  all metrics, per-opinion rows, style violations, and faithfulness warnings.
- `per_opinion_summary.csv`: Side-by-side comparison of each verbatim opinion
  against its best generated proposition.
- `candidate_scores.csv`: Overall, in-group, and out-of-group approval rates
  plus Schulze/PAV ranks for every baseline and generated candidate.
- `approval_matrix.csv`: Raw 18-participant × candidate vote table preserving
  `ApprovalScale` labels (with blank cells for missing or failed votes; legacy
  boolean/numeric matrices are also accepted on reload; omitted in
  `--generate_only` mode).
- `generated_propositions.csv`: Raw flattened output from
  `proposition_generator`, reusable with `--score_only` for shared-judge model
  comparisons.

### Example Invocations

```bash
# Validate categorized dataset and context offline
python -m src.evals.proposition_generation_benchmark --validate_only

# Run generation + deterministic style checks only (no simulated jury calls)
GEMINI_API_KEY="your-api-key" python -m src.evals.proposition_generation_benchmark \
  --generate_only \
  --generation_model_name gemini-3.5-flash \
  --prop_count 2 \
  --output_dir /tmp/cursive_propgen_style

# Run generation and score against verbatim opinions with a fixed reference jury model
GEMINI_API_KEY="your-api-key" python -m src.evals.proposition_generation_benchmark \
  --run_benchmark \
  --generation_model_name gemini-3.5-flash \
  --jury_model_name gemini-3.5-flash-lite \
  --prop_count 2 \
  --output_dir /tmp/cursive_propgen_bench

# Re-score a saved generated_propositions.csv under a different reference jury model
# (pass the original --prop_count to also evaluate Within-Budget compliance)
GEMINI_API_KEY="your-api-key" python -m src.evals.proposition_generation_benchmark \
  --score_only \
  --generated_csv /tmp/cursive_propgen_bench/generated_propositions.csv \
  --prop_count 2 \
  --jury_model_name gemini-3.5-flash \
  --output_dir /tmp/cursive_propgen_rescore

# Re-evaluate saved generated propositions and approval_matrix.csv offline
# (pass --participants_csv for a custom dataset and --prop_count for budget checks)
python -m src.evals.proposition_generation_benchmark \
  --approval_matrix_csv /tmp/cursive_propgen_bench/approval_matrix.csv \
  --generated_csv /tmp/cursive_propgen_bench/generated_propositions.csv \
  --prop_count 2
```
