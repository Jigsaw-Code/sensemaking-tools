# Predictive Agreement

Large-scale civic consultations often struggle to move from open-ended public input to concrete municipal proposals that enjoy broad support. Early drafts frequently polarize along demographic, geographic, or partisan lines, and organizers rarely have a fast, principled way to test whether specific amendments address skeptics' concerns without alienating existing supporters.

**Predictive Agreement** is a deliberative sensemaking methodology building on prior consensus-finding work — including Google DeepMind's *Habermas Machine*, Jigsaw's *We The People* national deliberation project, and earlier *Sensemaking Tools* pilots. Extending that foundation from high-level shared-value statements to **actionable municipal proposals** (first piloted in Chattanooga with Change.org), these tools ground proposal revisions in local reference documents and real demographic trade-offs rather than abstract sentiment alone.

## Deliberative Phases (Create → Debate → Rank)

Predictive Agreement plugs into a multi-stage civic consultation organized around three phases. Partners can run the full sequence end-to-end or adopt individual tracks independently:

- **Create (Public Goal Discovery):** Collect open-text responses from a broad public survey to surface and rank shared community goals ([Public Goal Discovery](public_goals.md)). Organizers and subject-matter experts then translate those top-ranked goals into an initial slate of concrete, actionable draft proposals.
- **Debate (Deliberation & Proposal Refinement):** Gather participant reactions to those initial proposals — via moderated small-group breakout discussions, structured pre/post surveys, or both. Organize feedback by demographic segment, draft corpus-grounded amendments addressing skeptics' concerns, simplify candidates into plain English, and score them with a Simulated Jury to identify bridging revisions ([Actionable Proposal Refinement](actionable_proposals.md)).
- **Rank (Validation & Final Selection):** Field a broad live validation survey comparing the top bridging proposal revisions against original baselines (or competing options) to confirm public support and select the final slate.

## Core Building Blocks

- **Public Goal Discovery:** Discovers nested topics and opinions from open-text survey responses, drafts and deduplicates candidate goals, and selects a public-goal slate balancing strongest overall support with broad representation using a Simulated Jury with Schulze-PAV.
- **Actionable Proposal Refinement:** Summarizes breakout transcripts, classifies per-proposal stances, synthesizes segment-conditioned feedback dossiers, drafts corpus-grounded amendments via an iterative refinement agent, simplifies drafts into plain English, and supports optional post-hoc quality audits.
- **Simulated Juries & Social-Choice Bridging:** Prompts a model to predict participant votes from past participation data, estimates support across demographic groups, and selects slates balancing strong overall support with broad representation (**Schulze-PAV**) or bridging revisions that ensure no demographic segment is negatively affected without the opportunity to dissent (**MinMax** and **Group-Informed Consensus**).

## Documentation Guide

| Guide | Turnkey Runner | What It Covers |
| --- | --- | --- |
| [Public Goal Discovery](public_goals.md) | [run_public_goals.sh](../../src/workflows/predictive_agreement/run_public_goals.sh) | End-to-end **Create** workflow: survey CSV schema, turnkey runner, and stage-by-stage `python3 -m src.*` commands from categorization through Schulze-PAV goal ranking. |
| [Actionable Proposal Refinement](actionable_proposals.md) | [run_actionable_proposals.sh](../../src/workflows/predictive_agreement/run_actionable_proposals.sh) | End-to-end **Debate → Rank** workflow: input schemas, turnkey runner, transcript processing, segment feedback dossiers, corpus-grounded agentic refinement, plain-English simplification, MinMax bridging, and post-hoc audits. |
| [Simulated Juries and Social Choice](simulated_juries_and_social_choice.md) | — | Cross-cutting guide to configuring Simulated Juries and choosing between Schulze-PAV, MinMax bridging, and Group-Informed Consensus metrics. |

## Prerequisites & Setup

Run all commands from the repository root with your Python virtual environment activated. You can run either workflow end-to-end using the bash runners under `src/workflows/predictive_agreement/`, or invoke each stage individually via `python3 -m src.<module>` when you want to inspect intermediate outputs (topic trees, feedback dossiers, refined drafts) between stages.

```bash
# Install core repository dependencies.
pip install -r requirements.txt

# Export your Gemini API key (used by all pipeline stages).
export GEMINI_API_KEY="your-api-key"
```

Optional components for [Actionable Proposal Refinement](actionable_proposals.md):

- **Agentic Refinement SDK:** `src.proposition_refinement.agentic.refiner` requires the optional `google-antigravity` package in your Python environment.
- **Local Reference Corpus (Optional):** Place local municipal charters, codes, budgets, or statutes as `.md`, `.txt`, `.csv`, or `.json` files in a local folder and pass it via `--corpus_dir` so the refinement agent verifies feasibility against primary documents.
- **Context Framing Files (Optional):** Pass a plain-text or Markdown file via `--additional_context_file` to give LLM stages consultation-specific topic scope, geographic context, or drafting guidance without modifying code.
