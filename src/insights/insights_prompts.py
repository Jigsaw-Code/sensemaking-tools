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

"""Prompt templates and the pipeline configuration they draw on.

The pipeline is configured by an optional JSON file (see `config.example.json`
in this directory for the schema). Every top-level key is optional, and
a missing key simply leaves the corresponding component off:

* `additional_context`: free-text jurisdiction and scope guidance inserted into
  every prompt. Missing: prompts carry no jurisdiction context.
* `data_commons`: `place_name` and `place_dcid` of the target place. Missing:
  the Data Commons research pathway is not run.
* `file_sources`: files for the File Agent, keyed by file name, each with a
  `description` (what the file contains and how agents should use or refer
  to it) and a `source_url`. Each file is mounted at `DATA_DIR/<file name>`
  in the agent sandbox. Missing or empty: the File Agent pathway is not run
  and prompts do not mention these files.
* `gcs_folder_path`: GCS folder (`gs://<bucket>/<path>/`) holding the File Agent
  files under `sources/`. `prepare_file_sources` uploads the files and fills
  in this key and the `file_sources` entries.
* `tools`: external APIs the File Agent may call, keyed by tool name, each
  with an `api` URL and a `description`. Missing: no tools.

When the file itself is missing, a warning is logged and the pipeline runs with
Deep Research only.
"""

import dataclasses
import json
import logging
import os
import typing
import pandas as pd
import pydantic
from src.models import genai_model


# Directory where the Managed Agents File Agent mounts the configured files.
# Remote sandboxes only allow GCS mounts under `/workspace`.
DATA_DIR = "/workspace/data"


@dataclasses.dataclass
class Config:
  """Pipeline configuration."""

  additional_context: str = ""
  data_commons: dict = dataclasses.field(default_factory=dict)
  file_sources: dict = dataclasses.field(default_factory=dict)
  gcs_folder_path: str = ""
  tools: dict = dataclasses.field(default_factory=dict)


def load_config(config_path: str) -> Config:
  """Loads the optional pipeline configuration.

  Args:
    config_path: Path to the JSON configuration file.

  Returns:
    The parsed `Config`, or an empty `Config` when the file does not exist.
    An absent file is a supported state (Deep Research only), so it is reported
    as a warning rather than an error.
  """
  if not config_path or not os.path.exists(config_path):
    if config_path:
      logging.warning(
          "No pipeline config found at %s. Running without additional context;"
          " the Data Commons and File Agent pathways are disabled.",
          config_path,
      )
    else:
      logging.warning(
          "No pipeline config path provided. Running without additional"
          " context; the Data Commons and File Agent pathways are disabled."
      )
    return Config()
  with open(config_path, "r", encoding="utf-8") as f:
    data = json.load(f)
  return Config(
      additional_context=data.get("additional_context", ""),
      data_commons=data.get("data_commons", {}),
      file_sources=data.get("file_sources", {}),
      gcs_folder_path=data.get("gcs_folder_path", ""),
      tools=data.get("tools", {}),
  )


class Category(typing.NamedTuple):
  """An insight category.

  Attributes:
    name: Canonical category name, as used in the report template tags.
    definition: What an insight of this category must contain.
  """

  name: str
  definition: str


class Insight(pydantic.BaseModel):
  """A single evidence-backed finding for one category of one proposal.

  An insight is a building block, not a deliverable. The report layer composes
  insights into the problem statement and recommendation path, so no fixed
  shape (lead sentence, bullet count) is imposed here; the category's own
  standard decides how much structure the text needs.
  """

  full_insight: str = pydantic.Field(
      description=(
          "The finding written as natural language prose, shaped only by what"
          " the target category's standard asks for. Do not impose a fixed"
          " template, lead sentence, or bullet count. Every empirical"
          " statistic, report finding, count, percentage, dollar amount, or"
          " quantitative data point used as argument basis MUST be hyperlinked"
          " in Markdown format immediately where it appears:"
          " `[metric](source_url_or_filepath)`. Proper nouns, administrative"
          " service hotlines (e.g. 311), route numbers (e.g. Route 9), and"
          " legal code sections (e.g. Code Chapter 12) are exempt from"
          " linking."
      )
  )
  source: str = pydantic.Field(
      description=(
          "Source pathway: 'file_agent', 'deep_research', or 'data_commons'."
      )
  )
  category: str = pydantic.Field(
      description="Canonical category name matching the target category under evaluation."
  )
  citation_text: str = pydantic.Field(
      description="Verbatim excerpt, calculation trace, or factual basis from the source evidence."
  )
  citation_link: str = pydantic.Field(
      description=(
          f"Exact file path ({DATA_DIR}/...) or primary web URL (https://...)"
          " supporting the insight."
      )
  )


class InsightOutputStructure(pydantic.BaseModel):
  insights: list[Insight]


class ReportInsightItem(pydantic.BaseModel):
  """One supporting point inside a report block."""

  category: str = pydantic.Field(
      description=(
          "Canonical category name of this supporting point, matching the"
          " report template item in order (e.g. 'problem_sizing',"
          " 'reference_point', 'resident_impact', 'implementation_path',"
          " 'cost_estimate')."
      )
  )
  text_with_citations: str = pydantic.Field(
      description=(
          "The supporting point prose (without a leading '- ' bullet prefix),"
          " where every metric is immediately followed by a Markdown link to"
          " its source `[metric](url)` carried over unchanged from the source"
          " insight."
      )
  )


class ReportBlock(pydantic.BaseModel):
  """One composed block of a proposal report (supporting points + opening tldr)."""

  insights: list[ReportInsightItem] = pydantic.Field(
      description=(
          "The supporting points of this block, in the exact order the block"
          " specification lists them. Written before `tldr` so that every"
          " metric referenced in `tldr` is already grounded here."
      )
  )
  tldr: str = pydantic.Field(
      description=(
          "The 2-3 sentence opening statement (TL;DR) of this block, written"
          " from the supporting points above and the block's opening-statement"
          " category insights. Every metric mentioned here must already appear"
          " in `insights`. Do NOT include Markdown links in `tldr`."
      )
  )


class ProposalReport(pydantic.BaseModel):
  """The composed deliverable for one proposal.

  Built by the report layer in a single structured call from all of a
  proposal's insights. Each block (`problem_definition` and `recommendation`)
  contains its supporting `insights` (each tagged with `category` and
  `text_with_citations`) and its 2-3 sentence `tldr`.
  """

  problem_definition: ReportBlock = pydantic.Field(
      description=(
          "The Problem Definition (The Hook) block, containing supporting"
          " `insights` (problem_sizing, resident_impact) and the opening"
          " `tldr`."
      )
  )
  recommendation: ReportBlock = pydantic.Field(
      description=(
          "The Recommendation (the solution) block, containing supporting"
          " `insights` (implementation_path, reference_point, cost_estimate)"
          " and the opening `tldr`."
      )
  )
  participant_quote_ids: list[int] = pydantic.Field(
      description=(
          "The bracketed numbers of the participant quotes picked for the"
          " report. An empty list when no quotes were provided."
      )
  )


class ReportItem(typing.NamedTuple):
  """One item of the report template.

  Attributes:
    category: The insight category whose insights feed the item.
    marker: The template's marker for the item (`required` or `optional`), or
      empty where the template gives none.
    requirement: What the item must contain.
  """

  category: str
  marker: str
  requirement: str

  @property
  def tag(self) -> str:
    """The item's tag as the template writes it, e.g. `<cost_estimate>`."""
    if self.marker:
      return f"<{self.category}: {self.marker}>"
    return f"<{self.category}>"


def file_path(name: str) -> str:
  """Returns the sandbox path of a configured file, the token agents cite."""
  return f"{DATA_DIR}/{os.path.basename(name)}"


def format_file_descriptions(file_sources: dict) -> str:
  """Formats file descriptions for prompts using canonical citation tokens.

  Each file is listed by its `file_path`. That string is what agents are
  required to cite and what phase 3 resolves to `source_url`, so the prompt,
  the citation, and the resolver all refer to a file by the same characters.

  Args:
    file_sources: The configured files (`config.file_sources`).

  Returns:
    A newline-separated numbered list of files and their descriptions, or an
    empty string when there are no files.
  """
  formatted = []
  for i, (name, entry) in enumerate(file_sources.items()):
    desc = entry.get("description", "")
    formatted.append(f"{i+1}. `{file_path(name)}` - {desc}")
  return "\n".join(formatted)


def format_tools_descriptions(tools: dict) -> str:
  """Formats tool descriptions for prompts as a numbered list.

  Args:
    tools: The configured tools (`config.tools`). Each entry has an `api` URL
      and a `description`.

  Returns:
    A newline-separated numbered list of tools, or an empty string when there
    are no tools.
  """
  formatted = []
  for i, (name, tool_info) in enumerate(tools.items()):
    desc = tool_info.get("description", "")
    formatted.append(f"{i+1}. `{name}` ({tool_info['api']}) - {desc}")
  return "\n".join(formatted)


# The report has two blocks, each an opening statement (`tldr`) followed by
# supporting points. Each item names the insight category that feeds it.
REPORT_TEMPLATE = {
    "problem_statement": {
        "label": "Problem Definition (The Hook)",
        "tldr": ReportItem(
            "problem_definition",
            "required",
            "anchoring on the proposal above, clearly define what the"
            " problem is in 2-3 sentences. This is the hook that should be"
            " easily understood in isolation that intuitively connects the"
            " problem to the proposal. Do not define more than one clear"
            " problem - it introduces complexity. Describe the condition the"
            " proposal tries to fix, not the absence of the proposed program,"
            " and do not describe the solution here. Do not introduce metrics"
            " here that aren't explained in the sections below.",
        ),
        "points": [
            ReportItem(
                "problem_sizing",
                "required",
                "State the baseline metric that describes the size of the"
                " problem today, framed as need against capacity wherever the"
                " evidence allows (e.g., lane-miles that need repaving each"
                " year against lane-miles the budget covers, share of"
                " residents without a park within a 10-minute walk against a"
                " benchmark). Every count needs a denominator, a trend or a"
                " benchmark so the reader can tell whether it is large. When"
                " the problem is concentrated in a particular location (i.e."
                " street, district, region), call out the specific location."
                " Prioritize official audits, plans, budgets, code and studies;"
                " draw on several of them rather than building the section on"
                " one dataset. Use operational service request logs only when"
                " the proposal is about service responsiveness, and never"
                " present a request status as the cause of a wait. Describe the"
                " problem, not the absence of the proposed program. Every"
                " metric must be followed immediately by a citation linking"
                " to the source of truth.",
            ),
            ReportItem(
                "resident_impact",
                "required",
                "Clearly articulate how the exact mechanism of this proposal"
                " (e.g., providing grading assistance and gardening safety"
                " templates) removes a direct administrative, physical, or"
                " financial burden for the average resident. Semantic Scoping"
                " Constraint: You must interpret words like \"safety,\""
                " \"health,\" or \"equity\" strictly within the immediate"
                " operational context of the proposal (e.g., \"safety\" in a"
                " gardening proposal means physical soil/tool safety, not"
                " neighborhood crime). Data Scope Constraint: You are strictly"
                " forbidden from citing macro-level neighborhood statistics,"
                " violent crime rates, or overarching poverty metrics to"
                " inflate the problem. Anchor the impact strictly to the"
                " localized, household-level friction the proposal resolves. Do"
                " not forcefully stretch to make systemic connections.",
            ),
        ],
    },
    "recommendation_path": {
        "label": "Recommendation (the solution)",
        "tldr": ReportItem(
            "recommendation",
            "",
            "anchoring on the bullets listed below, in exactly 2-3 sentences,"
            " describe the recommended solution and the path to implementing it"
            " to actualize the proposal. It must read as a complete,"
            " persuasive thought if the user never clicks to read the rest. It"
            " captures the What and the Why. Draw a direct connection between"
            " how the implementation path bridges the proposal to the problem."
            " Do not introduce metrics here that aren't explained in the"
            " sections below.",
        ),
        "points": [
            ReportItem(
                "implementation_path",
                "required",
                "State the exact administrative, operational, regulatory, or"
                " legislative instrument required (e.g., Departmental Rule"
                " Change, RFP/Procurement, Administrative Guideline, Ordinance,"
                " or Statute) and the executing department or agency. Only"
                " propose 1 option. Be specific and direct. Do not default to"
                " \"passing a law\" if an administrative/operational lever is"
                " faster. Cite any dependencies or risks (e.g., the specific"
                " code chapter, charter section, or state statute) required to"
                " execute it. Explicitly name or call out any risks.",
            ),
            ReportItem(
                "reference_point",
                "required",
                "anchor on the problem definition and implementation path above"
                " and identify precedents, case studies, or examples of when"
                " other jurisdictions (such as comparable cities or states)"
                " have tried to address problems using similar implementation"
                " paths. If benchmarks are not available, try using historical"
                " data. Provide the context on what made the situations"
                " similar. Focus on what the other jurisdiction did that this"
                " jurisdiction could draw from, include the measured outcome"
                " when a source documents one (e.g., \"reduced crashes by"
                " 40%\"), and call out comparable risks. Every metric must be"
                " followed immediately by a citation linking to the source of"
                " truth. Make sure that the data/evidence is directly relevant"
                " to the problem.",
            ),
            ReportItem(
                "cost_estimate",
                "",
                "Lead with the cost. If the proposal states its own cost,"
                " revenue or quantity, use that figure as given and do not"
                " reinterpret its units. Otherwise cite previous local"
                " feasibility studies, RFPs, contracts, budgets, or the"
                " reference point above as the financial benchmark (e.g.,"
                " \"Hoboken installed this for $12k per intersection\") while"
                " clearly citing sources. State the type of funding required"
                " (e.g., Federal grant, Capital Bond, or reallocation of"
                " existing operating budget) and whether the cost is a"
                " one-time capital expense or a recurring operational cost."
                " Simple arithmetic on cited inputs is allowed and expected"
                " when it helps the reader (a multi-year total, unit cost"
                " times quantity, a ratio to an existing budget line): cite"
                " both inputs and call the result an estimate. Do NOT build"
                " models, amortizations or projections from assumptions."
                " Mention savings only when a source quantifies them for this"
                " kind of work, and keep expense and savings in separate"
                " sentences. Do not repeat the reference point's figures."
                " Every metric must be followed immediately by a citation"
                " linking to the source of truth.",
            ),
        ],
    },
}


INSIGHT_CATEGORIES = [
    Category(
        name="problem_definition",
        definition=(
            "Clearly defines the who, what, where, when, and why of the"
            " problem being addressed (i.e. location, impacted districts and"
            " groups, ec.) by the proposal."
        ),
    ),
    Category(
        name="problem_sizing",
        definition=(
            "Describes the prevalence, severity, concentrations, etc. of the"
            " problem using nominal (e.g. number of\u2026 ) and relative (e.g."
            " percentage of\u2026) indicators alongside a benchmark to gauge"
            " if the sizing is within expectations."
        ),
    ),
    Category(
        name="resident_impact",
        definition=(
            "Defines the direct, everyday toll a civic problem takes on the"
            " average citizen. It establishes a tangible human connection by"
            " illustrating exactly how the proposed solution will resolve this"
            " burden and improve their daily life."
        ),
    ),
    Category(
        name="recommendation",
        definition=(
            "A high-level summary that translates the proposed solution into a"
            " single actionable directive, clearly defining exactly what the"
            " governing jurisdiction must do, who will do it, and how it will"
            " be funded."
        ),
    ),
    Category(
        name="implementation_path",
        definition=(
            "Defines and describes the precise administrative, legislative, or"
            " operational mechanism and vehicle required to turn the proposal"
            " into reality that is the most direct and efficient."
        ),
    ),
    Category(
        name="reference_point",
        definition=(
            "A well documented, real-world precedent from a comparable"
            " jurisdiction or past pilot program that illustrates how a"
            " similar challenge was successfully managed. It provides a"
            " concrete blueprint for action, helping to validate feasibility,"
            " identify funding mechanisms, and anticipate implementation"
            " risks."
        ),
    ),
    Category(
        name="cost_estimate",
        definition=(
            "A cost estimate is a projected financial requirement grounded in"
            " real-world benchmarks from previous feasibility studies, pilot"
            " programs, or comparable jurisdiction initiatives. It provides a"
            " concrete, defensible budget figure based on proven precedent"
            " rather than theoretical calculations."
        ),
    ),
]

# The participant quotes section of the report template, verbatim.
MAX_PARTICIPANT_QUOTES = 3
_PARTICIPANT_QUOTES_REQUIREMENT = (
    f"Pick up to {MAX_PARTICIPANT_QUOTES} quotes from residents that showcase"
    " the nature of the problem on a humanistic level."
)

# ==============================================================================
# PUBLICATION STANDARD
# ==============================================================================
# One set of writing rules shared by the insight stage and the report stage,
# so the two cannot drift apart. Every rule below answers a recurring reviewer
# complaint on published reports; keep them together and keep them short.
PUBLICATION_STANDARD = """PUBLICATION STANDARD (applies to every sentence you write):
1. No meta or defensive writing. Never mention sources as sources, data gaps, what could not be analyzed, what a reader should verify, or the drafting process. Write only what the evidence supports and omit unsupported claims without commentary.
2. Problem before solution & single-issue focus. Problem sections describe the condition the proposal tries to fix, not the absence of the proposed program and not how the proposal works. Solution content and solution cost benchmarks belong in the recommendation sections. When a proposal touches on multiple clauses, define and size only the single primary problem addressed by the core mechanism.
3. Size the problem as need against capacity. Give every count a denominator, a trend or a benchmark; prefer "X needed against Y delivered" over raw counts. Focus `problem_sizing` on jurisdiction-wide scale and system capacity rather than multi-step unit-conversion formulas, and state the continuous time range given in the dataset description whenever citing service request logs.
4. Evidence diversity & scope alignment. Do not build a section on one dataset when the research offers others (audits, plans, budgets, code, studies). Use service request logs only when the proposal is about service responsiveness, and never treat a request status as the cause of a wait. Never link broad jurisdiction-wide statistics to a targeted proposal unless the source shows they apply to the exact same locations or program scope. Never cite residents' own posts as evidence that a problem exists.
5. Tone. Refer to external examples as "other cities" or "other states" as appropriate to the level of government. Describe recommended actions, legal steps, and projected outcomes with conditional modal verbs (such as could, would, or can) rather than prescriptive directives or declarative present-tense verbs for unacted proposals. Frame outcomes from other jurisdictions as indicative evidence (such as show, indicate, or suggest) rather than dispositive proof, and use clear, direct sentence connectors (such as "and", "whereas", or starting a new sentence) rather than concessive clauses. Define every acronym, technical index, or specialized rating scale in plain everyday words in each section where it appears, prefer everyday words over archaic statutory terms, and name every actor explicitly. Avoid unquoted editorial adjectives. The recommendation opening must explain how the mechanism solves the problem rather than restating the proposal as a directive.
6. Source quality. Never cite social media, video platforms, user forums, document-sharing sites, wikis, or automated news aggregators; discard any figure supported only by such domains. Prefer official local, state and federal documents, audits, plans, budgets, code and peer-reviewed studies.
7. Editions and labels. When a figure exists in several editions of a document, use only the latest edition (omitting superseded editions) and name the document and section precisely.
8. Legal claims & administrative path. State a legal conclusion no more strongly than the cited source does, name a needed legal review at most once in the implementation path, and state the responsible department or agency and governing instrument concisely without listing procedural day-count calendars.
9. Consistency, baselines, and attribution. Every comparison you state (difference, ratio, "less than half", "largest") must follow from the numbers you give and explicitly state what it is compared against. Never attribute a figure from another jurisdiction's case study to the target jurisdiction, and keep `reference_point` focused on external examples that share the proposal's mechanism rather than criticizing the target jurisdiction's past performance.
10. No repetition. Each figure appears at most once across the supporting points (do not repeat `reference_point` figures in `cost_estimate`, do not repeat a specific household example word-for-word between the opening statement and `problem_sizing`, and state combined program budget totals rather than listing sub-line splits); an opening statement may restate a supporting point's figure in everyday terms without a citation.
11. Proposal figures. When the proposal states a cost, revenue, quantity or threshold, use it as given; do not reinterpret its units or second-guess it.
"""


def _get_report_usage_note(category_name: str) -> str:
  """Lists, from the report template, the report items a category feeds.

  Args:
    category_name: Canonical name of an insight category.

  Returns:
    A usage note naming each template item tagged with the category, with the
    item's requirement verbatim.

  Raises:
    ValueError: If no template item is tagged with `category_name`, because
      such a category would be generated and then never used.
  """
  lines = []
  for field in REPORT_TEMPLATE.values():
    tldr = field["tldr"]
    if tldr.category == category_name:
      lines.append(
          f"- The opening statement of the \"{field['label']}\" block"
          f" {tldr.tag}: {tldr.requirement}"
      )
    for point in field["points"]:
      if point.category == category_name:
        lines.append(
            f"- A supporting point of the \"{field['label']}\" block"
            f" {point.tag}: {point.requirement}"
        )
  if not lines:
    raise ValueError(
        f"No report template item is tagged with category {category_name!r}."
    )
  return (
      "Report usage: the published report uses insights of this category for"
      " the items below.\n" + "\n".join(lines)
  )


def get_category_names() -> list[str]:
  """Returns the category names, in the order they are defined."""
  names = []
  for category in INSIGHT_CATEGORIES:
    names.append(category.name)
  return names


def format_category_standards(category_name: str = "") -> str:
  """Formats category standards for a prompt, one `- name: standard` line each.

  Args:
    category_name: Only format this category. All categories when empty.

  Returns:
    The formatted standards.
  """
  lines = []
  for category in INSIGHT_CATEGORIES:
    if category_name and category.name != category_name:
      continue
    usage_note = _get_report_usage_note(category.name)
    lines.append(f"- {category.name}: {category.definition}\n\n{usage_note}")
  return "\n".join(lines)


def _format_additional_context(additional_context: str) -> str:
  """Formats the configured jurisdiction or scope context for a prompt."""
  cleaned = (additional_context or "").strip()
  if not cleaned:
    return ""
  return f"\nADDITIONAL CONTEXT:\n{cleaned}\n"


# ==============================================================================
# RESEARCH_IDEA (#RESEARCH_IDEA)
# ==============================================================================
def get_research_ideas_prompt(
    config: Config,
    topic: str,
    proposal: str = "",
    quotes: list[str] | None = None,
) -> str:
  """Generates Stage 1 prompt for research ideas across topics and proposals.

  Local files and tools are only mentioned when they are configured, so a
  Deep Research-only run does not steer the model towards files it cannot
  access.

  Args:
    config: The pipeline configuration.
    topic: The topic the proposal sits under.
    proposal: The proposal to research.
    quotes: Optional participant quotes about the proposal.

  Returns:
    The fully rendered prompt string.
  """
  formatted_quotes = ""
  if quotes:
    quote_lines = []
    for q in quotes:
      quote_lines.append(f"- {q}")
    formatted_quotes = "\n".join(quote_lines)
    formatted_quotes = f"Participant Context Quotes:\n{formatted_quotes}\n"

  datasets_desc = format_file_descriptions(config.file_sources)
  datasets_section = ""
  if datasets_desc:
    datasets_section = f"""To help ground your research, you have the following local datasets and documents available in `{DATA_DIR}/`:
{datasets_desc}
"""
  tools_desc = format_tools_descriptions(config.tools)
  tools_section = ""
  if tools_desc:
    tools_section = f"""
You also have the following external APIs / tools available:
{tools_desc}
"""
  local_instruction = ""
  if datasets_desc or tools_desc:
    local_instruction = f"""2. Local Data & Tool Investigation: Propose targeted analyses across the local files in `{DATA_DIR}/` and configured API tools (such as querying GIS REST endpoints for geographic boundaries), selecting the datasets that most directly measure the proposal's core subject (such as research briefs, budget and capital plans, audit reports, governing code sections, incident logs, or service request logs). Draw on several sources rather than one. Only propose service request log analyses when the proposal directly addresses operational maintenance responsiveness or service complaints; do not force complaint log metrics onto proposals where service complaints are tangential.
"""

  context_section = _format_additional_context(config.additional_context)

  return f"""You are a senior civic researcher and data analyst.
We are investigating community input on the topic "{topic}".
Specifically, we are analyzing the proposal (phrased as a solution/initiative):
"{proposal}"
{context_section}
{formatted_quotes}
{datasets_section}{tools_section}
The research ideas and potential insights should address one or more of the following canonical insight categories:
{format_category_standards()}

INSTRUCTIONS:
Generate a comprehensive list of specific, actionable research questions and investigative directions to explore whether empirical data, legal authority, and precedents from other jurisdictions support or challenge this proposal.
0. Primary Focus on Central Mechanism (Sprawling / Multi-Part Proposals): If the proposal touches on multiple topics, sub-clauses, or secondary conditions, identify and anchor your research questions primarily on the SINGLE most central problem and primary operational mechanism of the proposal. Do not let secondary or procedural sub-clauses splinter the research focus.
1. Problem Before Solution: First ask what condition the proposal is trying to fix and how large it is, framed as need against current capacity (for example, how much work is needed each year against how much the current budget delivers). The problem is never "the proposed program does not exist yet".
{local_instruction}3. Precedents in Comparable Jurisdictions: Propose investigations into operational playbooks, service level agreements (SLAs), and post-implementation outcomes from comparable jurisdictions (such as peer cities or peer states, or those specified in the additional context above).
4. Statutory & Fiscal Feasibility: Propose queries to identify the governing statutory, regulatory, or code authority, and to find the specific budget lines, contracts or studies that fund or price this mechanism today (not the jurisdiction's total budget).
5. Equity & Demographic Distribution: Only when the proposal targets particular groups or areas, or when its benefits or burdens would clearly fall unevenly, propose questions on whether lower-income or historically underserved communities face disproportionate impacts.

Do not return final research conclusions now. Instead, generate at least 6 distinct, structured research ideas to guide our research investigations.
"""


def _research_method_instructions(evidence_sources: str) -> str:
  """Returns the hypothesis-driven research method shared by Phase 2 agents.

  Deep Research and the File Agent follow the same method and differ only in
  where they look for evidence.

  Args:
    evidence_sources: Where this agent finds evidence, phrased to complete
      "the sequence of evidence needed to test it ...".

  Returns:
    The instruction block.
  """
  return f"""RESEARCH METHOD (plan the reasoning before collecting evidence):
The research ideas above are starting points, not a checklist. Anchor on the SINGLE most central problem the proposal seeks to solve and its primary operational mechanism, then build a short hypothesis-driven plan before you collect anything. For each research direction you pursue:
- Hypothesis & Rationale: State the claim or assumption being tested and how it connects the problem to the proposed mechanism.
- Verification Path: Lay out the sequence of evidence needed to test it {evidence_sources}, moving from baseline scope to causal or spatial alignment.
- Scope Guardrail: Define what evidence actually measures the proposal's target, and do not substitute loosely related jurisdiction-wide metrics (such as general service complaint logs or department-wide budgets) that do not.
Then execute the plan. Keep only evidence that directly supports or refutes a hypothesis, and omit untested hypotheses and missing data without commentary.
"""


# ==============================================================================
# FILE_AGENT (#FILE_AGENT)
# ==============================================================================
def get_file_agent_prompt(
    config: Config,
    topic: str,
    proposal: str = "",
    sandbox_work_dir: str = "/workspace/runs",
    research_ideas_prompt: str = "",
) -> str:
  """Generates Stage 2 prompt for File Agent on mounted files and tools."""
  proposal_context = ""
  if proposal:
    proposal_context = (
        f'Specifically, we are analyzing the proposal:\n"{proposal}"\n'
    )

  research_context = ""
  if research_ideas_prompt:
    research_context = (
        "\nHere are research ideas generated in Phase 1:\n"
        f"{research_ideas_prompt}\n"
    )

  files_str = format_file_descriptions(config.file_sources)
  tools_str = format_tools_descriptions(config.tools)
  context_section = _format_additional_context(config.additional_context)

  tools_section = ""
  allowed_sources = f"the local files in `{DATA_DIR}/`"
  allowed_targets = f"a listed `{DATA_DIR}/...` dataset path"
  if tools_str:
    tools_section = (
        "\nIn addition to the local data files, you have access to the"
        f" following external APIs / tools:\n{tools_str}\n\n"
        "When relevant, you may query these APIs in Python (`urllib.request`"
        " or `requests`), parse GeoJSON responses with `shapely` to map"
        " addresses or coordinates to official boundaries, and cache query"
        " results inside your sandbox working directory.\n"
    )
    allowed_sources += " and the configured API tools"
    allowed_targets += " or exact API endpoint URL"

  method = _research_method_instructions(f"in {allowed_sources}")

  return f"""You are a senior civic data analyst.
We are investigating public input on the topic "{topic}".
{proposal_context}{context_section}{research_context}
You have the following data files available in the shared directory `{DATA_DIR}/`:
{files_str}
{tools_section}
{method}
Write and execute custom Python scripts using pandas, PyMuPDF (fitz) / pypdf, or standard file I/O to test your hypotheses and extract documented facts.

INVESTIGATIVE LOGIC & SELECTIVE EVIDENCE CURATION:
- Hypothesis-Driven Inquiry (Not Keyword Harvesting): Do not indiscriminately scrape every number that matches a keyword. Follow your verification paths to test each hypothesis, and retain only metrics that directly prove or refute the core proposal argument.
- Scope & Attribution Verification: Before reporting a statistic or budget line item, verify what it actually measures. Do NOT connect two separate metrics (such as a specific asset inventory and general complaint logs, or a narrow pilot and an entire departmental budget) unless your analysis confirms they apply to the exact same locations or program scope. If a dataset only offers loosely related jurisdiction-wide numbers that would mislead downstream synthesis, leave them out of the report.
- Evidence Diversity: Cover the proposal from several files (audits, plans, budgets, code, studies) rather than mining one dataset. Follow each file's description in the dataset list on how the file may be used and referred to.
- Editions: When two files carry different editions of the same figure (for example two budget years), use the newer one and name the document precisely.

DIRECT EXTRACTION & CALCULATION GUIDELINES:
- Financial & Budget Data: Every cost, budget allocation, tax rate, revenue figure or dollar amount MUST come verbatim from the source files. Simple arithmetic on two cited figures is allowed (a multi-year total, unit cost times quantity, a ratio to a budget line) when you show both inputs; label the result an estimate. You are STRICTLY FORBIDDEN from financial modelling, amortization schedules, synthetic revenue projections or multi-step extrapolations.
- Non-Financial Data & Metrics (CALCULATIONS PERMITTED & ENCOURAGED): For non-financial datasets that directly measure the proposal's subject (such as infrastructure coverage rates, asset inventories, incident logs, demographic breakdowns, corridor concentrations, or service request logs when the proposal directly concerns maintenance responsiveness), you are permitted and encouraged to write Python scripts to calculate exact sums, percentages, averages, and geographic aggregations directly from the underlying files.
- Efficient File Inspection:
  * Tabular CSVs: Inspect column headers first (`df.columns`) before filtering with case-insensitive matching (`str.contains(..., case=False, na=False)`).
  * Large PDFs (Budgets / Studies / Audits): Write a Python script using pypdf or PyMuPDF to search all pages for target keywords first, then extract verbatim text and tables from matching pages.
  * Governing Code, Statutes, Charter & Research Briefs: Search and quote exact sections, legal authorities, and documented baselines using UTF-8 Python scripts.

MANDATORY CITATION FORMAT:
Every figure you report MUST be written as a Markdown link, with the figure as the link text and its source as the link target, e.g. `[21% coverage]({DATA_DIR}/infrastructure_assessment_report.md)`.
- The link target MUST be {allowed_targets} from above, copied character for character. Do NOT shorten a file path, rename it, or alter its extension.
- Before you use a `{DATA_DIR}/...` path in a link, confirm the file exists with `os.path.exists`. If it does not, the path is wrong: find the real one in the dataset list above and use that instead. Never write a path from memory.
- Do NOT report any figure you cannot link to {allowed_targets}.
- Mentioning a dataset name in the surrounding text does not satisfy this requirement. The link must be attached to the figure itself.

IMPORTANT GROUNDING CONSTRAINT:
You must ONLY report findings, statistics, or case details that you extract directly from {allowed_sources}. Do NOT include or synthesize statistics about other jurisdictions or general web facts unless they are explicitly documented in {allowed_sources}.

SANDBOX WORKSPACE INSTRUCTIONS:
You are running in an isolated container with shared input files in `{DATA_DIR}/` and persistent workspace storage in `{sandbox_work_dir}`.
Step 1: Verify `os.listdir('{DATA_DIR}')` is non-empty and create `{sandbox_work_dir}` (`os.makedirs('{sandbox_work_dir}', exist_ok=True)`). If `{DATA_DIR}` is missing or empty, fail immediately and report the mount error instead of writing a report without local data.
Step 2: Write and execute your custom Python scripts EXCLUSIVELY inside `{sandbox_work_dir}/`.
Step 3: Store any intermediate files exclusively inside `{sandbox_work_dir}/`.

Do not write or modify any files outside of `{sandbox_work_dir}`.

When finished, return the COMPLETE structured Markdown research report as your final message, organized around the core hypotheses tested: state each finding clearly, present only the verified, directly relevant figures that support it, and explain the logical connection between the evidence and the proposal. You may also save the report to `{sandbox_work_dir}/final_report.md`, but saving it never replaces returning the full text; a summary or a pointer to the file is not an acceptable final message.
Your Markdown report MUST end with a section titled '## Approach' containing a brief, 1-2 sentence explanation of your exact data retrieval methodology.
"""

# ==============================================================================
# DEEP_RESEARCH (#DEEP_RESEARCH)
# ==============================================================================
def get_deep_research_prompt(config: Config, research_ideas_prompt: str) -> str:
  """Generates Stage 2 prompt for Deep Research subagent, steering open-web research towards public open data sources."""
  method = _research_method_instructions(
      "in public documents, official reports, open data, and evaluations"
      " from comparable jurisdictions"
  )
  context_section = _format_additional_context(config.additional_context)
  return f"""{research_ideas_prompt}
{context_section}
{method}
CRITICAL INSTRUCTIONS FOR DEEP RESEARCH:
1. Evidence Focus: Do not gather loosely related trivia; focus on evidence that directly answers how the proposed mechanism works in practice, what it costs, and what outcomes or risks resulted.
2. Open Data Steering: If the research ideas mention local files or private filesystem paths, do NOT search for private local paths. Instead, investigate public open data sources, case studies from comparable jurisdictions, and official reports on the same proposal mechanism.
3. Source Reliability & Specific Citations: Never cite social media, video platforms, user forums, document-sharing sites, wikis, or automated news aggregators. Prefer official local, state and federal documents, audits, court decisions, and peer-reviewed studies; when a news article is the only source, prefer established local or national outlets. Capture and cite exact document titles, authors, and direct source URLs for every empirical figure and case study outcome, and cite the most recent edition when a document is updated yearly.
4. Legal Claims: State a legal conclusion no more strongly than the source does, and distinguish statutes and court decisions from commentary.
5. Cohesive Synthesis: Organize your findings into a logical Markdown research dossier structured around the core proposal thesis—covering problem context, comparable implementations in other jurisdictions and their measured outcomes, legal/operational mechanisms, and concrete financial benchmarks.
"""


def get_structured_insights_prompt(
    config: Config,
    target_category: str,
    research_output: str,
    research_ideas_prompt: str = "",
) -> str:
  """Builds the stage 3 prompt that turns research findings into insights.

  The category's own standard drives the content and the shape of the output.
  No fixed template is imposed here: composition into the problem statement and
  the recommendation path happens later, in the report layer.

  Args:
    config: The pipeline configuration.
    target_category: Canonical name of the category to generate insights for.
    research_output: Combined research findings to synthesize from.
    research_ideas_prompt: Optional stage 1 directive to align the insights to.

  Returns:
    The fully rendered prompt string.

  Raises:
    ValueError: If `target_category` is empty.
  """
  if not target_category:
    raise ValueError("target_category should not be empty.")

  category_obj = None
  for candidate in INSIGHT_CATEGORIES:
    if candidate.name == target_category:
      category_obj = candidate
      break
  if category_obj is None:
    raise ValueError(
        f"Unknown target_category {target_category!r}. Expected one of:"
        f" {get_category_names()}"
    )
  usage_note = _get_report_usage_note(category_obj.name)
  standard = f"{category_obj.definition}\n\n{usage_note}"

  ideas_instruction = ""
  if research_ideas_prompt:
    ideas_instruction = (
        "CRITICAL STAGE 1 RESEARCH ALIGNMENT DIRECTIVE:\n"
        "You MUST align your extracted insights directly with the targeted research ideas and categories generated in Stage 1 below.\n"
        f"Stage 1 Research Directive:\n{research_ideas_prompt}\n"
    )

  datasets_guidance = format_file_descriptions(config.file_sources)
  datasets_section = ""
  if datasets_guidance:
    datasets_section = f"""LOCAL FILES (cite a local file by its exact path below, and follow its description whenever you use or name it):
{datasets_guidance}
"""
  context_section = _format_additional_context(config.additional_context)

  return f"""Please synthesize the following research findings into high-quality insights for the category `{target_category}`.

TARGET CATEGORY UNDER EVALUATION:
Category Name: `{target_category}`
Standard: {standard}

The Standard above is the only description of what this category must contain. Satisfy it exactly: do not add requirements it does not state, and do not skip requirements it does state.
{context_section}
{ideas_instruction}
{datasets_section}
{PUBLICATION_STANDARD}
ARGUMENTATION & WRITING SHAPE:
- Lead with the Insight, Then Select Evidence: First identify the single most important conclusion for `{target_category}` regarding the proposal's core mechanism. Then select ONLY the most direct, relevant figures or precedents from the research output to prove that conclusion—actively discard tangential or loosely connected statistics, secondary sub-clauses, weak/banned domains, and superseded editions rather than packing every available number into the paragraph.
- Topic Sentence & Logical Flow: Write each `full_insight` as natural language prose. Open with a clear topic sentence stating the main takeaway and how it connects to the proposal, then present the selected evidence in short, digestible sentences that explicitly explain how numbers relate to one another (such as baseline vs. current volume, or upfront cost vs. funding source vs. long-term return). Use clear, direct sentence connectors (such as "and", "whereas", or starting a new sentence) rather than concessive clauses.
- No Fixed Scaffold: Do NOT use a fixed template, a lead-sentence-plus-bullets scaffold, a fixed number of bullet points, prefix labels ('Pillar 1:', 'Point 1:'), or abstract placeholders ('Scenario A'). Each insight must stand on its own.

CORE QUALITY & GROUNDING DIRECTIVES:
1. STRICT GROUNDING & SCOPE ALIGNMENT (NEVER FABRICATE OR FALSIFY ATTRIBUTION):
   - Every number, statistic, dollar amount, percentage, count, or date in `full_insight` MUST be directly supported by the provided research findings. Never guess or fabricate figures.
   - Do NOT misrepresent administrative identifiers or legal section numbers (e.g. Code §15.6, Charter 3.1) as empirical statistics.
   - Do NOT stitch together unrelated or broad jurisdiction-wide metrics (such as general service complaint backlogs or entire departmental maintenance budgets) onto a narrower proposal target unless the source evidence explicitly proves they share the same locations or program scope.
2. CIVIC PLAIN ENGLISH DIRECTIVE (8th-Grade Reading Level / Town Hall Read-Aloud Standard):
   - Write at an 8th-grade reading level for regular citizens in the target jurisdiction. Every sentence must be clear enough to be understood on first hearing when read aloud at a public town hall meeting; keep sentences concise and focused on one idea at a time.
   - Avoid consultant jargon and inflated academic phrasing, and do not echo prompt instructions in the prose (for example, write 'Past examples of similar programs show...' rather than restating the category standard).
   - Use active, concrete verbs ('fund', 'build', 'pave', 'inspect', 'contract', 'hire', 'enforce') and modal verbs ('would', 'could', 'can') for proposed actions, legal steps, and projected outcomes; explain exact legal code sections, department or agency names, technical units/indices, and budget figures in plain everyday words.
   - Stay administratively neutral and follow the tone rules of the Publication Standard above.
3. MANDATORY IN-TEXT CITATIONS FOR QUANTITATIVE DATA (EMPIRICAL METRICS VS. PROPER NOUN IDENTIFIERS):
   - MUST CITE EVERY INDIVIDUAL METRIC (Empirical Quantities & Statistics): Enclose every individual empirical data point, count, percentage, dollar amount, physical measurement, or study year in `full_insight` in its own inline Markdown link (`[metric](source_url_or_filepath)`). If one sentence mentions two empirical numbers from the same source, link BOTH numbers individually. When citing local files in `{DATA_DIR}/`, use the exact canonical `{DATA_DIR}/<exact_filename>.<extension>` path.
   - STRICTLY EXEMPT FROM CITATION (Proper Nouns & Identifiers): Do NOT hyperlink numbers that function purely as names or identifiers, such as service hotlines ("311 service requests"), route numbers ("Route 9"), code sections ("Code Chapter 12"), or district names ("District 3").
   - In `citation_text`, provide a checkable, reproducible trace:
     * For `file_agent`: Explain how the figure was extracted or calculated from `{DATA_DIR}/` (e.g. "Extract the documented baseline figure from Section 2 of the research brief, or filter the relevant tabular dataset by category and district to compute the exact count and percentage").
     * For `data_commons`: Specify the exact place DCIDs (e.g. `geoId/01`) and statistical variable names.
     * For `deep_research`: Explain how the URL(s) in `citation_link` support the cited figures.
   - In `citation_link`, record the exact primary source path (`{DATA_DIR}/<exact_filename>.<extension>`) or direct URL (`https://...`), using Data Commons Explorer deep links (`https://datacommons.org/tools/timeline#...` or `https://datacommons.org/tools/map#...`) for `data_commons`.

COVERAGE & STRICT OMISSION RULE:
- If research results contain grounded factual evidence for `{target_category}`, generate 1 or more high-quality `Insight` objects.
- If research results contain ZERO empirical data or baseline records for `{target_category}`, you MUST return an empty list: `{{"insights": []}}`. Do NOT generate placeholder disclaimers (such as "No data found for..." or "While records are unavailable...").

OUTPUT FORMAT: Return a JSON object matching this schema:
{{
  "insights": [
    {{
      "full_insight": "The finding as natural language prose shaped by the category Standard above, where every empirical statistic, report finding, count, percentage, dollar amount, or quantitative data point used as argument basis is hyperlinked in Markdown format: `[metric](source_url_or_filepath)` (proper nouns like 311 or Route 9 and legal code sections are exempt from linking).",
      "source": "file_agent | deep_research | data_commons",
      "category": "{target_category}",
      "citation_text": "Exact reproducible step-by-step calculation or quote trace for all cited numbers.",
      "citation_link": "{DATA_DIR}/<exact_filename>.<extension> or https://<source_url>"
    }}
  ]
}}

RESEARCH FINDINGS TO SYNTHESIZE:
{research_output}
"""


def get_verification_sandbox_prompt(
    source: str,
    link: str,
    trace: str,
    insight: str,
    sandbox_work_dir: str = "",
) -> str:
  """Returns the verification sandbox prompt for a given insight source."""
  if source == "deep_research":
    return f"""You are a factual verification auditor running in a clean verification sandbox (`fact_checking_sandbox`).
Target Source URL: "{link}"
Claim/Data Trace to Verify: "{trace}"
Raw Insight: "{insight}"

Step 1: Write and execute a Python script (using urllib.request or requests) to fetch the webpage/PDF content at target URL `{link}`.
Step 2: Inspect and search the fetched text/content to locate evidence confirming or refuting the claim or statistics in "{trace}" and "{insight}".
Step 3: Print the exact relevant text excerpts, figures, or facts found in the document that confirm or refute the claim.

Only return your final findings and print statements from your code execution. Do not explain your thought process.
"""
  elif source == "data_commons":
    return f"""You are a statistical verification auditor running in a clean verification sandbox (`fact_checking_sandbox`).
Target Data Source / API URL: "{link}"
Metric/Data Trace to Verify: "{trace}"
Raw Insight: "{insight}"

Step 1: Write and execute a Python script (using urllib.request or requests to query Data Commons REST API or fetch Data Commons webpage content at `{link}`).
Step 2: Inspect the returned data points to verify if the metric or statistics claimed in "{trace}" and "{insight}" are supported by Data Commons.
Step 3: Print the retrieved values, metrics, and data points that confirm or refute the claim.

Only return your final findings and print statements from your code execution. Do not explain your thought process.
"""
  else:
    # file_agent or composite sources
    return f"""You are a replication auditor.
You are running in the exact sandbox environment where the File Agent analyzed this proposal.
The File Agent executed code in: `{sandbox_work_dir}` (or `/workspace`).

We have the following claim/data trace to verify:
- Data Trace: "{trace}"
- Insight: "{insight}"

Step 1: Check `{sandbox_work_dir}` and `/workspace` for python scripts, notebooks, or output files written during Phase 2.
Step 2: If matching scripts exist in `{sandbox_work_dir}` or `/workspace`, execute them to verify the exact numbers/claims.
Step 3: If no matching pre-written script exists in `{sandbox_work_dir}`, write and execute a short Python script to query the raw datasets in `{DATA_DIR}/` (e.g. research briefs, budget PDFs, legal code, or tabular CSVs) to calculate and verify whether the statistics in "{trace}" and "{insight}" are supported or refuted.
Step 4: Print the exact resulting values, counts, page excerpts, or lines retrieved.

Only return your final findings and print statements from your code execution. Do not explain your thought process.
"""


def format_insights_for_report(insights: list[dict]) -> str:
  """Renders a proposal's insights as a category-labelled list for the prompt.

  Args:
    insights: Dicts each carrying at least a `category` and a `full_insight`.

  Returns:
    One labelled entry per insight, separated by blank lines. Empty string when
    there is nothing to render.
  """
  entries = []
  position = 0
  for insight in insights:
    text = str(insight.get("full_insight", "")).strip()
    if not text:
      continue
    position += 1
    category = str(insight.get("category", "")).strip() or "uncategorized"
    entries.append(f"[{position}] category=`{category}`\n{text}")
  return "\n\n".join(entries)


def _format_report_points(field_name: str) -> str:
  """Renders a report block's supporting points as tagged bullets.

  Args:
    field_name: A key of `REPORT_TEMPLATE`.

  Returns:
    One `- <tag> requirement` line per supporting point, in template order.
  """
  lines = []
  for point in REPORT_TEMPLATE[field_name]["points"]:
    lines.append(f"- {point.tag} {point.requirement}")
  return "\n".join(lines)


def format_quotes_for_report(quotes: list[str] | None) -> str:
  """Numbers participant quotes for the report prompt.

  Args:
    quotes: Participant quotes, numbered in the order given. Callers drop blank
      quotes beforehand, because the numbers are how the model refers back to a
      quote.

  Returns:
    One `[n] "quote"` line per quote, or an empty string when there are none.
  """
  lines = []
  position = 0
  for quote in quotes or []:
    position += 1
    lines.append(f"[{position}] \"{quote}\"")
  return "\n".join(lines)


# ==============================================================================
# REPORT GENERATION
# ==============================================================================
def get_proposal_report_prompt(
    config: Config,
    proposal: str,
    insights: list[dict],
    topic: str = "",
    quotes: list[str] | None = None,
) -> str:
  """Builds the prompt that composes one proposal's insights into a report.

  Args:
    config: The pipeline configuration.
    proposal: The proposal the report is written about.
    insights: All insights generated for that proposal, each a dict with a
      `category` and a `full_insight`.
    topic: Optional topic heading the proposal sits under.
    quotes: Optional participant quotes about the proposal. The model picks the
      ones the report shows by their 1-based position in this list.

  Returns:
    The fully rendered prompt string.

  Raises:
    ValueError: If `proposal` is empty or no insight carries any text.
  """
  if not proposal or not proposal.strip():
    raise ValueError("proposal should not be empty.")
  insights_block = format_insights_for_report(insights)
  if not insights_block:
    raise ValueError("insights must contain at least one non-empty full_insight.")

  topic_line = f"Topic: {topic}\n" if topic else ""
  context_section = _format_additional_context(config.additional_context)
  problem_tldr = REPORT_TEMPLATE["problem_statement"]["tldr"]
  problem_points = _format_report_points("problem_statement")
  recommendation_tldr = REPORT_TEMPLATE["recommendation_path"]["tldr"]
  recommendation_points = _format_report_points("recommendation_path")

  quotes_block = format_quotes_for_report(quotes)
  if quotes_block:
    quotes_section = (
        f"PARTICIPANT QUOTES:\n{quotes_block}\n\n"
        "BLOCK 3 - `participant_quote_ids`."
        f" {_PARTICIPANT_QUOTES_REQUIREMENT} Return the bracketed numbers of"
        " the quotes you pick."
    )
  else:
    quotes_section = (
        "BLOCK 3 - `participant_quote_ids`. No participant quotes were"
        " provided, so return an empty list."
    )

  return f"""You are composing the published report for one proposal.

{topic_line}Proposal:
"{proposal}"
{context_section}
You are given every insight that was researched for this proposal. Each is tagged with the category whose standard it was written against. Compose them into the structured blocks below in a single pass.

SOURCE INSIGHTS:
{insights_block}

BLOCK 1 - `problem_definition` ({REPORT_TEMPLATE["problem_statement"]["label"]}).
First write `insights` (the supporting points, in this exact order):
{problem_points}
Then write `tldr` (the opening statement, drawing on `{problem_tldr.category}` insights and the problem facts in the supporting points above—do NOT include any solution claims, proposed actions, or solution benefits from `resident_impact` in `problem_definition.tldr`):
- {problem_tldr.tag} {problem_tldr.requirement}

BLOCK 2 - `recommendation` ({REPORT_TEMPLATE["recommendation_path"]["label"]}).
First write `insights` (the supporting points, in this exact order):
{recommendation_points}
Then write `tldr` (the opening statement, drawing on `{recommendation_tldr.category}` insights and the supporting points above):
- {recommendation_tldr.tag} {recommendation_tldr.requirement}

{quotes_section}

FINAL RENDERED LAYOUT & COHERENCE REQUIREMENT:
In the published report and evaluation UI, each block is assembled and displayed in this exact reading order, with each segment's label shown in front:
  1. Problem Definition (The Hook):
     [Problem Definition] <problem_definition.tldr>
     [Problem sizing] <problem_definition.insights[0].text_with_citations>
     [Resident impact] <problem_definition.insights[1].text_with_citations>
  2. Recommendation (The Solution):
     [TL;DR] <recommendation.tldr>
     [Implementation path] <recommendation.insights[0].text_with_citations>
     [Reference point] <recommendation.insights[1].text_with_citations>
     [Cost estimate] <recommendation.insights[2].text_with_citations>

When concatenated in this reading order (`tldr` followed by each supporting `insights` item), each block MUST read as a smooth, coherent, connected narrative:
- Anchor the entire report on the SINGLE most central problem and primary operational mechanism of the proposal. If the source insights also contain metrics for a secondary sub-clause or downstream use of funds, drop those secondary metrics so `problem_definition` defines and sizes only one problem.
- In `tldr`, state the block's overarching takeaway in plain everyday terms. In `problem_definition.tldr`, state ONLY what the existing problem is, how large it is across the jurisdiction, and who it burdens today—never mention the proposal or how the solution works, and do not repeat a specific household example word-for-word from the supporting points. In `recommendation.tldr`, do not merely repeat the proposal word-for-word; explain how the specific implementation mechanism turns the proposal into action to solve the problem, and never attribute a benchmark figure from another jurisdiction to the target jurisdiction.
- Lead every supporting `insights` paragraph with a clear topic sentence stating the point's takeaway and how it connects to the proposal, then select ONLY the most direct, relevant figures or case studies from the source insights to prove that takeaway. Do NOT dump every available statistic from the source insights into the paragraph, do NOT cite a superseded edition of a document when a newer edition is present, and do NOT stitch together loosely related jurisdiction-wide metrics that do not directly measure the proposal's scope.
- Keep each section strictly within its role and complementary to adjacent sections:
  * `problem_sizing` quantifies the jurisdiction-wide scale of the problem and current system capacity relative to need, without walking through multi-step unit-conversion formulas and without using external unit construction costs to price the solution.
  * `resident_impact` focuses on the concrete everyday household burden of the problem and ends with a brief modal clause ("can", "could", or "would") explaining how resolving the problem improves daily life, without introducing solution revenue projections or program budgets.
  * `implementation_path` states the responsible department or agency and governing legal or administrative instrument concisely without listing procedural day-count calendars.
  * `reference_point` focuses on constructive examples from specific other jurisdictions or past pilots that used a comparable mechanism and their documented outcomes or risks, without inserting sentences that contrast or criticize the target jurisdiction's past performance.
  * `cost_estimate` focuses on financial requirements and funding sources using modal verbs ("would", "could", "can"), states combined program budget totals rather than sub-line item splits, and does not repeat figures already cited in `reference_point`.

{PUBLICATION_STANDARD}
HOW TO COMPOSE:
1. Each supporting point in `insights` is an object `{{"category": "<category_name>", "text_with_citations": "<prose>"}}`. Use the exact canonical category name from the `<category>` tag (`problem_sizing`, `resident_impact`, `implementation_path`, `reference_point`, `cost_estimate`), and do NOT include a leading `- ` bullet prefix or `<category>` tag inside `text_with_citations`.
2. Write every supporting point in the exact order listed unless it is marked `optional`.
3. Write `insights` before `tldr` in each block. Every number or metric mentioned in `tldr` MUST already appear in that block's `insights`. Do NOT include Markdown links or citations in `tldr`, and convert complex statistics in `tldr` into relatable everyday terms (e.g. 'more than 4 out of 5 complaints').
4. Every claim must come from the source insights. You are STRICTLY FORBIDDEN from adding facts, numbers, other jurisdictions, or proposal mechanisms that do not appear above. If you name another jurisdiction, name it explicitly and refer to external examples as "other cities" or "other states" as appropriate, and never attribute another jurisdiction's figure to the target jurisdiction.
5. In `text_with_citations`, carry over the exact Markdown citation link `[metric](url)` for EVERY individual empirical number you choose to include. If one sentence includes two numbers from the same source, link BOTH numbers individually. Never drop a link from a metric you include, never invent one, and never move a link onto a different number.
6. If the source insights cannot fully satisfy a point, write only what the evidence does support, and keep the point shorter rather than padding it. Do NOT invent filler, and do NOT comment on what is missing.
7. Before returning, re-read each block as a whole and check: every comparison follows from the numbers it cites and states its baseline, no figure is repeated across sections, every technical index or scale is defined in plain words in each section where it appears, every proposed action or requirement uses conditional modal verbs (`would`, `could`, `can`) rather than prescriptive directives or declarative present tense, outcomes from other jurisdictions are framed as indicative evidence rather than dispositive proof, and sentences use direct connectors (`and`, `whereas`, or a new sentence).

WRITING STANDARD (8th-grade reading level across BOTH `tldr` and `insights` / town hall read-aloud test):
- Both the `tldr` and every supporting `insights` paragraph must be written at an 8th-grade reading level for regular citizens in the target jurisdiction. Every sentence must be easy to understand on first hearing when read aloud at a public town hall meeting—use short, clear sentences that explain one relationship at a time rather than packing multiple statistics into long run-on clauses.
- Ban consultant jargon and inflated phrasing, and do not echo prompt instructions in the prose (for example, write 'Past examples of similar programs show...' rather than restating the category standard).
- Use active, concrete verbs ('fund', 'build', 'pave', 'inspect', 'contract', 'hire', 'enforce') and explain exact legal code sections, department or agency names, and budget numbers in plain everyday words.
- Stay administratively neutral and follow the tone rules of the Publication Standard above.

OUTPUT FORMAT: Return a JSON object matching this schema:
{{
  "problem_definition": {{
    "insights": [
      {{"category": "problem_sizing", "text_with_citations": "..."}},
      {{"category": "resident_impact", "text_with_citations": "..."}}
    ],
    "tldr": "..."
  }},
  "recommendation": {{
    "insights": [
      {{"category": "implementation_path", "text_with_citations": "..."}},
      {{"category": "reference_point", "text_with_citations": "..."}},
      {{"category": "cost_estimate", "text_with_citations": "..."}}
    ],
    "tldr": "..."
  }},
  "participant_quote_ids": [1, 3]
}}
"""


async def generate_text_in_parallel(
    model: genai_model.GenaiModel,
    prompt_obj_list: list[dict],
    max_concurrent_calls: int | None = None,
) -> pd.DataFrame:
  """Utility function to simplify calls to process_prompts_concurrently."""
  response_df, _, _, _ = await model.process_prompts_concurrently(
      prompt_obj_list,
      lambda x, _: x["text"],
      max_concurrent_calls=max_concurrent_calls,
  )
  return response_df
