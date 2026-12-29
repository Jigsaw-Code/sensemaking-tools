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
"""Shared utilities for evaluation benchmarks and Markdown reporting."""

from collections.abc import Sequence
import logging
import math
import pathlib
from typing import Any

import numpy as np
import pandas as pd

from src.simulated_jury import simulated_jury

POSITIVE_APPROVAL_STRINGS: frozenset[str] = frozenset(
    {"true", "1", "1.0", "+1", "yes"}
    | {vote.strip().lower() for vote in simulated_jury.POSITIVE_APPROVAL_VOTES}
)

_ALL_SCALE_OPTIONS = frozenset(
    option.strip().lower()
    for scale in simulated_jury.ApprovalScale
    for option in simulated_jury.ApprovalScale.get_options(scale)
)

NEGATIVE_APPROVAL_STRINGS: frozenset[str] = frozenset(
    {"false", "0", "0.0", "-1", "no", "neither", "neutral", "none", "n/a"}
    | (_ALL_SCALE_OPTIONS - POSITIVE_APPROVAL_STRINGS)
)


def _is_missing(val: Any) -> bool:
  """Returns True if ``val`` is None, NaN, or pandas NA."""
  if val is None:
    return True
  if isinstance(val, (float, np.floating)):
    return math.isnan(float(val))
  try:
    result = pd.isna(val)
    return bool(result) if isinstance(result, (bool, np.bool_)) else False
  except (TypeError, ValueError):
    return False


def _coerce_bool_with_kind(val: Any) -> tuple[bool, str | None]:
  """Coerces a cell value to bool and classifies coercion anomalies.

  Args:
    val: Raw cell value from an approval matrix DataFrame.

  Returns:
    Tuple ``(value, kind)`` where ``kind`` is ``None`` for recognized values,
    ``"missing"`` for ``None``/``NaN``/``pd.NA``, or ``"unexpected"`` for
    unrecognized non-numeric strings.
  """
  if isinstance(val, (bool, np.bool_)):
    return bool(val), None
  if _is_missing(val):
    return False, "missing"
  if isinstance(val, (int, float, np.integer, np.floating)):
    return float(val) > 0.0, None
  text = str(val).strip().lower()
  if text in POSITIVE_APPROVAL_STRINGS:
    return True, None
  if text in NEGATIVE_APPROVAL_STRINGS:
    return False, None
  try:
    numeric = float(text)
  except ValueError:
    return False, "unexpected"
  if math.isnan(numeric):
    return False, "missing"
  return numeric > 0.0, None


def coerce_bool(val: Any) -> bool:
  """Coerces an approval matrix cell value to a boolean.

  Recognizes booleans, numeric values (positive -> True, non-positive -> False),
  and approval vote strings synced with
  ``simulated_jury.POSITIVE_APPROVAL_VOTES`` plus ``"+1"``, ``"true"``, ``"1"``,
  ``"1.0"``, and ``"yes"``. Logs a warning and returns ``False`` for missing
  (``None``/``NaN``) or unrecognized cell values so silent data corruption is
  surfaced.

  Args:
    val: Raw cell value from an approval matrix DataFrame.

  Returns:
    ``True`` if the cell represents an approval vote, otherwise ``False``.
  """
  value, kind = _coerce_bool_with_kind(val)
  if kind == "missing":
    logging.warning("Missing/NaN approval cell encountered; coercing to False.")
  elif kind == "unexpected":
    logging.warning(
        "Unexpected approval cell value %r; coercing to False.", val
    )
  return value


def read_approval_matrix_csv(
    csv_path: str | pathlib.Path,
) -> pd.DataFrame:
  """Reads a saved approval matrix CSV while preserving literal vote labels.

  Uses ``keep_default_na=False`` with ``na_values=[""]`` so literal labels
  like ``"Neither"`` or ``"N/A"`` are not silently converted to ``NaN``, while
  genuinely empty cells become ``NaN`` and are surfaced by ``coerce_bool``.

  Args:
    csv_path: Path to the approval matrix CSV file.

  Returns:
    DataFrame indexed by participant ID.
  """
  return pd.read_csv(
      csv_path,
      index_col=0,
      keep_default_na=False,
      na_values=[""],
  )


def normalize_approval_matrix(
    approval_matrix: pd.DataFrame,
    participant_ids: Sequence[str],
    propositions: Sequence[str],
    *,
    strict: bool = False,
    warn: bool = True,
) -> pd.DataFrame:
  """Normalizes an approval matrix to booleans indexed by participant ID.

  Strips whitespace from ``approval_matrix.index`` and requested
  ``participant_ids``, aligns rows and deduplicated columns to the requested
  participants and propositions, and coerces every cell to a boolean (emitting
  at most one summary warning for missing/NaN or unexpected cell values when
  ``warn`` is ``True``).

  Args:
    approval_matrix: Raw participant-by-proposition approval DataFrame.
    participant_ids: Ordered participant IDs expected in the matrix index.
    propositions: Ordered proposition texts expected in the matrix columns.
    strict: If ``True``, raises ``ValueError`` when any requested participant
      ID or proposition column is missing. If ``False`` (default), logs a
      warning (when ``warn`` is ``True``) and subsets to the available rows and
      columns.
    warn: If ``True`` (default), logs warnings for missing rows/columns (when
      not ``strict``) and a single summary warning for missing/NaN or
      unexpected cell values.

  Returns:
    Boolean DataFrame indexed by matched participant IDs with deduplicated
    matched proposition columns.

  Raises:
    ValueError: If ``strict=True`` and any requested participant IDs or
      proposition columns are absent from ``approval_matrix``.
  """
  matrix = approval_matrix.copy()
  matrix.index = matrix.index.astype(str).str.strip()

  cleaned_pids = [str(pid).strip() for pid in participant_ids]
  valid_pids = [pid for pid in cleaned_pids if pid in matrix.index]
  missing_pids = [pid for pid in cleaned_pids if pid not in matrix.index]

  valid_props = list(
      dict.fromkeys(prop for prop in propositions if prop in matrix.columns)
  )
  missing_props = [prop for prop in propositions if prop not in matrix.columns]

  if missing_pids:
    msg = (
        f"Approval matrix is missing {len(missing_pids)} of"
        f" {len(cleaned_pids)} participant(s): {missing_pids[:5]}"
    )
    if strict:
      raise ValueError(msg)
    if warn:
      logging.warning(msg)

  if missing_props:
    msg = (
        f"Approval matrix is missing {len(missing_props)} of"
        f" {len(propositions)} proposition column(s): {missing_props[:3]}"
    )
    if strict:
      raise ValueError(msg)
    if warn:
      logging.warning(msg)

  if not valid_pids or not valid_props:
    return pd.DataFrame(index=valid_pids, columns=valid_props)

  subset = pd.DataFrame(matrix.loc[valid_pids, valid_props], copy=True)
  missing_cells = 0
  unexpected_cells = 0
  unexpected_samples: list[Any] = []
  seen_unexpected: set[str] = set()
  for col in subset.columns:
    coerced: list[bool] = []
    for raw_val in subset[col]:
      value, kind = _coerce_bool_with_kind(raw_val)
      if kind == "missing":
        missing_cells += 1
      elif kind == "unexpected":
        unexpected_cells += 1
        sample_key = repr(raw_val)
        if sample_key not in seen_unexpected and len(unexpected_samples) < 5:
          seen_unexpected.add(sample_key)
          unexpected_samples.append(raw_val)
      coerced.append(value)
    subset[col] = pd.Series(coerced, index=subset.index, dtype=bool)

  if warn and (missing_cells or unexpected_cells):
    parts: list[str] = []
    if missing_cells:
      parts.append(f"{missing_cells} Missing/NaN approval cell(s)")
    if unexpected_cells:
      parts.append(
          f"{unexpected_cells} unexpected approval cell(s) (samples:"
          f" {unexpected_samples!r})"
      )
    logging.warning(
        "Approval matrix contained %s; coercing to False.",
        " and ".join(parts),
    )

  return subset


def normalize_text(text: str) -> str:
  """Normalizes text for case- and whitespace-insensitive comparison.

  Args:
    text: Input string to normalize.

  Returns:
    Lowercased string with collapsed internal whitespace.
  """
  return " ".join(text.strip().lower().split())


def escape_md_cell(text: str) -> str:
  """Sanitizes text for safe rendering inside a Markdown table cell.

  Collapses newlines and carriage returns to spaces and replaces pipe
  characters with slashes so table columns remain aligned.

  Args:
    text: Raw text to place in a Markdown table cell.

  Returns:
    Single-line Markdown-safe cell string.
  """
  collapsed = " ".join(str(text).splitlines()).strip()
  return collapsed.replace("|", "/")


def fmt_pct(val: float | None) -> str:
  """Formats a fraction in ``[0, 1]`` as a percentage string.

  Args:
    val: Fraction value or ``None``/``NaN``.

  Returns:
    Formatted percentage (e.g., ``"75.0%"``) or ``"N/A"``.
  """
  if val is None or (isinstance(val, float) and math.isnan(val)):
    return "N/A"
  return f"{val * 100.0:.1f}%"


def fmt_pp(val: float | None) -> str:
  """Formats a fractional difference as signed percentage points.

  Args:
    val: Fractional delta or ``None``/``NaN``.

  Returns:
    Formatted percentage-point delta (e.g., ``"+12.5 pp"``) or ``"N/A"``.
  """
  if val is None or (isinstance(val, float) and math.isnan(val)):
    return "N/A"
  return f"{val * 100.0:+.1f} pp"


def fmt_bool(val: bool | None) -> str:
  """Formats a boolean check result as ``PASS``, ``FAIL``, or ``N/A``.

  Args:
    val: Boolean check outcome or ``None``.

  Returns:
    ``"PASS"``, ``"FAIL"``, or ``"N/A"``.
  """
  if val is None:
    return "N/A"
  return "PASS" if val else "FAIL"


def fmt_float(val: float | None, decimals: int = 1) -> str:
  """Formats a floating-point number with fixed decimal places.

  Args:
    val: Numeric value or ``None``/``NaN``.
    decimals: Number of decimal places to display.

  Returns:
    Formatted decimal string or ``"N/A"``.
  """
  if val is None or (isinstance(val, float) and math.isnan(val)):
    return "N/A"
  return f"{val:.{decimals}f}"


def mean_metric(values: Sequence[float | None]) -> float | None:
  """Computes the arithmetic mean of non-missing numeric values.

  Args:
    values: Sequence of numeric values, possibly containing ``None`` or ``NaN``.

  Returns:
    Mean as a Python ``float``, or ``None`` if no valid values exist.
  """
  valid = [
      float(v)
      for v in values
      if v is not None and not (isinstance(v, float) and math.isnan(v))
  ]
  if not valid:
    return None
  return float(np.mean(valid))


def diff(a: float | None, b: float | None) -> float | None:
  """Computes ``a - b`` when both values are finite numbers.

  Args:
    a: Minuend, or ``None``/``NaN``.
    b: Subtrahend, or ``None``/``NaN``.

  Returns:
    ``float(a - b)`` if both inputs are present and non-NaN, else ``None``.
  """
  if (
      a is None
      or b is None
      or (isinstance(a, float) and math.isnan(a))
      or (isinstance(b, float) and math.isnan(b))
  ):
    return None
  return float(a - b)


def render_approval_matrix_markdown(
    participants_df: pd.DataFrame,
    propositions_df: pd.DataFrame,
    approval_matrix: pd.DataFrame,
    *,
    participant_id_col: str = "participant_id",
    statement_id_col: str = "statement_id",
    proposition_col: str = "proposition",
    topic_col: str | None = "topic",
    heading: str = (
        "## 2. Participant × Proposition Approval Matrix"
        " (`✓` = Approve, `·` = Disagree/Neither)"
    ),
) -> list[str]:
  """Renders a compact Participant x Proposition Markdown approval matrix.

  Args:
    participants_df: Participant panel DataFrame.
    propositions_df: DataFrame mapping short statement IDs to proposition text.
    approval_matrix: Raw or boolean participant-by-proposition DataFrame.
    participant_id_col: Participant ID column in ``participants_df``.
    statement_id_col: Short ID column in ``propositions_df``.
    proposition_col: Proposition text column in ``propositions_df``.
    topic_col: Optional topic column in ``participants_df``. Rendered when not
      ``None`` and present in ``participants_df.columns``.
    heading: Section heading placed above the Markdown table.

  Returns:
    List of Markdown lines for the section, or an empty list if no overlapping
    participants or propositions exist.
  """
  if (
      participants_df is None
      or propositions_df is None
      or approval_matrix is None
      or participants_df.empty
      or propositions_df.empty
      or approval_matrix.empty
  ):
    return []

  col_pairs = [
      (str(r[statement_id_col]), str(r[proposition_col]))
      for _, r in propositions_df.iterrows()
      if str(r[proposition_col]) in approval_matrix.columns
  ]
  if not col_pairs:
    return []

  matrix_pids = {str(idx).strip() for idx in approval_matrix.index}
  valid_pids = [
      pid
      for pid in participants_df[participant_id_col].astype(str).tolist()
      if pid.strip() in matrix_pids
  ]
  if not valid_pids:
    return []

  norm = normalize_approval_matrix(
      approval_matrix,
      valid_pids,
      [prop for _, prop in col_pairs],
      warn=False,
  )
  if norm.empty:
    return []

  has_topic = topic_col is not None and topic_col in participants_df.columns
  short_ids = [escape_md_cell(sid) for sid, _ in col_pairs]
  header_cols = " | ".join(f"`{sid}`" for sid in short_ids)
  sep_cols = " | ".join(":---:" for _ in short_ids)

  lines = [heading, ""]
  if has_topic:
    lines.append(f"| Participant | Topic | {header_cols} |")
    lines.append(f"| :--- | :--- | {sep_cols} |")
  else:
    lines.append(f"| Participant | {header_cols} |")
    lines.append(f"| :--- | {sep_cols} |")

  for _, p_row in participants_df.iterrows():
    pid = str(p_row[participant_id_col]).strip()
    if pid not in norm.index:
      continue
    pid_cell = escape_md_cell(pid)
    marks = " | ".join(
        "✓" if bool(norm.at[pid, prop]) else "·" for _, prop in col_pairs
    )
    if has_topic:
      topic = escape_md_cell(str(p_row[topic_col]))
      lines.append(f"| `{pid_cell}` | {topic} | {marks} |")
    else:
      lines.append(f"| `{pid_cell}` | {marks} |")

  return lines
