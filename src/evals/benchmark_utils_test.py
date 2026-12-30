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
"""Unit tests for shared evaluation benchmark utilities."""

import logging
import math
import pathlib

import numpy as np
import pandas as pd
import pytest

from src.evals import benchmark_utils
from src.simulated_jury import simulated_jury


class TestCoerceBool:
  """Tests for coerce_bool across types, Likert labels, NaN, and unknowns."""

  @pytest.mark.parametrize(
      "val",
      [
          True,
          np.bool_(True),
          1,
          1.0,
          np.int64(2),
          np.float64(0.5),
          "true",
          "TRUE",
          "1",
          "1.0",
          "+1",
          "2",
          "0.5",
          "yes",
          "Agree",
          "Strongly Agree",
          "Somewhat Agree",
          "  strongly agree  ",
      ],
  )
  def test_positive_values_coerce_true_without_warning(self, val, caplog):
    with caplog.at_level(logging.WARNING):
      assert benchmark_utils.coerce_bool(val) is True
    assert not caplog.records

  def test_synced_with_simulated_jury_positive_votes(self, caplog):
    with caplog.at_level(logging.WARNING):
      for label in simulated_jury.POSITIVE_APPROVAL_VOTES:
        assert benchmark_utils.coerce_bool(label) is True
    assert not caplog.records

  @pytest.mark.parametrize(
      "val",
      [
          False,
          np.bool_(False),
          0,
          0.0,
          -1,
          np.int64(0),
          "false",
          "0",
          "0.0",
          "-1",
          "-2.5",
          "no",
          "n/a",
          "N/A",
          "Disagree",
          "Strongly Disagree",
          "Somewhat Disagree",
          "Neither Agree nor Disagree",
          "neither",
      ],
  )
  def test_negative_and_neutral_values_coerce_false_without_warning(
      self, val, caplog
  ):
    with caplog.at_level(logging.WARNING):
      assert benchmark_utils.coerce_bool(val) is False
    assert not caplog.records

  @pytest.mark.parametrize("val", [None, float("nan"), np.nan, pd.NA, "nan"])
  def test_missing_values_warn_and_return_false(self, val, caplog):
    with caplog.at_level(logging.WARNING):
      assert benchmark_utils.coerce_bool(val) is False
    assert any("Missing/NaN" in rec.message for rec in caplog.records)

  def test_unexpected_string_warns_and_returns_false(self, caplog):
    with caplog.at_level(logging.WARNING):
      assert benchmark_utils.coerce_bool("maybe") is False
    assert any(
        "Unexpected approval cell" in rec.message for rec in caplog.records
    )


class TestNormalizeApprovalMatrix:
  """Tests for normalize_approval_matrix and read_approval_matrix_csv."""

  def test_strips_index_and_handles_nan_cells(self, caplog):
    raw = pd.DataFrame(
        {
            "Prop A": ["Strongly Agree", float("nan")],
            "Prop B": ["+1", "Disagree"],
        },
        index=[" p01 ", "p02  "],
    )
    with caplog.at_level(logging.WARNING):
      norm = benchmark_utils.normalize_approval_matrix(
          raw, ["p01", "p02"], ["Prop A", "Prop B"]
      )
    assert list(norm.index) == ["p01", "p02"]
    assert list(norm.columns) == ["Prop A", "Prop B"]
    assert str(norm["Prop A"].dtype) == "boolean"
    assert bool(norm.at["p01", "Prop A"]) is True
    assert pd.isna(norm.at["p02", "Prop A"])
    assert bool(norm.at["p01", "Prop B"]) is True
    assert bool(norm.at["p02", "Prop B"]) is False
    assert any("Missing/NaN" in rec.message for rec in caplog.records)

  def test_warns_on_missing_participants_and_propositions(self, caplog):
    raw = pd.DataFrame({"Prop A": [True]}, index=["p01"])
    with caplog.at_level(logging.WARNING):
      norm = benchmark_utils.normalize_approval_matrix(
          raw, ["p01", "p02"], ["Prop A", "Prop B"]
      )
    assert list(norm.index) == ["p01"]
    assert list(norm.columns) == ["Prop A"]
    assert any(
        "missing 1 of 2 participant" in r.message for r in caplog.records
    )
    assert any(
        "missing 1 of 2 proposition" in r.message for r in caplog.records
    )

  def test_strict_raises_on_missing_participants_or_propositions(self):
    raw = pd.DataFrame({"Prop A": [True]}, index=["p01"])
    with pytest.raises(ValueError, match="missing 1 of 2 participant"):
      benchmark_utils.normalize_approval_matrix(
          raw, ["p01", "p02"], ["Prop A"], strict=True
      )
    with pytest.raises(ValueError, match="missing 1 of 2 proposition"):
      benchmark_utils.normalize_approval_matrix(
          raw, ["p01"], ["Prop A", "Prop B"], strict=True
      )

  def test_read_approval_matrix_csv_preserves_literal_labels(
      self, tmp_path: pathlib.Path
  ):
    csv_path = tmp_path / "matrix.csv"
    csv_path.write_text(
        "participant_id,Prop A,Prop B\np01,Agree,Neither\np02,,Disagree\n",
        encoding="utf-8",
    )
    loaded = benchmark_utils.read_approval_matrix_csv(csv_path)
    assert loaded.at["p01", "Prop B"] == "Neither"
    assert pd.isna(loaded.at["p02", "Prop A"])

  def test_deduplicates_propositions_preserving_order(self):
    raw = pd.DataFrame(
        {"Prop A": [True], "Prop B": [False]},
        index=["p01"],
    )
    norm = benchmark_utils.normalize_approval_matrix(
        raw, ["p01"], ["Prop B", "Prop A", "Prop B"]
    )
    assert list(norm.columns) == ["Prop B", "Prop A"]
    assert isinstance(norm["Prop B"], pd.Series)
    assert bool(norm.at["p01", "Prop B"]) is False
    assert bool(norm.at["p01", "Prop A"]) is True

  def test_emits_single_summary_warning_for_missing_and_unexpected_cells(
      self, caplog
  ):
    raw = pd.DataFrame(
        {
            "Prop A": [float("nan"), None, "maybe"],
            "Prop B": ["unsure", "maybe", True],
        },
        index=["p01", "p02", "p03"],
    )
    with caplog.at_level(logging.WARNING):
      norm = benchmark_utils.normalize_approval_matrix(
          raw, ["p01", "p02", "p03"], ["Prop A", "Prop B"]
      )
    assert len(caplog.records) == 1
    msg = caplog.records[0].message
    assert "2 Missing/NaN approval cell(s)" in msg
    assert "3 unexpected approval cell(s)" in msg
    assert "preserving as NA" in msg
    assert "'maybe'" in msg
    assert "'unsure'" in msg
    assert pd.isna(norm.at["p01", "Prop A"])
    assert pd.isna(norm.at["p03", "Prop A"])
    assert bool(norm.at["p03", "Prop B"]) is True


class TestFormattingAndTextHelpers:
  """Tests for formatting, text normalization, and numeric summary helpers."""

  def test_fmt_helpers(self):
    assert benchmark_utils.fmt_pct(0.75) == "75.0%"
    assert benchmark_utils.fmt_pct(None) == "N/A"
    assert benchmark_utils.fmt_pct(float("nan")) == "N/A"

    assert benchmark_utils.fmt_pp(0.125) == "+12.5 pp"
    assert benchmark_utils.fmt_pp(-0.05) == "-5.0 pp"
    assert benchmark_utils.fmt_pp(None) == "N/A"
    assert benchmark_utils.fmt_pp(math.nan) == "N/A"

    assert benchmark_utils.fmt_bool(True) == "PASS"
    assert benchmark_utils.fmt_bool(False) == "FAIL"
    assert benchmark_utils.fmt_bool(None) == "N/A"

    assert benchmark_utils.fmt_float(3.14159) == "3.1"
    assert benchmark_utils.fmt_float(3.14159, decimals=2) == "3.14"
    assert benchmark_utils.fmt_float(None) == "N/A"
    assert benchmark_utils.fmt_float(float("nan")) == "N/A"

  def test_normalize_text_and_escape_md_cell(self):
    assert (
        benchmark_utils.normalize_text("  Keep   Cursive\nNow! ")
        == "keep cursive now!"
    )
    assert (
        benchmark_utils.escape_md_cell("Line 1\nLine 2 | Pipe")
        == "Line 1 Line 2 / Pipe"
    )

  def test_mean_metric_and_diff(self):
    assert benchmark_utils.mean_metric([0.2, None, float("nan"), 0.8]) == (
        pytest.approx(0.5)
    )
    assert benchmark_utils.mean_metric([None, float("nan")]) is None
    assert benchmark_utils.mean_metric([]) is None

    assert benchmark_utils.diff(0.8, 0.3) == pytest.approx(0.5)
    assert benchmark_utils.diff(None, 0.3) is None
    assert benchmark_utils.diff(0.8, float("nan")) is None


class TestRenderApprovalMatrixMarkdown:
  """Tests for Markdown approval-matrix rendering."""

  def test_renders_with_topic_and_collapses_newlines(self):
    participants_df = pd.DataFrame([
        {"participant_id": "p01", "topic": "Music |\nArts"},
        {"participant_id": "p02", "topic": "Budget"},
    ])
    propositions_df = pd.DataFrame([
        {"statement_id": "s1", "proposition": "Prop A"},
        {"statement_id": "s2", "proposition": "Prop B"},
    ])
    matrix = pd.DataFrame(
        {"Prop A": [True, False], "Prop B": [False, True]},
        index=["p01", "p02"],
    )
    lines = benchmark_utils.render_approval_matrix_markdown(
        participants_df, propositions_df, matrix
    )
    rendered = "\n".join(lines)
    assert "| Participant | Topic | `s1` | `s2` |" in rendered
    assert "| `p01` | Music / Arts | ✓ | · |" in rendered
    assert "| `p02` | Budget | · | ✓ |" in rendered

  def test_renders_without_topic_column(self):
    participants_df = pd.DataFrame([{"participant_id": "p01"}])
    propositions_df = pd.DataFrame(
        [{"statement_id": "s1", "proposition": "Prop A"}]
    )
    matrix = pd.DataFrame({"Prop A": [True]}, index=["p01"])
    lines = benchmark_utils.render_approval_matrix_markdown(
        participants_df, propositions_df, matrix
    )
    rendered = "\n".join(lines)
    assert "| Participant | `s1` |" in rendered
    assert "| `p01` | ✓ |" in rendered

  def test_returns_empty_list_for_empty_matrix(self):
    participants_df = pd.DataFrame([{"participant_id": "p01"}])
    propositions_df = pd.DataFrame(
        [{"statement_id": "s1", "proposition": "Prop A"}]
    )
    assert (
        benchmark_utils.render_approval_matrix_markdown(
            participants_df, propositions_df, pd.DataFrame()
        )
        == []
    )

  def test_does_not_emit_duplicate_warnings_for_missing_or_invalid_cells(
      self, caplog
  ):
    participants_df = pd.DataFrame([
        {"participant_id": "p01", "topic": "Music"},
        {"participant_id": "p02", "topic": "Budget"},
    ])
    propositions_df = pd.DataFrame([
        {"statement_id": "s1", "proposition": "Prop A"},
        {"statement_id": "s2", "proposition": "Prop B"},
    ])
    raw = pd.DataFrame({"Prop A": [float("nan")]}, index=["p01"])
    with caplog.at_level(logging.WARNING):
      lines = benchmark_utils.render_approval_matrix_markdown(
          participants_df, propositions_df, raw
      )
    assert not caplog.records
    assert "| `p01` | Music | ? |" in "\n".join(lines)
