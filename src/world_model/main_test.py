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

"""Unit tests for src.world_model.main CLI error handling."""

import contextlib
import io
import sys
import unittest
from unittest import mock

import pandas as pd

from src.world_model import main as world_model_main
from src.world_model import world_model


class WorldModelMainCliTest(unittest.TestCase):
  """Tests that CLI errors write to stderr and exit non-zero."""

  def test_missing_pickle_writes_error_to_stderr_and_exits_nonzero(self):
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    argv = [
        "world_model",
        "/nonexistent/path/missing_world_model.pkl",
        "--query",
        "selected_by_topic",
        "--output_format",
        "csv",
    ]
    with (
        mock.patch.object(sys, "argv", argv),
        contextlib.redirect_stdout(stdout_buf),
        contextlib.redirect_stderr(stderr_buf),
    ):
      with self.assertRaises(SystemExit) as ctx:
        world_model_main.main()

    self.assertEqual(ctx.exception.code, 1)
    self.assertEqual(stdout_buf.getvalue(), "")
    self.assertIn("Error:", stderr_buf.getvalue())

  def test_get_all_nuanced_propositions_binarizes_raw_votes(self):
    wm_data = {
        "nuanced_propositions": pd.DataFrame(
            [{"result": ["Prop A", "Prop B"]}]
        ),
        "nuanced_approval_matrix": pd.DataFrame(
            {
                "Prop A": ["Strongly Agree", "Disagree"],
                "Prop B": ["Neither Agree nor Disagree", float("nan")],
            },
            index=["p1", "p2"],
        ),
    }
    df = world_model.get_all_nuanced_propositions(wm_data).set_index(
        "proposition"
    )
    self.assertAlmostEqual(df.loc["Prop A", "approval_rate"], 0.5)
    self.assertAlmostEqual(df.loc["Prop B", "approval_rate"], 0.0)


if __name__ == "__main__":
  unittest.main()
