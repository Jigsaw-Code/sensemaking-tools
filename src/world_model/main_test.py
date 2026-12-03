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

from src.world_model import main as world_model_main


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


if __name__ == "__main__":
  unittest.main()
