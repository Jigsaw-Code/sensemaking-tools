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

"""Tests for phase_2_run_file_agent."""

import argparse
import logging
import os
import tempfile
import types
import unittest
from unittest import mock

from src.insights import insights_prompts
from src.insights import phase_2_run_file_agent
import pandas as pd

_FOLDER_PATH = "gs://city-bucket/springfield/"

_VALID_FILE_SOURCES = {
    "budget.pdf": {
        "description": "FY2027 municipal budget.",
        "source_url": "https://example.com/budget.pdf",
    },
    "incidents.csv": {
        "description": "Traffic incident log.",
        "source_url": "https://example.com/incidents.csv",
    },
}


def _valid_config() -> insights_prompts.Config:
  """Returns a minimal valid File Agent config."""
  return insights_prompts.Config(
      gcs_folder_path=_FOLDER_PATH,
      file_sources=_VALID_FILE_SOURCES,
  )


def _make_interaction(
    status: str,
    steps: list | None = None,
    output_text: str | None = None,
    interaction_id: str = "inter-1",
) -> types.SimpleNamespace:
  """Builds a lightweight Interaction-shaped object without an `.error` field."""
  return types.SimpleNamespace(
      id=interaction_id,
      status=status,
      steps=steps,
      output_text=output_text,
  )


def _run_command_step(
    exit_code: int = 0, is_error: bool | None = None
) -> types.SimpleNamespace:
  """Builds a `run_command` FunctionResultStep-shaped object."""
  return types.SimpleNamespace(
      type="function_result",
      name="run_command",
      is_error=is_error,
      result=types.SimpleNamespace(ExitCode=exit_code, Output=""),
  )


class GetSkipReasonTest(unittest.TestCase):

  def test_returns_empty_string_when_ready(self):
    self.assertEqual(
        phase_2_run_file_agent.get_skip_reason(_valid_config(), "my-project"),
        "",
    )

  def test_skips_when_file_sources_missing(self):
    config = insights_prompts.Config(gcs_folder_path=_FOLDER_PATH)
    reason = phase_2_run_file_agent.get_skip_reason(config, "my-project")
    self.assertIn("file_sources", reason)

  def test_skips_when_gcs_folder_path_empty(self):
    config = insights_prompts.Config(file_sources=_VALID_FILE_SOURCES)
    reason = phase_2_run_file_agent.get_skip_reason(config, "my-project")
    self.assertIn("gcs_folder_path", reason)

  def test_skips_when_file_source_metadata_empty(self):
    for bad_entry in (
        {"description": "", "source_url": "https://example.com/a"},
        {"description": "A", "source_url": ""},
    ):
      config = insights_prompts.Config(
          gcs_folder_path=_FOLDER_PATH,
          file_sources={"a.csv": bad_entry},
      )
      reason = phase_2_run_file_agent.get_skip_reason(config, "my-project")
      self.assertIn("a.csv", reason)

  def test_skips_when_gcp_project_empty(self):
    reason = phase_2_run_file_agent.get_skip_reason(_valid_config(), "")
    self.assertIn("--gcp_project", reason)


class StageRunFilesTest(unittest.TestCase):

  def test_stages_all_configured_files_and_work_placeholder(self):
    client = mock.MagicMock()
    bucket = client.bucket.return_value
    blobs = {}

    def _get_blob(object_name):
      blob = blobs.setdefault(object_name, mock.MagicMock(name=object_name))
      blob.exists.return_value = True
      return blob

    bucket.blob.side_effect = _get_blob

    data_uri, work_uri = phase_2_run_file_agent.stage_run_files(
        client, _valid_config(), "run_123"
    )

    client.bucket.assert_called_once_with("city-bucket")
    self.assertEqual(
        data_uri, "gs://city-bucket/springfield/runs/run_123/data/"
    )
    self.assertEqual(
        work_uri, "gs://city-bucket/springfield/runs/run_123/work/"
    )
    self.assertEqual(
        bucket.copy_blob.call_args_list,
        [
            mock.call(
                blobs["springfield/sources/budget.pdf"],
                bucket,
                new_name="springfield/runs/run_123/data/budget.pdf",
            ),
            mock.call(
                blobs["springfield/sources/incidents.csv"],
                bucket,
                new_name="springfield/runs/run_123/data/incidents.csv",
            ),
        ],
    )
    blobs[
        "springfield/runs/run_123/work/.keep"
    ].upload_from_string.assert_called_once_with(b"")

  def test_missing_source_file_raises_before_any_copy(self):
    client = mock.MagicMock()
    bucket = client.bucket.return_value

    present_blob = mock.MagicMock()
    present_blob.exists.return_value = True
    missing_blob = mock.MagicMock()
    missing_blob.exists.return_value = False

    def _get_blob(object_name):
      if object_name.endswith("budget.pdf"):
        return present_blob
      return missing_blob

    bucket.blob.side_effect = _get_blob

    with self.assertRaises(FileNotFoundError) as ctx:
      phase_2_run_file_agent.stage_run_files(client, _valid_config(), "run_123")

    self.assertIn("springfield/sources/incidents.csv", str(ctx.exception))
    bucket.copy_blob.assert_not_called()


class BuildSandboxEnvironmentTest(unittest.TestCase):

  def test_builds_vertex_remote_environment_with_workspace_mounts(self):
    env = phase_2_run_file_agent.build_sandbox_environment(
        "gs://b/p/runs/r1/data/", "gs://b/p/runs/r1/work/"
    )
    self.assertEqual(
        env,
        {
            "type": "remote",
            "sources": [
                {
                    "type": "gcs",
                    "source": "gs://b/p/runs/r1/data/",
                    "target": "/workspace/data",
                },
                {
                    "type": "gcs",
                    "source": "gs://b/p/runs/r1/work/",
                    "target": "/workspace/runs",
                },
            ],
            "network": {"allowlist": [{"domain": "*"}]},
        },
    )


class RanSandboxCommandTest(unittest.TestCase):

  def test_requires_zero_exit_code_run_command_without_error(self):
    self.assertFalse(
        phase_2_run_file_agent.ran_sandbox_command(
            _make_interaction("completed")
        )
    )
    self.assertFalse(
        phase_2_run_file_agent.ran_sandbox_command(
            _make_interaction(
                "completed",
                [
                    types.SimpleNamespace(
                        type="function_result",
                        name="create_file",
                        is_error=None,
                        result=types.SimpleNamespace(Status="done"),
                    )
                ],
            )
        )
    )
    self.assertFalse(
        phase_2_run_file_agent.ran_sandbox_command(
            _make_interaction(
                "completed", [_run_command_step(exit_code=1, is_error=None)]
            )
        )
    )
    self.assertFalse(
        phase_2_run_file_agent.ran_sandbox_command(
            _make_interaction(
                "completed", [_run_command_step(exit_code=0, is_error=True)]
            )
        )
    )
    self.assertFalse(
        phase_2_run_file_agent.ran_sandbox_command(
            _make_interaction(
                "completed",
                [
                    types.SimpleNamespace(
                        type="function_result",
                        name="run_command",
                        is_error=None,
                        result="error",
                    )
                ],
            )
        )
    )
    self.assertTrue(
        phase_2_run_file_agent.ran_sandbox_command(
            _make_interaction(
                "completed",
                [
                    _run_command_step(exit_code=1, is_error=None),
                    _run_command_step(exit_code=0, is_error=None),
                ],
            )
        )
    )


class ProcessSingleFileAgentRowTest(unittest.TestCase):

  def _run(self, client, interaction_id="", timeout_seconds=60):
    env = phase_2_run_file_agent.build_sandbox_environment(
        "gs://b/data/", "gs://b/work/"
    )
    return phase_2_run_file_agent.process_single_file_agent_row(
        _valid_config(),
        index=2,
        topic="Roads",
        proposal="Repave Main St.",
        research_ideas_prompt="1. Check paving backlog.",
        interaction_id=interaction_id,
        environment=env,
        client=client,
        file_agent="antigravity-preview-05-2026",
        timeout_seconds=timeout_seconds,
    )

  def test_submits_new_interaction_and_returns_completed_report(self):
    client = mock.MagicMock()
    client.interactions.create.return_value = types.SimpleNamespace(id="new-id")
    client.interactions.get.return_value = _make_interaction(
        "completed",
        [_run_command_step()],
        output_text="Report text.\n## Approach\nPython.",
        interaction_id="new-id",
    )

    result = self._run(client)

    client.interactions.create.assert_called_once()
    create_kwargs = client.interactions.create.call_args.kwargs
    self.assertEqual(create_kwargs["agent"], "antigravity-preview-05-2026")
    self.assertTrue(create_kwargs["background"])
    self.assertEqual(create_kwargs["tools"], [{"type": "code_execution"}])
    self.assertEqual(create_kwargs["environment"]["type"], "remote")
    self.assertIn("/workspace/runs/row_2", create_kwargs["input"])
    self.assertEqual(
        result,
        (
            2,
            "new-id",
            "Report text.\n## Approach\nPython.",
            "/workspace/runs/row_2",
            "completed",
            "",
        ),
    )

  def test_resumes_existing_interaction_without_resubmitting(self):
    client = mock.MagicMock()
    client.interactions.get.return_value = _make_interaction(
        "completed",
        [_run_command_step()],
        output_text="Resumed report.",
        interaction_id="existing-id",
    )

    result = self._run(client, interaction_id="existing-id")

    client.interactions.create.assert_not_called()
    client.interactions.get.assert_called_once_with("existing-id")
    self.assertEqual(
        result,
        (
            2,
            "existing-id",
            "Resumed report.",
            "/workspace/runs/row_2",
            "completed",
            "",
        ),
    )

  def test_terminal_error_statuses_succeed_without_interaction_error_attr(self):
    for status in ("failed", "cancelled", "incomplete", "budget_exceeded"):
      client = mock.MagicMock()
      client.interactions.get.return_value = _make_interaction(
          status, interaction_id="err-id"
      )
      result = self._run(client, interaction_id="err-id")
      self.assertEqual(result[:4], (2, "err-id", "", "/workspace/runs/row_2"))
      self.assertEqual(result[4], status)
      self.assertIn(status, result[5])

  def test_completed_without_sandbox_command_fails_row(self):
    client = mock.MagicMock()
    client.interactions.get.return_value = _make_interaction(
        "completed",
        steps=[],
        output_text="Hallucinated report",
        interaction_id="x",
    )

    result = self._run(client, interaction_id="x")

    self.assertEqual(
        result[:5], (2, "x", "", "/workspace/runs/row_2", "failed")
    )
    self.assertIn("sandbox command", result[5])

  def test_completed_with_empty_output_fails_row(self):
    for empty_text in (None, "   "):
      client = mock.MagicMock()
      client.interactions.get.return_value = _make_interaction(
          "completed",
          [_run_command_step()],
          output_text=empty_text,
          interaction_id="x",
      )

      result = self._run(client, interaction_id="x")

      self.assertEqual(
          result[:5], (2, "x", "", "/workspace/runs/row_2", "failed")
      )
      self.assertIn("empty output", result[5])


class MainTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    # genai_model_test disables logging at import time; assertLogs needs it.
    previous_disable = logging.root.manager.disable
    logging.disable(logging.NOTSET)
    self.addCleanup(logging.disable, previous_disable)

  def _write_config(self, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
      f.write(
          '{"gcs_folder_path": "gs://city-bucket/springfield/",'
          ' "file_sources": {"budget.pdf": {"description": "Budget.",'
          ' "source_url": "https://example.com/budget.pdf"}}}'
      )

  def test_resumes_incomplete_rows_and_reuses_run_id(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      config_path = os.path.join(tmp_dir, "config.json")
      input_csv = os.path.join(tmp_dir, "input.csv")
      output_csv = os.path.join(tmp_dir, "output.csv")
      self._write_config(config_path)

      pd.DataFrame([
          {
              "topic": "Roads",
              "proposal": "Pave Main St.",
              "research_ideas_prompt": "Ideas 0",
          },
          {
              "topic": "Parks",
              "proposal": "Add shade trees.",
              "research_ideas_prompt": "Ideas 1",
          },
      ]).to_csv(input_csv, index=False)

      pd.DataFrame([
          {
              "topic": "Roads",
              "proposal": "Pave Main St.",
              "research_ideas_prompt": "Ideas 0",
              "interaction_id": "inter-0",
              "run_id": "saved_run_1",
              "sandbox_work_dir": "/workspace/runs/row_0",
              "research_output": "Existing report 0",
              "status": "completed",
              "error": "",
              "source": "file_agent",
          },
          {
              "topic": "Parks",
              "proposal": "Add shade trees.",
              "research_ideas_prompt": "Ideas 1",
              "interaction_id": "inter-1",
              "run_id": "",
              "sandbox_work_dir": "",
              "research_output": "",
              "status": "failed",
              "error": "previous timeout",
              "source": "file_agent",
          },
      ]).to_csv(output_csv, index=False)

      args = argparse.Namespace(
          input_csv=input_csv,
          output_csv=output_csv,
          config=config_path,
          gcp_project="my-project",
          gcp_location="global",
          file_agent="antigravity-preview-05-2026",
          timeout_seconds=60,
          max_concurrency=2,
      )

      with (
          mock.patch.object(
              phase_2_run_file_agent.storage, "Client"
          ) as storage_cls,
          mock.patch.object(
              phase_2_run_file_agent.genai, "Client"
          ) as genai_cls,
      ):
        bucket = storage_cls.return_value.bucket.return_value
        bucket.blob.return_value.exists.return_value = True
        genai_client = genai_cls.return_value
        genai_client.interactions.get.return_value = _make_interaction(
            "completed",
            [_run_command_step()],
            output_text="Completed report 1",
            interaction_id="inter-1",
        )

        phase_2_run_file_agent.main(args)

      bucket.copy_blob.assert_called_once()
      copied_dest = bucket.copy_blob.call_args.kwargs["new_name"]
      self.assertEqual(
          copied_dest, "springfield/runs/saved_run_1/data/budget.pdf"
      )
      genai_client.interactions.create.assert_not_called()
      genai_client.interactions.get.assert_called_once_with("inter-1")

      out_df = pd.read_csv(output_csv)
      self.assertEqual(list(out_df["run_id"]), ["saved_run_1", "saved_run_1"])
      self.assertEqual(
          list(out_df["research_output"]),
          ["Existing report 0", "Completed report 1"],
      )
      self.assertEqual(
          list(out_df["sandbox_work_dir"]),
          ["/workspace/runs/row_0", "/workspace/runs/row_1"],
      )
      self.assertEqual(list(out_df["status"]), ["completed", "completed"])
      self.assertEqual(list(out_df["source"]), ["file_agent", "file_agent"])

  def test_all_completed_rows_skips_gcs_and_vertex_clients(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      config_path = os.path.join(tmp_dir, "config.json")
      input_csv = os.path.join(tmp_dir, "input.csv")
      output_csv = os.path.join(tmp_dir, "output.csv")
      self._write_config(config_path)

      pd.DataFrame([{
          "topic": "Roads",
          "proposal": "Pave Main St.",
          "research_ideas_prompt": "Ideas 0",
      }]).to_csv(input_csv, index=False)
      pd.DataFrame([{
          "topic": "Roads",
          "proposal": "Pave Main St.",
          "research_ideas_prompt": "Ideas 0",
          "interaction_id": "inter-0",
          "run_id": "saved_run_1",
          "sandbox_work_dir": "/workspace/runs/row_0",
          "research_output": "Already done",
          "status": "completed",
          "error": "",
          "source": "file_agent",
      }]).to_csv(output_csv, index=False)

      args = argparse.Namespace(
          input_csv=input_csv,
          output_csv=output_csv,
          config=config_path,
          gcp_project="my-project",
          gcp_location="global",
          file_agent="antigravity-preview-05-2026",
          timeout_seconds=60,
          max_concurrency=2,
      )

      with (
          mock.patch.object(
              phase_2_run_file_agent.storage, "Client"
          ) as storage_cls,
          mock.patch.object(
              phase_2_run_file_agent.genai, "Client"
          ) as genai_cls,
      ):
        phase_2_run_file_agent.main(args)

      storage_cls.assert_not_called()
      genai_cls.assert_not_called()

  def test_incomplete_config_logs_warning_and_writes_skipped_csv(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      config_path = os.path.join(tmp_dir, "config.json")
      input_csv = os.path.join(tmp_dir, "input.csv")
      output_csv = os.path.join(tmp_dir, "output.csv")
      with open(config_path, "w", encoding="utf-8") as f:
        f.write("{}")
      pd.DataFrame([{
          "topic": "Roads",
          "proposal": "Pave Main St.",
          "research_ideas_prompt": "Ideas 0",
      }]).to_csv(input_csv, index=False)

      args = argparse.Namespace(
          input_csv=input_csv,
          output_csv=output_csv,
          config=config_path,
          gcp_project="",
          gcp_location="global",
          file_agent="antigravity-preview-05-2026",
          timeout_seconds=60,
          max_concurrency=2,
      )

      with (
          mock.patch.object(
              phase_2_run_file_agent.storage, "Client"
          ) as storage_cls,
          mock.patch.object(
              phase_2_run_file_agent.genai, "Client"
          ) as genai_cls,
          self.assertLogs(level="WARNING") as logs,
      ):
        phase_2_run_file_agent.main(args)

      storage_cls.assert_not_called()
      genai_cls.assert_not_called()
      self.assertIn("Skipping File Agent:", "\n".join(logs.output))
      out_df = pd.read_csv(output_csv).fillna("")
      self.assertEqual(list(out_df["status"]), ["skipped"])
      self.assertEqual(list(out_df["research_output"]), [""])
      self.assertEqual(list(out_df["source"]), ["file_agent"])

  def test_complete_config_with_missing_gcs_file_raises_error(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      config_path = os.path.join(tmp_dir, "config.json")
      input_csv = os.path.join(tmp_dir, "input.csv")
      output_csv = os.path.join(tmp_dir, "output.csv")
      self._write_config(config_path)
      pd.DataFrame([{
          "topic": "Roads",
          "proposal": "Pave Main St.",
          "research_ideas_prompt": "Ideas 0",
      }]).to_csv(input_csv, index=False)

      args = argparse.Namespace(
          input_csv=input_csv,
          output_csv=output_csv,
          config=config_path,
          gcp_project="my-project",
          gcp_location="global",
          file_agent="antigravity-preview-05-2026",
          timeout_seconds=60,
          max_concurrency=2,
      )

      with (
          mock.patch.object(
              phase_2_run_file_agent.storage, "Client"
          ) as storage_cls,
          self.assertRaises(FileNotFoundError),
      ):
        bucket = storage_cls.return_value.bucket.return_value
        bucket.blob.return_value.exists.return_value = False
        phase_2_run_file_agent.main(args)

  def test_get_args_defaults(self):
    with mock.patch(
        "sys.argv",
        [
            "phase_2_run_file_agent.py",
            "--input_csv",
            "in.csv",
            "--output_csv",
            "out.csv",
        ],
    ):
      args = phase_2_run_file_agent.get_args()
      self.assertEqual(args.gcp_project, "")
      self.assertEqual(args.gcp_location, "global")
      self.assertEqual(args.file_agent, "antigravity-preview-05-2026")
      self.assertEqual(args.timeout_seconds, 2700)
      self.assertEqual(args.max_concurrency, 5)

    with mock.patch(
        "sys.argv",
        [
            "phase_2_run_file_agent.py",
            "--input_csv",
            "in.csv",
            "--output_csv",
            "out.csv",
            "--gcp_project",
            "proj",
        ],
    ):
      args = phase_2_run_file_agent.get_args()
      self.assertEqual(args.gcp_project, "proj")


if __name__ == "__main__":
  unittest.main()
