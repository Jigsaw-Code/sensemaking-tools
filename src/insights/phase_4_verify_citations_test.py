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

"""Unit tests for phase_4_verify_citations."""

import asyncio
import pathlib
import tempfile
import unittest
from unittest import mock
import pandas as pd
from src.insights import phase_4_verify_citations


class VerifyCitationsTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    tmp_dir = tempfile.TemporaryDirectory()
    self.addCleanup(tmp_dir.cleanup)
    self.tmp_path = pathlib.Path(tmp_dir.name)

  def test_verify_single_insight_deep_research_success(self):
    async def _test():
      mock_client = mock.MagicMock()

      mock_interaction = mock.MagicMock()
      mock_interaction.id = "interaction_dr_123"
      mock_client.interactions.create.return_value = mock_interaction

      with mock.patch(
          "src.insights.phase_4_verify_citations.poll_interaction",
          return_value="Fetched page content: City bus delays averaged 18 minutes on Main St.",
      ):
        mock_eval_response = mock.MagicMock()
        mock_eval_response.parsed.verified = True
        mock_eval_response.parsed.reason = "Claim matches fetched webpage content."
        mock_client.models.generate_content.return_value = mock_eval_response

        row = {
            "full_insight": "Bus delays on Main Street average 18 minutes during peak hours.",
            "citation_text": "Fetch webpage and check average delay metric.",
            "citation_link": "https://example.gov/transit/stats",
            "source": "deep_research",
        }

        status, reason = await phase_4_verify_citations.verify_single_insight(
            client=mock_client,
            eval_model="gemini-3-flash-preview",
            file_agent_env_id="env_file_agent",
            fact_checking_env_id="fact_checking_sandbox",
            row=row,
            index=1,
        )

        self.assertEqual(status, phase_4_verify_citations.VerificationStatus.PASS)
        self.assertIn("matches", reason)
        mock_client.interactions.create.assert_called_once()
        call_kwargs = mock_client.interactions.create.call_args.kwargs
        self.assertEqual(call_kwargs["environment"], {"type": "remote"})
        self.assertIn("fact_checking_sandbox", call_kwargs["input"])

    asyncio.run(_test())

  def test_verify_single_insight_file_agent_success(self):
    async def _test():
      mock_client = mock.MagicMock()

      mock_interaction = mock.MagicMock()
      mock_interaction.id = "interaction_fa_123"
      mock_client.interactions.create.return_value = mock_interaction

      with mock.patch(
          "src.insights.phase_4_verify_citations.poll_interaction",
          return_value="Script computed total 311 pothole count = 412.",
      ):
        mock_eval_response = mock.MagicMock()
        mock_eval_response.parsed.verified = True
        mock_eval_response.parsed.reason = "Computed pothole count matches raw data."
        mock_client.models.generate_content.return_value = mock_eval_response

        row = {
            "full_insight": "311 received 412 pothole complaints in FY2025.",
            "citation_text": "Run pandas query on requests_311.csv for pothole category.",
            "citation_link": "/data/requests_311.csv",
            "source": "file_agent",
        }

        status, reason = await phase_4_verify_citations.verify_single_insight(
            client=mock_client,
            eval_model="gemini-3-flash-preview",
            file_agent_env_id="env_file_agent",
            fact_checking_env_id="fact_checking_sandbox",
            row=row,
            index=1,
        )

        self.assertEqual(status, phase_4_verify_citations.VerificationStatus.PASS)
        self.assertIn("matches", reason)
        call_kwargs = mock_client.interactions.create.call_args.kwargs
        self.assertEqual(call_kwargs["environment"], "env_file_agent")

    asyncio.run(_test())

  def test_verify_all_insights_loads_file_agent_metadata(self):
    """Ensures the file agent metadata mapping loads env_id and sandbox_work_dir."""

    async def _test():
      metadata_csv = self.tmp_path / "phase_2_file_agent_research.csv"
      meta_df = pd.DataFrame([{
          "topic": "Roads & Bridges",
          "proposal": "Repave Main Street.",
          "env_id": "env_abc",
          "sandbox_work_dir": "/workspace/runs/row_0",
          "research_output": "Found 412 pothole reports.",
      }])
      meta_df.to_csv(metadata_csv, index=False)

      insights_df = pd.DataFrame([{
          "topic": "Roads & Bridges",
          "proposal": "Repave Main Street.",
          "full_insight": "412 pothole reports were filed.",
          "citation_text": "Count rows in requests_311.csv.",
          "citation_link": "/data/requests_311.csv",
          "source": "file_agent",
      }])

      captured = {}

      async def fake_verify_single_insight(*args, **kwargs):
        captured["file_agent_env_id"] = args[2]
        captured["mapped_work_dir"] = kwargs.get("mapped_work_dir")
        return (
            phase_4_verify_citations.VerificationStatus.PASS,
            "Verified.",
        )

      with mock.patch.object(
          phase_4_verify_citations,
          "verify_single_insight",
          side_effect=fake_verify_single_insight,
      ):
        status_list, _ = await phase_4_verify_citations.verify_all_insights(
            client=mock.MagicMock(),
            eval_model="gemini-3-flash-preview",
            file_agent_env_id="env_fallback",
            fact_checking_env_id="fact_checking_sandbox",
            df=insights_df,
            file_agent_metadata_csv=str(metadata_csv),
            output_csv="",
        )

      self.assertEqual(status_list, ["PASS"])
      # Both values come from the metadata CSV, proving the mapping was built.
      self.assertEqual(captured["file_agent_env_id"], "env_abc")
      self.assertEqual(captured["mapped_work_dir"], "/workspace/runs/row_0")

    asyncio.run(_test())

  def test_verify_single_insight_honours_sandbox_timeout(self):
    """Ensures the configured sandbox timeout reaches poll_interaction.

    The 600s default silently converted slow sandbox runs into SKIP results,
    which is how a single contended environment produced a mass of SKIPs.
    """

    async def _test():
      mock_client = mock.MagicMock()
      mock_interaction = mock.MagicMock()
      mock_interaction.id = "interaction_timeout_1"
      mock_client.interactions.create.return_value = mock_interaction

      with mock.patch(
          "src.insights.phase_4_verify_citations.poll_interaction",
          return_value="Computed 412 potholes.",
      ) as mock_poll:
        mock_eval_response = mock.MagicMock()
        mock_eval_response.parsed.verified = True
        mock_eval_response.parsed.reason = "Matches."
        mock_client.models.generate_content.return_value = mock_eval_response

        row = {
            "full_insight": "311 received 412 pothole complaints in FY2025.",
            "citation_text": "Count pothole rows in requests_311.csv.",
            "citation_link": "/data/requests_311.csv",
            "source": "file_agent",
        }

        await phase_4_verify_citations.verify_single_insight(
            client=mock_client,
            eval_model="gemini-3-flash-preview",
            file_agent_env_id="env_file_agent",
            fact_checking_env_id="fact_checking_sandbox",
            row=row,
            index=1,
            sandbox_timeout_sec=1800,
        )

      self.assertEqual(mock_poll.call_args.kwargs["timeout_sec"], 1800)

    asyncio.run(_test())

  def test_verify_all_insights_caps_runs_per_environment_across_sources(self):
    """At most 3 sandbox runs share one environment, whatever their source.

    Regression test: the cap used to be the LLM --concurrency (10) and File
    Agent and fact checking runs were counted separately, so all 9 insights of
    a run hit one environment at once and every File Agent check timed out.
    """

    async def _test():
      rows = []
      for i in range(9):
        if i % 3 == 0:
          source = "deep_research"
        else:
          source = "file_agent"
        rows.append({
            "topic": "T",
            "proposal": "P",
            "full_insight": f"insight {i}",
            "citation_text": "trace",
            "citation_link": "/data/x.csv",
            "source": source,
        })
      insights_df = pd.DataFrame(rows)

      in_flight = 0
      peak = 0

      async def fake_verify_single_insight(*args, **kwargs):
        nonlocal in_flight, peak
        del args, kwargs
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return phase_4_verify_citations.VerificationStatus.PASS, "ok"

      with mock.patch.object(
          phase_4_verify_citations,
          "verify_single_insight",
          side_effect=fake_verify_single_insight,
      ):
        status_list, _ = await phase_4_verify_citations.verify_all_insights(
            client=mock.MagicMock(),
            eval_model="m",
            file_agent_env_id="shared_env",
            fact_checking_env_id="shared_env",
            df=insights_df,
            file_agent_metadata_csv="",
            output_csv="",
        )

      self.assertEqual(status_list, ["PASS"] * 9)
      self.assertEqual(
          phase_4_verify_citations.DEFAULT_MAX_SANDBOX_CONCURRENCY, 3
      )
      self.assertEqual(peak, phase_4_verify_citations.DEFAULT_MAX_SANDBOX_CONCURRENCY)

    asyncio.run(_test())

  def test_verify_insights_with_retries_reverifies_only_skipped_rows(self):
    """A second pass re-runs SKIP rows only and keeps PASS/FAIL results.

    Row 2 is skipped on its first verification (as a sandbox timeout would be)
    and passes on the second; rows 1 and 3 must not be verified again.
    """

    async def _test():
      insights_df = pd.DataFrame([
          {"topic": "T", "proposal": "P", "full_insight": "one",
           "citation_text": "t", "citation_link": "l", "source": "file_agent"},
          {"topic": "T", "proposal": "P", "full_insight": "two",
           "citation_text": "t", "citation_link": "l", "source": "deep_research"},
          {"topic": "T", "proposal": "P", "full_insight": "three",
           "citation_text": "t", "citation_link": "l", "source": "data_commons"},
      ])
      first_results = {
          1: (phase_4_verify_citations.VerificationStatus.PASS, "ok"),
          2: (phase_4_verify_citations.VerificationStatus.SKIP, "timed out"),
          3: (phase_4_verify_citations.VerificationStatus.FAIL, "mismatch"),
      }
      calls_by_pass = {1: [], 2: []}
      seen_indices = set()

      async def fake_verify_single_insight(*args, **kwargs):
        del kwargs
        index = args[5]
        if index in seen_indices:
          calls_by_pass[2].append(index)
          return phase_4_verify_citations.VerificationStatus.PASS, "ok on retry"
        seen_indices.add(index)
        calls_by_pass[1].append(index)
        return first_results[index]

      output_csv = self.tmp_path / "verified.csv"
      with mock.patch.object(
          phase_4_verify_citations,
          "verify_single_insight",
          side_effect=fake_verify_single_insight,
      ):
        status_list, reason_list = (
            await phase_4_verify_citations.verify_insights_with_retries(
                max_passes=2,
                client=mock.MagicMock(),
                eval_model="m",
                file_agent_env_id="env_fa",
                fact_checking_env_id="env_fc",
                df=insights_df,
                file_agent_metadata_csv="",
                output_csv=str(output_csv),
            )
        )

      self.assertEqual(status_list, ["PASS", "PASS", "FAIL"])
      self.assertEqual(reason_list, ["ok", "ok on retry", "mismatch"])
      self.assertEqual(sorted(calls_by_pass[1]), [1, 2, 3])
      self.assertEqual(calls_by_pass[2], [2])
      written = pd.read_csv(output_csv)
      self.assertEqual(list(written["verification_status"]), ["PASS", "PASS", "FAIL"])

    asyncio.run(_test())

  def test_verify_insights_with_retries_stops_after_max_passes(self):
    """Rows still SKIP after the last pass stay SKIP; no extra pass runs."""

    async def _test():
      insights_df = pd.DataFrame([
          {"topic": "T", "proposal": "P", "full_insight": "one",
           "citation_text": "t", "citation_link": "l", "source": "file_agent"},
      ])
      call_count = 0

      async def always_skip(*args, **kwargs):
        nonlocal call_count
        del args, kwargs
        call_count += 1
        return phase_4_verify_citations.VerificationStatus.SKIP, "down"

      with mock.patch.object(
          phase_4_verify_citations,
          "verify_single_insight",
          side_effect=always_skip,
      ):
        status_list, _ = (
            await phase_4_verify_citations.verify_insights_with_retries(
                max_passes=3,
                client=mock.MagicMock(),
                eval_model="m",
                file_agent_env_id="env_fa",
                fact_checking_env_id="env_fc",
                df=insights_df,
                file_agent_metadata_csv="",
                output_csv="",
            )
        )

      self.assertEqual(status_list, ["SKIP"])
      self.assertEqual(call_count, 3)

    asyncio.run(_test())

  def test_verify_insights_with_retries_skips_second_pass_without_skips(self):
    """No further pass runs when the first pass leaves nothing to retry."""

    async def _test():
      insights_df = pd.DataFrame([
          {"topic": "T", "proposal": "P", "full_insight": "one",
           "citation_text": "t", "citation_link": "l", "source": "file_agent"},
      ])
      call_count = 0

      async def always_pass(*args, **kwargs):
        nonlocal call_count
        del args, kwargs
        call_count += 1
        return phase_4_verify_citations.VerificationStatus.PASS, "ok"

      with mock.patch.object(
          phase_4_verify_citations,
          "verify_single_insight",
          side_effect=always_pass,
      ):
        status_list, _ = (
            await phase_4_verify_citations.verify_insights_with_retries(
                max_passes=2,
                client=mock.MagicMock(),
                eval_model="m",
                file_agent_env_id="env_fa",
                fact_checking_env_id="env_fc",
                df=insights_df,
                file_agent_metadata_csv="",
                output_csv="",
            )
        )

      self.assertEqual(status_list, ["PASS"])
      self.assertEqual(call_count, 1)

    asyncio.run(_test())

  def test_max_passes_flag_defaults_to_two(self):
    parser = phase_4_verify_citations.build_arg_parser()
    args = parser.parse_args(["--input_csv", "in.csv"])
    self.assertEqual(args.max_passes, 2)
    self.assertEqual(args.sandbox_timeout_sec, 600)
    self.assertEqual(args.gcp_project, "")
    self.assertEqual(args.gcp_location, "global")
    args = parser.parse_args([
        "--input_csv",
        "in.csv",
        "--max_passes",
        "4",
        "--gcp_project",
        "my-proj",
    ])
    self.assertEqual(args.max_passes, 4)
    self.assertEqual(args.gcp_project, "my-proj")

  def test_build_file_agent_verify_environment_mounts_run_folders(self):
    env = phase_4_verify_citations.build_file_agent_verify_environment(
        "gs://city-bucket/erie/", "run_42"
    )
    self.assertEqual(
        env,
        {
            "type": "remote",
            "sources": [
                {
                    "type": "gcs",
                    "source": "gs://city-bucket/erie/runs/run_42/data/",
                    "target": "/workspace/data",
                },
                {
                    "type": "gcs",
                    "source": "gs://city-bucket/erie/runs/run_42/work/",
                    "target": "/workspace/runs",
                },
            ],
            "network": {"allowlist": [{"domain": "*"}]},
        },
    )

  def test_verify_all_insights_uses_vertex_gcs_mounts_and_sandbox_client(self):
    async def _test():
      metadata_csv = self.tmp_path / "phase_2_file_agent_research.csv"
      pd.DataFrame([{
          "topic": "Roads",
          "proposal": "Repave State St.",
          "run_id": "run_erie_1",
          "sandbox_work_dir": "/workspace/runs/row_0",
          "research_output": "Found 120 miles of paved streets.",
      }]).to_csv(metadata_csv, index=False)

      insights_df = pd.DataFrame([
          {
              "topic": "Roads",
              "proposal": "Repave State St.",
              "full_insight": "Erie manages 120 miles of streets.",
              "citation_text": "Read streets_summary.csv.",
              "citation_link": "https://example.gov/streets.csv",
              "source": "file_agent",
          },
          {
              "topic": "Roads",
              "proposal": "Repave State St.",
              "full_insight": "Peer city repaved 15 miles.",
              "citation_text": "Check peer report.",
              "citation_link": "https://example.gov/peer",
              "source": "deep_research",
          },
      ])

      eval_client = mock.MagicMock(name="eval_client")
      sandbox_client = mock.MagicMock(name="sandbox_client")
      sandbox_client.interactions.create.side_effect = [
          mock.MagicMock(id="inter_fa"),
          mock.MagicMock(id="inter_dr"),
      ]
      mock_eval_response = mock.MagicMock()
      mock_eval_response.parsed.verified = True
      mock_eval_response.parsed.reason = "Verified."
      eval_client.models.generate_content.return_value = mock_eval_response

      with mock.patch(
          "src.insights.phase_4_verify_citations.poll_interaction",
          return_value="Verified output from sandbox.",
      ):
        status_list, _ = await phase_4_verify_citations.verify_all_insights(
            client=eval_client,
            eval_model="gemini-3.8-flash",
            file_agent_env_id="",
            fact_checking_env_id=phase_4_verify_citations.VERTEX_CLEAN_ENVIRONMENT,
            df=insights_df,
            file_agent_metadata_csv=str(metadata_csv),
            output_csv="",
            sandbox_client=sandbox_client,
            gcs_folder_path="gs://city-bucket/erie/",
        )

      self.assertEqual(status_list, ["PASS", "PASS"])
      eval_client.interactions.create.assert_not_called()
      self.assertEqual(sandbox_client.interactions.create.call_count, 2)
      self.assertEqual(eval_client.models.generate_content.call_count, 2)
      envs = [
          call.kwargs["environment"]
          for call in sandbox_client.interactions.create.call_args_list
      ]
      self.assertIn(
          phase_4_verify_citations.build_file_agent_verify_environment(
              "gs://city-bucket/erie/", "run_erie_1"
          ),
          envs,
      )
      self.assertIn(phase_4_verify_citations.VERTEX_CLEAN_ENVIRONMENT, envs)

    asyncio.run(_test())


if __name__ == "__main__":
  unittest.main()
