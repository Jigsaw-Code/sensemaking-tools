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

"""Unit tests for phase_5_generate_proposal_reports."""

import asyncio
import json
import pathlib
import tempfile
import unittest
from unittest import mock

from src.insights import phase_5_generate_proposal_reports
import pandas as pd


class GenerateProposalReportsTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    tmp_dir = tempfile.TemporaryDirectory()
    self.addCleanup(tmp_dir.cleanup)
    self.tmp_path = pathlib.Path(tmp_dir.name)

  def test_get_args_parses_required_and_optional_flags(self):
    args = phase_5_generate_proposal_reports.get_args([
        "--insights_csv",
        "phase_4_verified_insights.csv",
        "--deep_research_csv",
        "phase_2_deep_research.csv",
        "--output_csv",
        "phase_5_proposal_reports.csv",
        "--config",
        "city_config.json",
        "--gemini_api_key",
        "test-key",
        "--model_name",
        "gemini-test",
        "--concurrency",
        "4",
    ])
    self.assertEqual(args.insights_csv, "phase_4_verified_insights.csv")
    self.assertEqual(args.deep_research_csv, ["phase_2_deep_research.csv"])
    self.assertEqual(args.output_csv, "phase_5_proposal_reports.csv")
    self.assertEqual(args.config, "city_config.json")
    self.assertEqual(args.gemini_api_key, "test-key")
    self.assertEqual(args.model_name, "gemini-test")
    self.assertEqual(args.concurrency, 4)

  def test_main_reads_verified_insights_and_writes_output_csv(self):
    insights_csv = self.tmp_path / "phase_4_verified_insights.csv"
    pd.DataFrame([{
        "topic": "Roads",
        "proposal": "Repave Main Street.",
        "full_insight": "Main Street has 120 potholes.",
        "citation_text": "Paving audit.",
        "citation_link": "https://example.gov/audit.pdf",
        "category": "problem_sizing",
        "source": "deep_research",
        "verification_status": "PASS",
    }]).to_csv(insights_csv, index=False)

    deep_csv = self.tmp_path / "phase_2_deep_research.csv"
    pd.DataFrame([{
        "topic": "Roads",
        "proposal": "Repave Main Street.",
        "research_output": "Audit findings.",
        "research_ideas_prompt": "Check paving backlog.",
        "quotes": json.dumps(["Main Street needs repaving."]),
    }]).to_csv(deep_csv, index=False)

    output_csv = self.tmp_path / "phase_5_proposal_reports.csv"
    expected_df = pd.DataFrame([{
        "topic": "Roads",
        "proposal": "Repave Main Street.",
        "report_json": json.dumps({"proposal": "Repave Main Street."}),
    }])

    captured = {}

    async def fake_run_reports_stage(
        args,
        config,
        model,
        research_df,
        insights_df,
        *,
        reports_csv=None,
        checkpoint_file=None,
    ):
      del args, config, model
      captured["research_df"] = research_df
      captured["insights_df"] = insights_df
      captured["reports_csv"] = reports_csv
      captured["checkpoint_file"] = checkpoint_file
      return expected_df

    args = phase_5_generate_proposal_reports.get_args([
        "--insights_csv",
        str(insights_csv),
        "--deep_research_csv",
        str(deep_csv),
        "--output_csv",
        str(output_csv),
        "--gemini_api_key",
        "test-key",
    ])

    with (
        mock.patch.object(
            phase_5_generate_proposal_reports.genai_model,
            "GenaiModel",
            return_value=mock.MagicMock(),
        ),
        mock.patch.object(
            phase_5_generate_proposal_reports.phase_3_generate_structured_insights,
            "run_reports_stage",
            side_effect=fake_run_reports_stage,
        ),
    ):
      result_df = asyncio.run(phase_5_generate_proposal_reports.main(args))

    self.assertEqual(len(result_df), 1)
    self.assertEqual(captured["reports_csv"], str(output_csv))
    self.assertEqual(
        captured["checkpoint_file"], f"{output_csv}.checkpoint.jsonl"
    )
    self.assertEqual(
        list(captured["insights_df"]["verification_status"]), ["PASS"]
    )
    self.assertEqual(
        list(captured["research_df"]["proposal"]), ["Repave Main Street."]
    )


if __name__ == "__main__":
  unittest.main()
