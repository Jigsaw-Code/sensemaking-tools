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

"""Unit tests for clustering metric integration in src.evals.evals."""

import argparse
import asyncio
import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

import pandas as pd

from src.evals import embeddings_lib
from src.evals import evals


class RunClusteringMetricTest(unittest.TestCase):

  def _make_sample_df(self) -> pd.DataFrame:
    return pd.DataFrame([
        {"topic": "Housing", "opinion": "Build more", "quote": "q_h1"},
        {"topic": "Housing", "opinion": "Cap rents", "quote": "q_h2"},
        {"topic": "Housing", "opinion": "Other", "quote": "q_h_other"},
        {"topic": "Transit", "opinion": "Expand buses", "quote": "q_t1"},
        {"topic": "Transit", "opinion": "Add bike lanes", "quote": "q_t2"},
    ])

  def _make_fake_client(self) -> embeddings_lib.FakeEmbeddingsClient:
    return embeddings_lib.FakeEmbeddingsClient({
        "q_h1": [1.0, 0.0, 0.0, 0.0],
        "q_h2": [0.9, 0.43589, 0.0, 0.0],
        "q_h_other": [0.0, 0.0, 1.0, 0.0],
        "q_t1": [0.0, 0.0, 1.0, 0.0],
        "q_t2": [0.0, 0.0, 0.9, 0.43589],
        "Housing": [1.0, 0.0, 0.0, 0.0],
        "Transit": [0.0, 0.0, 1.0, 0.0],
        "Build more": [1.0, 0.0, 0.0, 0.0],
        "Cap rents": [0.0, 1.0, 0.0, 0.0],
        "Expand buses": [0.0, 0.0, 1.0, 0.0],
        "Add bike lanes": [0.0, 0.0, 0.0, 1.0],
        "Other": [0.0, 0.0, 1.0, 0.0],
    })

  def test_registered_clustering_metrics_write_expected_artifacts(self) -> None:
    df = self._make_sample_df()
    client = self._make_fake_client()

    expected_metrics = (
        ("topic_centroid_silhouette", 5, 2, 0),
        ("topic_label_silhouette", 5, 2, 0),
        ("opinion_centroid_silhouette", 5, 5, 0),
        ("opinion_label_silhouette", 5, 5, 0),
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      for metric_name, exp_samples, exp_clusters, exp_other in expected_metrics:
        with self.subTest(metric_name=metric_name):
          out_dir = pathlib.Path(tmpdir) / metric_name
          result = evals.run_clustering_metric(
              df, metric_name, out_dir, client=client
          )

          self.assertEqual(result.num_samples, exp_samples)
          self.assertEqual(result.num_clusters, exp_clusters)
          self.assertEqual(result.excluded_other_count, exp_other)

          summary_df = pd.read_csv(out_dir / "summary_metrics.csv")
          self.assertEqual(list(summary_df.columns), ["mean_score", "count"])
          self.assertEqual(int(summary_df.loc[0, "count"]), exp_samples)
          self.assertAlmostEqual(
              float(summary_df.loc[0, "mean_score"]),
              result.sample_mean_silhouette,
              places=6,
          )

          metrics_df = pd.read_csv(out_dir / "metrics.csv")
          self.assertEqual(
              list(metrics_df.columns),
              [
                  "group",
                  "cluster",
                  "count",
                  "silhouette",
                  "cohesion",
                  "separation",
              ],
          )
          self.assertEqual(metrics_df.shape[0], exp_clusters)
          if metric_name.startswith("opinion_"):
            self.assertCountEqual(
                metrics_df["group"].unique().tolist(), ["Housing", "Transit"]
            )
          else:
            self.assertTrue(metrics_df["group"].isna().all())

          summary_json = json.loads(
              (out_dir / "clustering_summary.json").read_text()
          )
          self.assertEqual(summary_json["num_samples"], exp_samples)
          self.assertEqual(summary_json["num_clusters"], exp_clusters)
          self.assertEqual(summary_json["excluded_other_count"], exp_other)

  def test_exclude_other_toggle_drops_other_cluster(self) -> None:
    df = self._make_sample_df()
    client = self._make_fake_client()

    with tempfile.TemporaryDirectory() as tmpdir:
      out_incl = pathlib.Path(tmpdir) / "incl"
      out_excl = pathlib.Path(tmpdir) / "excl"

      result_incl = evals.run_clustering_metric(
          df,
          "opinion_centroid_silhouette",
          out_incl,
          client=client,
      )
      result_excl = evals.run_clustering_metric(
          df,
          "opinion_centroid_silhouette",
          out_excl,
          client=client,
          exclude_other=True,
      )

      self.assertEqual(result_incl.excluded_other_count, 0)
      self.assertEqual(result_incl.num_samples, 5)
      self.assertEqual(result_incl.num_clusters, 5)
      metrics_incl = pd.read_csv(out_incl / "metrics.csv")
      self.assertIn("Other", metrics_incl["cluster"].tolist())

      self.assertEqual(result_excl.excluded_other_count, 1)
      self.assertEqual(result_excl.num_samples, 4)
      self.assertEqual(result_excl.num_clusters, 4)
      metrics_excl = pd.read_csv(out_excl / "metrics.csv")
      self.assertNotIn("Other", metrics_excl["cluster"].tolist())

  def test_unknown_clustering_metric_raises_value_error(self) -> None:
    df = self._make_sample_df()
    client = self._make_fake_client()
    with tempfile.TemporaryDirectory() as tmpdir:
      with self.assertRaisesRegex(ValueError, "Unknown clustering metric"):
        evals.run_clustering_metric(
            df, "nonexistent_metric", tmpdir, client=client
        )

  @mock.patch("src.evals.evals.run_clustering_metric")
  @mock.patch("src.evals.evals.embeddings_lib.GenaiEmbeddingsClient")
  @mock.patch("src.evals.evals.genai_model.GenaiModel")
  def test_main_allows_vertexai_adc_without_api_key(
      self,
      mock_genai_cls: mock.MagicMock,
      mock_embed_cls: mock.MagicMock,
      mock_run_clustering: mock.MagicMock,
  ) -> None:
    del mock_run_clustering
    with tempfile.TemporaryDirectory() as tmpdir:
      csv_path = pathlib.Path(tmpdir) / "in.csv"
      self._make_sample_df().to_csv(csv_path, index=False)
      args = argparse.Namespace(
          baseline_csv=str(csv_path),
          candidate_csv=None,
          output_dir=tmpdir,
          model_name="gemini-3.5-flash",
          metric_name="topic_centroid_silhouette",
          gemini_api_key=None,
          embedding_model_name=embeddings_lib.DEFAULT_EMBEDDING_MODEL,
          embedding_cache_path=None,
          exclude_other=False,
      )
      with mock.patch.dict(os.environ, {}, clear=True):
        asyncio.run(evals.main(args))
      mock_embed_cls.assert_not_called()

      with mock.patch.dict(
          os.environ, {"GOOGLE_GENAI_USE_VERTEXAI": "true"}, clear=True
      ):
        asyncio.run(evals.main(args))
      mock_embed_cls.assert_called_once_with(
          api_key=None,
          model_name=embeddings_lib.DEFAULT_EMBEDDING_MODEL,
          cache_path=None,
      )

      args.metric_name = "quote_extraction"
      args.candidate_csv = str(csv_path)  # Stop right after model init.
      with mock.patch.dict(
          os.environ, {"GOOGLE_GENAI_USE_VERTEXAI": "true"}, clear=True
      ):
        asyncio.run(evals.main(args))
      mock_genai_cls.assert_called_once_with(
          model_name="gemini-3.5-flash", gemini_api_key=None
      )


if __name__ == "__main__":
  unittest.main()
