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

"""Unit tests for src.evals.clustering_evals."""

import json
import math
import os
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from sklearn import metrics as sklearn_metrics

from src.evals import clustering_evals
from src.evals import embeddings_lib


class ClusteringEvalsTest(unittest.TestCase):

  def test_centroid_well_separated_orthogonal_clusters(self) -> None:
    df = pd.DataFrame([
        {"quote": "q1", "opinion": "Op A"},
        {"quote": "q2", "opinion": "Op A"},
        {"quote": "q3", "opinion": "Op B"},
        {"quote": "q4", "opinion": "Op B"},
    ])
    original_copy = df.copy()
    client = embeddings_lib.FakeEmbeddingsClient({
        "q1": [1.0, 0.0],
        "q2": [2.0, 0.0],
        "q3": [0.0, 1.0],
        "q4": [0.0, 3.0],
    })
    config = clustering_evals.SilhouetteConfig(
        text_col="quote",
        cluster_col="opinion",
        method=clustering_evals.SilhouetteMethod.CENTROID,
    )

    result = clustering_evals.evaluate_clustering(
        df, client=client, config=config
    )

    pd.testing.assert_frame_equal(df, original_copy)
    self.assertEqual(result.method, clustering_evals.SilhouetteMethod.CENTROID)
    self.assertAlmostEqual(result.sample_mean_silhouette, 1.0, places=6)
    self.assertAlmostEqual(result.cluster_mean_silhouette, 1.0, places=6)
    self.assertAlmostEqual(result.mean_cohesion, 0.0, places=6)
    self.assertAlmostEqual(result.mean_separation, 1.0, places=6)
    self.assertEqual(result.num_clusters, 2)
    self.assertEqual(result.num_samples, 4)
    self.assertEqual(result.excluded_other_count, 0)
    self.assertCountEqual(
        [score.cluster for score in result.per_cluster], ["Op A", "Op B"]
    )

  def test_centroid_overlapping_misassigned_quotes_yield_negative_silhouette(
      self,
  ) -> None:
    # Each cluster has two core quotes plus one quote pointing at the rival.
    df = pd.DataFrame([
        {"quote": "a1", "opinion": "A"},
        {"quote": "a2", "opinion": "A"},
        {"quote": "a_bad", "opinion": "A"},
        {"quote": "b1", "opinion": "B"},
        {"quote": "b2", "opinion": "B"},
        {"quote": "b_bad", "opinion": "B"},
    ])
    client = embeddings_lib.FakeEmbeddingsClient({
        "a1": [1.0, 0.0],
        "a2": [1.0, 0.0],
        "a_bad": [0.0, 1.0],
        "b1": [0.0, 1.0],
        "b2": [0.0, 1.0],
        "b_bad": [1.0, 0.0],
    })
    # Verify swapped-label centroid case where members are pure opposites.
    df_inverted = pd.DataFrame([
        {"quote": "q1", "opinion": "A"},
        {"quote": "q2", "opinion": "A"},
        {"quote": "q3", "opinion": "B"},
        {"quote": "q4", "opinion": "B"},
    ])
    client_overlap = embeddings_lib.FakeEmbeddingsClient({
        "q1": [1.0, 0.0],
        "q2": [-1.0, 0.0],
        "q3": [1.0, 0.0],
        "q4": [1.0, 0.0],
    })

    result_mixed = clustering_evals.evaluate_clustering(
        df,
        client=client,
        config=clustering_evals.SilhouetteConfig(
            method=clustering_evals.SilhouetteMethod.CENTROID
        ),
    )
    result_overlap = clustering_evals.evaluate_clustering(
        df_inverted,
        client=client_overlap,
        config=clustering_evals.SilhouetteConfig(
            method=clustering_evals.SilhouetteMethod.CENTROID
        ),
    )

    self.assertLess(result_mixed.sample_mean_silhouette, 0.5)
    # Cluster A has zero-norm mean centroid (distance 1.0), so q1 is closer to
    # cluster B (distance 0.0), yielding strictly negative silhouette for A.
    score_by_cluster = {s.cluster: s for s in result_overlap.per_cluster}
    self.assertLess(score_by_cluster["A"].silhouette, 0.0)

  def test_label_mode_aligned_vs_inverted_labels(self) -> None:
    df = pd.DataFrame([
        {"quote": "q_a1", "opinion": "Label A"},
        {"quote": "q_a2", "opinion": "Label A"},
        {"quote": "q_b1", "opinion": "Label B"},
        {"quote": "q_b2", "opinion": "Label B"},
    ])
    config = clustering_evals.SilhouetteConfig(
        method=clustering_evals.SilhouetteMethod.LABEL
    )

    aligned_client = embeddings_lib.FakeEmbeddingsClient({
        "q_a1": [1.0, 0.0],
        "q_a2": [1.0, 0.0],
        "q_b1": [0.0, 1.0],
        "q_b2": [0.0, 1.0],
        "Label A": [1.0, 0.0],
        "Label B": [0.0, 1.0],
    })
    inverted_client = embeddings_lib.FakeEmbeddingsClient({
        "q_a1": [1.0, 0.0],
        "q_a2": [1.0, 0.0],
        "q_b1": [0.0, 1.0],
        "q_b2": [0.0, 1.0],
        "Label A": [0.0, 1.0],
        "Label B": [1.0, 0.0],
    })

    aligned = clustering_evals.evaluate_clustering(
        df, client=aligned_client, config=config
    )
    inverted = clustering_evals.evaluate_clustering(
        df, client=inverted_client, config=config
    )

    self.assertAlmostEqual(aligned.sample_mean_silhouette, 1.0, places=6)
    self.assertAlmostEqual(aligned.cluster_mean_silhouette, 1.0, places=6)
    self.assertAlmostEqual(inverted.sample_mean_silhouette, -1.0, places=6)
    self.assertAlmostEqual(inverted.cluster_mean_silhouette, -1.0, places=6)

  def test_pairwise_mode_matches_sklearn_and_handles_all_singletons(
      self,
  ) -> None:
    df = pd.DataFrame([
        {"quote": "q1", "opinion": "A"},
        {"quote": "q2", "opinion": "A"},
        {"quote": "q3", "opinion": "B"},
        {"quote": "q4", "opinion": "B"},
        {"quote": "q5", "opinion": "C"},
    ])
    vectors = {
        "q1": [1.0, 0.1, 0.0],
        "q2": [1.0, 0.0, 0.0],
        "q3": [0.0, 1.0, 0.1],
        "q4": [0.0, 1.0, 0.0],
        "q5": [0.0, 0.0, 1.0],
    }
    client = embeddings_lib.FakeEmbeddingsClient(vectors)
    config = clustering_evals.SilhouetteConfig(
        method=clustering_evals.SilhouetteMethod.PAIRWISE
    )

    result = clustering_evals.evaluate_clustering(
        df, client=client, config=config
    )

    x_unit = np.vstack([
        embeddings_lib.l2_normalize(np.array(vectors[q])).astype(np.float64)
        for q in df["quote"]
    ])
    expected_samples = sklearn_metrics.silhouette_samples(
        x_unit, df["opinion"].tolist(), metric="cosine"
    )
    self.assertAlmostEqual(
        result.sample_mean_silhouette, float(expected_samples.mean()), places=6
    )
    scores_by_cluster = {s.cluster: s for s in result.per_cluster}
    # Singleton cluster C has Rousseeuw silhouette 0.0 and cohesion 0.0.
    self.assertAlmostEqual(scores_by_cluster["C"].silhouette, 0.0, places=6)
    self.assertAlmostEqual(scores_by_cluster["C"].cohesion, 0.0, places=6)

    # All-singleton clustering should return 0.0 instead of raising in sklearn.
    singleton_df = pd.DataFrame([
        {"quote": "q1", "opinion": "A"},
        {"quote": "q3", "opinion": "B"},
    ])
    singleton_result = clustering_evals.evaluate_clustering(
        singleton_df, client=client, config=config
    )
    self.assertAlmostEqual(
        singleton_result.sample_mean_silhouette, 0.0, places=6
    )
    self.assertAlmostEqual(
        singleton_result.cluster_mean_silhouette, 0.0, places=6
    )

  def test_include_other_default_and_opt_in_exclude(self) -> None:
    df = pd.DataFrame([
        {"quote": "q1", "opinion": "Op A"},
        {"quote": "q2", "opinion": "Op B"},
        {"quote": "q3", "opinion": "Other"},
        {"quote": "q4", "opinion": "  other  "},
    ])
    client = embeddings_lib.FakeEmbeddingsClient({
        "q1": [1.0, 0.0],
        "q2": [0.0, 1.0],
        "q3": [1.0, 0.0],
        "q4": [0.0, 1.0],
    })

    included = clustering_evals.evaluate_clustering(
        df,
        client=client,
        config=clustering_evals.SilhouetteConfig(),
    )
    excluded = clustering_evals.evaluate_clustering(
        df,
        client=client,
        config=clustering_evals.SilhouetteConfig(exclude_other=True),
    )

    self.assertEqual(included.excluded_other_count, 0)
    self.assertEqual(included.num_clusters, 4)
    self.assertEqual(included.num_samples, 4)
    self.assertLess(included.sample_mean_silhouette, 1.0)

    self.assertEqual(excluded.excluded_other_count, 2)
    self.assertEqual(excluded.num_clusters, 2)
    self.assertEqual(excluded.num_samples, 2)
    self.assertAlmostEqual(excluded.sample_mean_silhouette, 1.0, places=6)

  def test_group_by_col_isolates_sibling_clusters_and_skips_singleton_groups(
      self,
  ) -> None:
    # Op 1A and Op 2A share the exact same vector, but live in distinct topics.
    df = pd.DataFrame([
        {"topic": "T1", "opinion": "Op 1A", "quote": "q1"},
        {"topic": "T1", "opinion": "Op 1B", "quote": "q2"},
        {"topic": "T2", "opinion": "Op 2A", "quote": "q3"},
        {"topic": "T2", "opinion": "Op 2B", "quote": "q4"},
        {"topic": "T3", "opinion": "Only Op", "quote": "q5"},
    ])
    client = embeddings_lib.FakeEmbeddingsClient({
        "q1": [1.0, 0.0, 0.0],
        "q2": [0.0, 1.0, 0.0],
        "q3": [1.0, 0.0, 0.0],
        "q4": [0.0, 0.0, 1.0],
        "q5": [1.0, 1.0, 1.0],
    })

    grouped = clustering_evals.evaluate_clustering(
        df,
        client=client,
        config=clustering_evals.SilhouetteConfig(
            group_by_col="topic",
            method=clustering_evals.SilhouetteMethod.CENTROID,
        ),
    )
    ungrouped = clustering_evals.evaluate_clustering(
        df[df["topic"] != "T3"],
        client=client,
        config=clustering_evals.SilhouetteConfig(
            group_by_col=None,
            method=clustering_evals.SilhouetteMethod.CENTROID,
        ),
    )

    self.assertEqual(grouped.num_clusters, 4)
    self.assertEqual(grouped.num_samples, 4)
    self.assertAlmostEqual(grouped.sample_mean_silhouette, 1.0, places=6)
    self.assertCountEqual(
        [(s.group, s.cluster) for s in grouped.per_cluster],
        [("T1", "Op 1A"), ("T1", "Op 1B"), ("T2", "Op 2A"), ("T2", "Op 2B")],
    )
    # Without topic grouping, Op 1A and Op 2A collide at distance 0.
    self.assertLess(ungrouped.sample_mean_silhouette, 1.0)

  def test_unbalanced_clusters_distinguish_sample_vs_cluster_mean_silhouette(
      self,
  ) -> None:
    # Cluster A has 4 quotes matching Label A perfectly (silhouette = 1.0).
    # Cluster B has 1 quote at 60 degrees from Label A and 30 from Label B:
    # cohesion = 1 - sqrt(3)/2, separation = 0.5, silhouette = sqrt(3) - 1.
    df = pd.DataFrame([
        {"quote": "a1", "opinion": "Label A"},
        {"quote": "a2", "opinion": "Label A"},
        {"quote": "a3", "opinion": "Label A"},
        {"quote": "a4", "opinion": "Label A"},
        {"quote": "b1", "opinion": "Label B"},
    ])
    client = embeddings_lib.FakeEmbeddingsClient({
        "a1": [1.0, 0.0],
        "a2": [1.0, 0.0],
        "a3": [1.0, 0.0],
        "a4": [1.0, 0.0],
        "b1": [0.5, math.sqrt(3.0) / 2.0],
        "Label A": [1.0, 0.0],
        "Label B": [0.0, 1.0],
    })

    result = clustering_evals.evaluate_clustering(
        df,
        client=client,
        config=clustering_evals.SilhouetteConfig(
            method=clustering_evals.SilhouetteMethod.LABEL
        ),
    )

    expected_b = math.sqrt(3.0) - 1.0
    expected_sample_mean = (4.0 * 1.0 + expected_b) / 5.0
    expected_cluster_mean = (1.0 + expected_b) / 2.0
    self.assertAlmostEqual(
        result.sample_mean_silhouette, expected_sample_mean, places=5
    )
    self.assertAlmostEqual(
        result.cluster_mean_silhouette, expected_cluster_mean, places=5
    )
    self.assertGreater(
        result.sample_mean_silhouette, result.cluster_mean_silhouette
    )

  def test_fewer_than_two_clusters_returns_nan_without_calling_client(
      self,
  ) -> None:
    df = pd.DataFrame([
        {"quote": "q1", "opinion": "Only Op"},
        {"quote": "q2", "opinion": "Other"},
        {"quote": "  ", "opinion": "Blank Quote"},
    ])
    client = embeddings_lib.FakeEmbeddingsClient({})

    result = clustering_evals.evaluate_clustering(
        df,
        client=client,
        config=clustering_evals.SilhouetteConfig(exclude_other=True),
    )

    self.assertTrue(math.isnan(result.sample_mean_silhouette))
    self.assertTrue(math.isnan(result.cluster_mean_silhouette))
    self.assertTrue(math.isnan(result.mean_cohesion))
    self.assertTrue(math.isnan(result.mean_separation))
    self.assertEqual(result.num_clusters, 0)
    self.assertEqual(result.num_samples, 0)
    self.assertEqual(result.excluded_other_count, 1)
    self.assertEqual(result.per_cluster, ())
    self.assertEqual(client.requested_texts, [])
    self.assertTrue(result.to_per_cluster_dataframe().empty)

  def test_missing_required_columns_raises_value_error(self) -> None:
    df = pd.DataFrame([{"quote": "q1"}])
    client = embeddings_lib.FakeEmbeddingsClient({})
    with self.assertRaisesRegex(ValueError, "Missing required column"):
      clustering_evals.evaluate_clustering(
          df, client=client, config=clustering_evals.SilhouetteConfig()
      )


class ClusterSetSimilarityTest(unittest.TestCase):

  def test_analytical_identities_and_symmetry(self) -> None:
    client = embeddings_lib.FakeEmbeddingsClient({
        "A": [1.0, 0.0],
        "B": [0.0, 1.0],
        "C": [math.sqrt(0.5), math.sqrt(0.5)],
    })

    self.assertAlmostEqual(
        clustering_evals.compute_cluster_set_similarity(
            ["A", "B"], ["A", "B"], client=client
        ),
        1.0,
        places=6,
    )
    self.assertAlmostEqual(
        clustering_evals.compute_cluster_set_similarity(
            ["A"], ["B"], client=client
        ),
        0.0,
        places=6,
    )
    # A->B,C has max sim sqrt(0.5); B->A is 0.0 and C->A is sqrt(0.5).
    sim_ab = clustering_evals.compute_cluster_set_similarity(
        ["A"], ["B", "C"], client=client
    )
    sim_ba = clustering_evals.compute_cluster_set_similarity(
        ["B", "C"], ["A"], client=client
    )
    expected = 0.5 * (math.sqrt(0.5) + 0.5 * (0.0 + math.sqrt(0.5)))
    self.assertAlmostEqual(sim_ab, expected, places=6)
    self.assertAlmostEqual(sim_ab, sim_ba, places=6)
    self.assertEqual(
        clustering_evals.compute_cluster_set_similarity(
            [], ["A"], client=client
        ),
        0.0,
    )


class FilterMatchedQuotesTest(unittest.TestCase):

  def test_intersects_valid_quotes_across_runs_without_mutating_inputs(
      self,
  ) -> None:
    run_1 = pd.DataFrame([
        {"participant_id": "p1", "topic": "T1", "quote": "q1", "opinion": "A"},
        {
            "participant_id": "p2",
            "topic": "T1",
            "quote": "q2",
            "opinion": "Other",
        },
        {"participant_id": "p3", "topic": "T1", "quote": "q3", "opinion": "B"},
        {"participant_id": "p4", "topic": "T1", "quote": "q4", "opinion": "B"},
    ])
    run_2 = pd.DataFrame([
        {"participant_id": "p1", "topic": "T1", "quote": "q1", "opinion": "X"},
        {"participant_id": "p2", "topic": "T1", "quote": "q2", "opinion": "Y"},
        {"participant_id": "p3", "topic": "T1", "quote": "q3", "opinion": "Z"},
    ])
    run_1_orig = run_1.copy()
    run_2_orig = run_2.copy()

    matched_excl = clustering_evals.filter_matched_quotes(
        {"r1": run_1, "r2": run_2}, exclude_other=True
    )
    matched_incl = clustering_evals.filter_matched_quotes(
        {"r1": run_1, "r2": run_2}, exclude_other=False
    )

    pd.testing.assert_frame_equal(run_1, run_1_orig)
    pd.testing.assert_frame_equal(run_2, run_2_orig)
    self.assertEqual(matched_excl["r1"]["quote"].tolist(), ["q1", "q3"])
    self.assertEqual(matched_excl["r2"]["quote"].tolist(), ["q1", "q3"])
    self.assertEqual(matched_incl["r1"]["quote"].tolist(), ["q1", "q2", "q3"])
    self.assertEqual(matched_incl["r2"]["quote"].tolist(), ["q1", "q2", "q3"])

  def test_empty_and_missing_column_validation(self) -> None:
    self.assertEqual(clustering_evals.filter_matched_quotes({}), {})
    with self.assertRaises(ValueError):
      clustering_evals.filter_matched_quotes(
          {"r1": pd.DataFrame([{"quote": "q1", "opinion": "A"}])},
          key_cols=(),
      )
    with self.assertRaisesRegex(ValueError, "missing required column"):
      clustering_evals.filter_matched_quotes(
          {"r1": pd.DataFrame([{"quote": "q1", "opinion": "A"}])}
      )


class RunClusteringEvalFromCsvTest(unittest.TestCase):

  def test_runs_from_csv_writes_summary_metrics_and_json(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      tmp_path = pathlib.Path(tmpdir)
      input_csv = tmp_path / "categorized.csv"
      output_dir = tmp_path / "eval_out"
      # Include a literal "None" opinion to verify keep_default_na=False.
      pd.DataFrame([
          {"topic": "T1", "opinion": "None", "quote": "q1"},
          {"topic": "T1", "opinion": "Op B", "quote": "q2"},
          {"topic": "T1", "opinion": "Other", "quote": "q3"},
      ]).to_csv(input_csv, index=False)

      args = clustering_evals.build_arg_parser().parse_args([
          "--input_csv",
          str(input_csv),
          "--output_dir",
          str(output_dir),
          "--group_by_col",
          "topic",
          "--method",
          "centroid",
          "--exclude_other",
      ])
      config = clustering_evals.config_from_args(args)
      self.assertTrue(config.exclude_other)

      default_args = clustering_evals.build_arg_parser().parse_args([
          "--input_csv",
          str(input_csv),
          "--output_dir",
          str(output_dir),
      ])
      self.assertFalse(
          clustering_evals.config_from_args(default_args).exclude_other
      )
      client = embeddings_lib.FakeEmbeddingsClient({
          "q1": [1.0, 0.0],
          "q2": [0.0, 1.0],
          "q3": [1.0, 1.0],
      })

      result = clustering_evals.run_clustering_eval_from_csv(
          input_csv, output_dir, client=client, config=config
      )

      self.assertAlmostEqual(result.sample_mean_silhouette, 1.0, places=6)
      self.assertEqual(result.excluded_other_count, 1)

      summary_df = pd.read_csv(output_dir / "summary_metrics.csv")
      self.assertEqual(list(summary_df.columns), ["mean_score", "count"])
      self.assertAlmostEqual(summary_df.loc[0, "mean_score"], 1.0, places=6)
      self.assertEqual(int(summary_df.loc[0, "count"]), 2)

      metrics_df = pd.read_csv(
          output_dir / "metrics.csv", keep_default_na=False, na_values=[""]
      )
      self.assertEqual(
          list(metrics_df.columns),
          ["group", "cluster", "count", "silhouette", "cohesion", "separation"],
      )
      self.assertCountEqual(metrics_df["cluster"].tolist(), ["None", "Op B"])

      summary_json = json.loads(
          (output_dir / "clustering_summary.json").read_text()
      )
      self.assertEqual(summary_json["method"], "centroid")
      self.assertAlmostEqual(
          summary_json["sample_mean_silhouette"], 1.0, places=6
      )
      self.assertAlmostEqual(
          summary_json["cluster_mean_silhouette"], 1.0, places=6
      )
      self.assertEqual(summary_json["num_clusters"], 2)
      self.assertEqual(summary_json["num_samples"], 2)
      self.assertEqual(summary_json["excluded_other_count"], 1)

  @mock.patch.object(clustering_evals, "run_clustering_eval_from_csv")
  @mock.patch.object(embeddings_lib, "GenaiEmbeddingsClient")
  def test_main_allows_vertexai_adc_without_api_key(
      self, mock_client_cls: mock.MagicMock, mock_run_eval: mock.MagicMock
  ) -> None:
    """Checks main() runs without GEMINI_API_KEY when Vertex AI is enabled."""
    argv = [
        "--input_csv",
        "in.csv",
        "--output_dir",
        "out_dir",
    ]
    with mock.patch.dict(
        os.environ, {"GOOGLE_GENAI_USE_VERTEXAI": "true"}, clear=True
    ):
      clustering_evals.main(argv)

    mock_client_cls.assert_called_once_with(
        api_key=None,
        model_name=embeddings_lib.DEFAULT_EMBEDDING_MODEL,
        cache_path=None,
        max_concurrent_calls=embeddings_lib.DEFAULT_MAX_CONCURRENT_CALLS,
    )
    mock_run_eval.assert_called_once()

    mock_client_cls.reset_mock()
    mock_run_eval.reset_mock()
    with mock.patch.dict(os.environ, {}, clear=True):
      with self.assertRaisesRegex(ValueError, "API key is required"):
        clustering_evals.main(argv)
    mock_client_cls.assert_not_called()
    mock_run_eval.assert_not_called()


if __name__ == "__main__":
  unittest.main()
