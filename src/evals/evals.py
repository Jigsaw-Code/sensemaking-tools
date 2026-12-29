# Copyright 2024 Google LLC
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

"""Evaluate the quote_extraction task for correctness, conciseness, and relevance.

Uses pointwise evaluation (scores result) if there is one input CSV.
Pairwise evaluation (comparing two models) is currently not supported with the GenAI runner.

Example Command:
python3 -m src.evals.evals \
  --baseline_csv ~/input.csv \
  --output_dir output \
  --gemini_api_key YOUR_API_KEY
"""

import argparse
import asyncio
import dataclasses
import logging
import os
import pathlib
import sys

import pandas as pd
from src.evals import clustering_evals
from src.evals import embeddings_lib
from src.evals import eval_metrics
from src.evals import eval_runner
from src.models import genai_model

_AVAILABLE_METRICS = {
    "quote_extraction": eval_metrics.QUOTE_EXTRACTION_METRICS,
    "input_evals": eval_metrics.INPUT_EVAL_METRICS,
    "opinion_quality": eval_metrics.OPINION_QUALITY_METRICS,
    "proposition_opinion": eval_metrics.PROPOSITION_OPINION_METRICS,
    "proposition_topic": eval_metrics.PROPOSITION_TOPIC_METRICS,
    "opinion_categorization": eval_metrics.OPINION_CATEGORIZATION_METRICS,
    "other_opinion": eval_metrics.OTHER_OPINION_METRICS,
    "agreement_metric": eval_metrics.AGREEMENT_METRICS,
}

_CLUSTERING_METRICS: dict[str, clustering_evals.SilhouetteConfig] = {
    "topic_centroid_silhouette": clustering_evals.SilhouetteConfig(
        text_col="quote",
        cluster_col="topic",
        method=clustering_evals.SilhouetteMethod.CENTROID,
    ),
    "topic_label_silhouette": clustering_evals.SilhouetteConfig(
        text_col="quote",
        cluster_col="topic",
        method=clustering_evals.SilhouetteMethod.LABEL,
    ),
    "opinion_centroid_silhouette": clustering_evals.SilhouetteConfig(
        text_col="quote",
        cluster_col="opinion",
        group_by_col="topic",
        method=clustering_evals.SilhouetteMethod.CENTROID,
    ),
    "opinion_label_silhouette": clustering_evals.SilhouetteConfig(
        text_col="quote",
        cluster_col="opinion",
        group_by_col="topic",
        method=clustering_evals.SilhouetteMethod.LABEL,
    ),
}


def run_clustering_metric(
    baseline_data: pd.DataFrame,
    metric_name: str,
    output_dir: str | pathlib.Path,
    *,
    client: embeddings_lib.EmbeddingsClient,
    exclude_other: bool = False,
) -> clustering_evals.SilhouetteEvalResult:
  """Runs a registered clustering silhouette metric and writes eval outputs.

  Args:
    baseline_data: Categorization DataFrame to evaluate.
    metric_name: Registered metric name in `_CLUSTERING_METRICS`.
    output_dir: Output directory for `summary_metrics.csv`, `metrics.csv`, and
      `clustering_summary.json`.
    client: Embeddings client used to compute text and label embeddings.
    exclude_other: Whether to exclude rows whose cluster label is `'Other'`.

  Returns:
    The computed `SilhouetteEvalResult`.

  Raises:
    ValueError: If `metric_name` is not registered in `_CLUSTERING_METRICS`.
  """
  base_config = _CLUSTERING_METRICS.get(metric_name)
  if base_config is None:
    raise ValueError(
        f"Unknown clustering metric {metric_name!r}. Available clustering"
        f" metrics: {list(_CLUSTERING_METRICS.keys())}."
    )
  config = dataclasses.replace(base_config, exclude_other=exclude_other)
  result = clustering_evals.evaluate_clustering(
      baseline_data, client=client, config=config
  )
  clustering_evals.write_clustering_eval_outputs(result, output_dir)
  logging.info(
      "Clustering evaluation '%s' completed. Sample mean silhouette: %.4f,"
      " cluster mean silhouette: %.4f (samples=%d, clusters=%d,"
      " excluded_other=%d).",
      metric_name,
      result.sample_mean_silhouette,
      result.cluster_mean_silhouette,
      result.num_samples,
      result.num_clusters,
      result.excluded_other_count,
  )
  return result


async def main(args):
  logging.basicConfig(
      level=logging.INFO,
      format="%(asctime)s - %(levelname)s - %(message)s",
  )

  gemini_api_key = args.gemini_api_key or os.environ.get("GEMINI_API_KEY")
  if not gemini_api_key and not genai_model.is_vertexai_enabled():
    logging.error(
        "API key is required. Provide it via --gemini_api_key or GEMINI_API_KEY"
        " environment variable, or set GOOGLE_GENAI_USE_VERTEXAI=true to"
        " authenticate with Vertex AI and ADC."
    )
    return

  if args.metric_name in _CLUSTERING_METRICS:
    if args.candidate_csv is not None:
      logging.error(
          "Pairwise evaluation is not supported for clustering metrics."
      )
      return
    baseline_data = pd.read_csv(
        args.baseline_csv, keep_default_na=False, na_values=[""]
    )
    with embeddings_lib.GenaiEmbeddingsClient(
        api_key=gemini_api_key,
        model_name=args.embedding_model_name,
        cache_path=args.embedding_cache_path,
    ) as client:
      run_clustering_metric(
          baseline_data,
          args.metric_name,
          args.output_dir,
          client=client,
          exclude_other=args.exclude_other,
      )
    return

  selected_metric = _AVAILABLE_METRICS.get(args.metric_name)
  if not selected_metric:
    all_metrics = list(_AVAILABLE_METRICS.keys()) + list(
        _CLUSTERING_METRICS.keys()
    )
    raise ValueError(
        f"Unknown metric name: '{args.metric_name}'. Available metrics are:"
        f" {all_metrics}"
    )

  # Initialize GenaiModel
  model = genai_model.GenaiModel(
      model_name=args.model_name, gemini_api_key=gemini_api_key
  )

  baseline_data = pd.read_csv(args.baseline_csv)
  is_pairwise_comparison = args.candidate_csv is not None

  if is_pairwise_comparison:
    logging.error(
        "Pairwise evaluation is not yet supported with the GenAI runner."
    )
    return

  # Pointwise Evaluation
  metric = selected_metric.pointwise_metric
  if not metric:
    logging.error(f"No pointwise metric defined for {args.metric_name}")
    return

  eval_dataset = metric.get_evaluation_data(baseline_data)

  if eval_dataset.empty:
    logging.warning(
        f"Evaluation dataset for metric '{args.metric_name}' is empty. Nothing"
        " to evaluate."
    )
    return

  logging.info(
      f"Starting evaluation for metric '{args.metric_name}' with"
      f" {len(eval_dataset)} examples."
  )

  # Prepare evaluation jobs
  eval_jobs = []
  # Include original indices to map back results if needed, though EvalRunner preserves order/ids
  for idx, row in eval_dataset.iterrows():
    row_dict = row.to_dict()
    prompt = eval_runner.create_eval_prompt(
        metric_name=metric.name,
        criteria=metric.criteria,
        input_variables=metric.input_variables,
        rating_rubric=metric.rating_rubric,
        row_data=row_dict,
    )
    eval_jobs.append(
        {"prompt": prompt, "metadata": {"row_index": idx, **row_dict}}
    )

  runner = eval_runner.EvalRunner(model)
  results_df = await runner.process_evals_concurrently(
      eval_jobs, max_concurrent_calls=50  # Adjust concurrency as needed
  )

  if results_df.empty:
    logging.error("Evaluation failed. No results returned.")
    return

  # Calculate summary metrics (Mean score)
  # Ensure score is numeric
  results_df["score"] = pd.to_numeric(results_df["score"], errors="coerce")
  mean_score = results_df["score"].mean()
  summary_metrics = pd.DataFrame(
      [{"mean_score": mean_score, "count": results_df.shape[0]}]
  )

  logging.info(f"Evaluation completed. Mean Score: {mean_score:.2f}")

  os.makedirs(args.output_dir, exist_ok=True)

  summary_metrics.to_csv(
      os.path.join(args.output_dir, "summary_metrics.csv"),
      index=False,
  )

  # Save detailed metrics
  # Merge metadata back if needed, but results_df should contain what we need or we can join
  # EvalRunner results_df has 'score', 'explanation', 'metadata' (dict)

  # Flatten metadata if present
  if "metadata" in results_df.columns:
    metadata_df = pd.json_normalize(results_df["metadata"])
    # Avoid column name collisions
    metadata_df.columns = [
        f"input_{c}" if c in results_df.columns else c
        for c in metadata_df.columns
    ]
    detailed_results = pd.concat(
        [results_df.drop(columns=["metadata"]), metadata_df], axis=1
    )
  else:
    detailed_results = results_df

  detailed_results.to_csv(
      os.path.join(args.output_dir, "metrics.csv"), index=False
  )
  logging.info(f"Results saved to {args.output_dir}")


def get_args():
  parser = argparse.ArgumentParser(description="Run evals on a task.")
  parser.add_argument(
      "--baseline_csv",
      required=True,
      help=(
          "Path to the input CSV file. If candidate_csv is not included,this is"
          " used for pointwise evaluation."
      ),
  )
  parser.add_argument(
      "--candidate_csv",
      required=False,
      help=(
          "Path to the second input CSV file. This is used for pairwise"
          " comparison (Not Supported)"
      ),
  )
  parser.add_argument(
      "--output_dir",
      required=True,
      help="Path to save the output files to.",
  )
  parser.add_argument(
      "--project",
      required=False,  # Made optional as we might not need it for GenaiModel if using API Key
      help="Google Cloud Project ID (Deprecated for GenAI runner).",
  )
  parser.add_argument(
      "--location",
      default="global",
      help="Google Cloud Location (Deprecated for GenAI runner).",
  )
  parser.add_argument(
      "--model_name",
      default="gemini-3.5-flash",
      help="GenAI model name (e.g., gemini-3.5-flash).",
  )
  all_metrics = list(_AVAILABLE_METRICS.keys()) + list(
      _CLUSTERING_METRICS.keys()
  )
  parser.add_argument(
      "--metric_name",
      type=str,
      required=True,  # Enforce metric name
      help=f"Name of the evaluation metric to use. Available: {all_metrics}.",
  )
  parser.add_argument(
      "--gemini_api_key",
      type=str,
      help="Google GenAI API Key.",
  )
  parser.add_argument(
      "--embedding_model_name",
      type=str,
      default=embeddings_lib.DEFAULT_EMBEDDING_MODEL,
      help="Embedding model name used by clustering silhouette metrics.",
  )
  parser.add_argument(
      "--embedding_cache_path",
      type=str,
      default=None,
      help="Optional SQLite cache path for clustering metric embeddings.",
  )
  parser.add_argument(
      "--exclude_other",
      action="store_true",
      help="Exclude 'Other' clusters from clustering silhouette metrics.",
  )

  return parser.parse_args()


if __name__ == "__main__":
  asyncio.run(main(get_args()))
