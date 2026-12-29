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

"""Semantic clustering silhouette evaluations for categorization outputs."""

import argparse
import collections
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import enum
import json
import logging
import math
import os
import pathlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn import metrics as sklearn_metrics

from src.evals import embeddings_lib
from src.models import genai_model

_OTHER_CLUSTER_LABEL = "other"
_PER_CLUSTER_COLUMNS: tuple[str, ...] = (
    "group",
    "cluster",
    "count",
    "silhouette",
    "cohesion",
    "separation",
)


class SilhouetteMethod(str, enum.Enum):
  """Supported semantic silhouette scoring formulations.

  Attributes:
    CENTROID: Simplified (centroid-based) silhouette comparing each item's
      cosine distance to its assigned cluster centroid against the nearest
      competing cluster centroid (Hruschka et al., 2006, "Evolving clusters in
      gene-expression data"; Vendramin et al., 2010).
    LABEL: Experimental label-anchored variant comparing each item's cosine
      distance against the embedded cluster label texts rather than empirical
      cluster centroids.
    PAIRWISE: Standard pairwise silhouette coefficient comparing mean
      intra-cluster distance against nearest-cluster mean distance (Rousseeuw,
      1987, "Silhouettes: a graphical aid to the interpretation and validation
      of cluster analysis").
  """

  CENTROID = "centroid"
  LABEL = "label"
  PAIRWISE = "pairwise"


@dataclasses.dataclass(frozen=True, slots=True)
class _GroupSamples:
  """Cleaned `(text, cluster)` rows and sorted cluster labels for one group."""

  group_key: str | None
  rows: list[tuple[str, str]]
  unique_clusters: list[str]


@dataclasses.dataclass(frozen=True, slots=True)
class SilhouetteConfig:
  """Immutable configuration for semantic clustering silhouette evaluation.

  Attributes:
    text_col: Column containing the text items (e.g., quotes) to embed.
    cluster_col: Column containing assigned cluster labels (e.g., opinions or
      topics).
    method: Silhouette scoring method (`CENTROID`, `LABEL`, or `PAIRWISE`).
    group_by_col: Optional parent grouping column (e.g., `"topic"`) so each
      cluster is evaluated only against competing clusters within the same
      parent group.
    exclude_other: Whether to exclude rows whose stripped, lowercased cluster
      label equals `"other"`. Defaults to `False` (includes `"Other"`).
  """

  text_col: str = "quote"
  cluster_col: str = "opinion"
  method: SilhouetteMethod = SilhouetteMethod.CENTROID
  group_by_col: str | None = None
  exclude_other: bool = False

  def __post_init__(self) -> None:
    if not self.text_col or not self.text_col.strip():
      raise ValueError("text_col must be a non-empty string.")
    if not self.cluster_col or not self.cluster_col.strip():
      raise ValueError("cluster_col must be a non-empty string.")
    if self.group_by_col is not None and not self.group_by_col.strip():
      raise ValueError("group_by_col must be None or a non-empty string.")
    if not isinstance(self.method, SilhouetteMethod):
      object.__setattr__(self, "method", SilhouetteMethod(self.method))


@dataclasses.dataclass(frozen=True, slots=True)
class ClusterScore:
  """Per-cluster silhouette, cohesion, and separation statistics."""

  cluster: str
  group: str | None
  count: int
  silhouette: float
  cohesion: float
  separation: float


@dataclasses.dataclass(frozen=True, slots=True)
class SilhouetteEvalResult:
  """Aggregated and per-cluster results of a silhouette evaluation run.

  Attributes:
    method: Silhouette formulation used for scoring.
    sample_mean_silhouette: Micro-average (sample-weighted) silhouette across
      all valid evaluated samples (standard Rousseeuw definition).
    cluster_mean_silhouette: Macro-average silhouette across all valid evaluated
      clusters.
    mean_cohesion: Micro-average cohesion distance across all valid samples.
    mean_separation: Micro-average separation distance across all valid samples.
    num_clusters: Number of evaluated clusters across valid groups.
    num_samples: Number of evaluated samples across valid groups.
    excluded_other_count: Count of non-blank rows excluded because their cluster
      label matched `"other"` (case-insensitive) when `exclude_other=True`.
    per_cluster: Ordered tuple of per-cluster score records.
  """

  method: SilhouetteMethod
  sample_mean_silhouette: float
  cluster_mean_silhouette: float
  mean_cohesion: float
  mean_separation: float
  num_clusters: int
  num_samples: int
  excluded_other_count: int
  per_cluster: tuple[ClusterScore, ...]

  def to_summary_dict(self) -> dict[str, Any]:
    """Returns a JSON-serializable summary dictionary of aggregate metrics."""
    return {
        "method": self.method.value,
        "sample_mean_silhouette": self.sample_mean_silhouette,
        "cluster_mean_silhouette": self.cluster_mean_silhouette,
        "mean_cohesion": self.mean_cohesion,
        "mean_separation": self.mean_separation,
        "num_clusters": self.num_clusters,
        "num_samples": self.num_samples,
        "excluded_other_count": self.excluded_other_count,
    }

  def to_per_cluster_dataframe(self) -> pd.DataFrame:
    """Returns a DataFrame of per-cluster silhouette, cohesion, separation."""
    if not self.per_cluster:
      return pd.DataFrame(columns=list(_PER_CLUSTER_COLUMNS))
    rows = [
        {
            "group": score.group,
            "cluster": score.cluster,
            "count": score.count,
            "silhouette": score.silhouette,
            "cohesion": score.cohesion,
            "separation": score.separation,
        }
        for score in self.per_cluster
    ]
    return pd.DataFrame(rows, columns=list(_PER_CLUSTER_COLUMNS))


def _clean_cell(value: Any) -> str | None:
  """Converts a DataFrame cell to a stripped string, or None if missing."""
  if pd.isna(value):
    return None
  text = str(value).strip()
  return text if text else None


def _empty_result(
    method: SilhouetteMethod, excluded_other_count: int
) -> SilhouetteEvalResult:
  """Returns a NaN-valued result when fewer than two valid clusters exist."""
  return SilhouetteEvalResult(
      method=method,
      sample_mean_silhouette=math.nan,
      cluster_mean_silhouette=math.nan,
      mean_cohesion=math.nan,
      mean_separation=math.nan,
      num_clusters=0,
      num_samples=0,
      excluded_other_count=excluded_other_count,
      per_cluster=(),
  )


def _score_center_based(
    x_unit: np.ndarray,
    label_indices: np.ndarray,
    centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Computes per-sample silhouette, cohesion, and separation vs. centers."""
  similarity_matrix = np.clip(x_unit @ centers.T, -1.0, 1.0)
  distance_matrix = 1.0 - similarity_matrix
  row_indices = np.arange(x_unit.shape[0])
  cohesion = distance_matrix[row_indices, label_indices]

  other_distances = distance_matrix.copy()
  other_distances[row_indices, label_indices] = np.inf
  separation = other_distances.min(axis=1)

  denom = np.maximum(cohesion, separation)
  silhouette = np.zeros_like(cohesion)
  np.divide(separation - cohesion, denom, out=silhouette, where=denom > 0.0)
  return silhouette, cohesion, separation


def _score_pairwise(
    x_unit: np.ndarray,
    label_indices: np.ndarray,
    num_clusters: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Computes pairwise cosine silhouette, cohesion, and separation."""
  num_samples = x_unit.shape[0]
  similarity_matrix = np.clip(x_unit @ x_unit.T, -1.0, 1.0)
  pairwise_distances = 1.0 - similarity_matrix
  np.fill_diagonal(pairwise_distances, 0.0)

  cohesion = np.zeros(num_samples, dtype=np.float64)
  mean_dist_to_cluster = np.empty((num_samples, num_clusters), dtype=np.float64)
  for cluster_idx in range(num_clusters):
    mask = label_indices == cluster_idx
    cluster_size = int(mask.sum())
    if cluster_size > 1:
      cohesion[mask] = pairwise_distances[np.ix_(mask, mask)].sum(axis=1) / (
          cluster_size - 1
      )
    mean_dist_to_cluster[:, cluster_idx] = pairwise_distances[:, mask].mean(
        axis=1
    )

  row_indices = np.arange(num_samples)
  mean_dist_to_cluster[row_indices, label_indices] = np.inf
  separation = mean_dist_to_cluster.min(axis=1)

  if num_clusters < num_samples:
    silhouette = np.asarray(
        sklearn_metrics.silhouette_samples(
            x_unit, label_indices, metric="cosine"
        ),
        dtype=np.float64,
    )
  else:
    # Every cluster is a singleton; Rousseeuw defines singleton silhouette as 0.
    silhouette = np.zeros(num_samples, dtype=np.float64)

  return silhouette, cohesion, separation


def evaluate_clustering(
    df: pd.DataFrame,
    *,
    client: embeddings_lib.EmbeddingsClient,
    config: SilhouetteConfig,
) -> SilhouetteEvalResult:
  """Evaluates semantic clustering quality via cosine silhouette scores.

  Does not mutate `df`. Blank/NaN text, cluster, or group rows are dropped.
  When `config.group_by_col` is set, silhouette scores are evaluated within each
  parent group independently so clusters only compete against sibling clusters.
  Groups with fewer than two distinct clusters are skipped gracefully.

  Args:
    df: Input DataFrame containing texts, cluster labels, and optional groups.
    client: Embeddings client used to embed unique texts and cluster labels.
    config: Immutable evaluation configuration.

  Returns:
    A `SilhouetteEvalResult` with micro-averaged, macro-averaged, and
    per-cluster metrics.

  Raises:
    ValueError: If any configured column is missing from `df`.
  """
  cols = [config.text_col, config.cluster_col]
  if config.group_by_col is not None:
    cols.append(config.group_by_col)
  missing_cols = [col for col in cols if col not in df.columns]
  if missing_cols:
    raise ValueError(f"Missing required column(s): {missing_cols}.")

  rows_by_group = collections.defaultdict(list)
  excluded_other_count = 0

  for text_raw, cluster_raw, *group_raw in df[cols].itertuples(
      index=False, name=None
  ):
    text = _clean_cell(text_raw)
    cluster = _clean_cell(cluster_raw)
    group = _clean_cell(group_raw[0]) if group_raw else None
    if text is None or cluster is None or (group_raw and group is None):
      continue
    if config.exclude_other and cluster.lower() == _OTHER_CLUSTER_LABEL:
      excluded_other_count += 1
      continue
    rows_by_group[group].append((text, cluster))

  ordered_group_keys = (
      [None]
      if config.group_by_col is None
      else sorted(k for k in rows_by_group if k is not None)
  )

  valid_groups = []
  for group_key in ordered_group_keys:
    group_rows = rows_by_group.get(group_key, [])
    unique_clusters = sorted({cluster for _, cluster in group_rows})
    if len(unique_clusters) < 2:
      if group_rows:
        logging.warning(
            "Skipping group %r with fewer than 2 clusters (%d).",
            group_key,
            len(unique_clusters),
        )
      continue
    valid_groups.append(
        _GroupSamples(
            group_key=group_key,
            rows=group_rows,
            unique_clusters=unique_clusters,
        )
    )

  if not valid_groups:
    return _empty_result(config.method, excluded_other_count)

  # Collect all unique strings to embed in a single client call.
  seen_texts = {}
  for group in valid_groups:
    for text, _ in group.rows:
      seen_texts[text] = None
    if config.method == SilhouetteMethod.LABEL:
      for cluster_label in group.unique_clusters:
        seen_texts[cluster_label] = None

  raw_embeddings = client.embed_texts(list(seen_texts.keys()))
  unit_by_text = {
      text: embeddings_lib.l2_normalize(vec).astype(np.float64)
      for text, vec in raw_embeddings.items()
  }

  per_cluster_scores = []
  all_sample_silhouettes = []
  all_sample_cohesions = []
  all_sample_separations = []

  for group in valid_groups:
    x_unit = np.vstack([unit_by_text[text] for text, _ in group.rows])
    cluster_to_idx = {
        cluster_name: idx
        for idx, cluster_name in enumerate(group.unique_clusters)
    }
    label_indices = np.array(
        [cluster_to_idx[cluster] for _, cluster in group.rows], dtype=np.int64
    )

    if config.method == SilhouetteMethod.CENTROID:
      centroids = [
          embeddings_lib.l2_normalize(
              x_unit[label_indices == idx].mean(axis=0)
          ).astype(np.float64)
          for idx in range(len(group.unique_clusters))
      ]
      silhouettes, cohesions, separations = _score_center_based(
          x_unit, label_indices, np.vstack(centroids)
      )
    elif config.method == SilhouetteMethod.LABEL:
      label_centers = np.vstack(
          [unit_by_text[cluster_name] for cluster_name in group.unique_clusters]
      )
      silhouettes, cohesions, separations = _score_center_based(
          x_unit, label_indices, label_centers
      )
    else:
      silhouettes, cohesions, separations = _score_pairwise(
          x_unit, label_indices, len(group.unique_clusters)
      )

    all_sample_silhouettes.append(silhouettes)
    all_sample_cohesions.append(cohesions)
    all_sample_separations.append(separations)

    for idx, cluster_name in enumerate(group.unique_clusters):
      mask = label_indices == idx
      per_cluster_scores.append(
          ClusterScore(
              cluster=cluster_name,
              group=group.group_key,
              count=int(mask.sum()),
              silhouette=float(silhouettes[mask].mean()),
              cohesion=float(cohesions[mask].mean()),
              separation=float(separations[mask].mean()),
          )
      )

  concat_silhouettes = np.concatenate(all_sample_silhouettes)
  concat_cohesions = np.concatenate(all_sample_cohesions)
  concat_separations = np.concatenate(all_sample_separations)

  return SilhouetteEvalResult(
      method=config.method,
      sample_mean_silhouette=float(concat_silhouettes.mean()),
      cluster_mean_silhouette=float(
          np.mean([score.silhouette for score in per_cluster_scores])
      ),
      mean_cohesion=float(concat_cohesions.mean()),
      mean_separation=float(concat_separations.mean()),
      num_clusters=len(per_cluster_scores),
      num_samples=concat_silhouettes.size,
      excluded_other_count=excluded_other_count,
      per_cluster=tuple(per_cluster_scores),
  )


def compute_cluster_set_similarity(
    set_a: Sequence[str],
    set_b: Sequence[str],
    *,
    client: embeddings_lib.EmbeddingsClient,
) -> float:
  """Computes bidirectional macro-average nearest-neighbor cosine similarity.

  Measures semantic overlap between two sets of cluster labels (e.g., comparing
  discovered topics or opinions across runs). Returns 0.0 if either set has no
  non-empty labels.

  Args:
    set_a: First sequence of cluster label strings.
    set_b: Second sequence of cluster label strings.
    client: Embeddings client used to embed unique labels in a single call.

  Returns:
    Symmetric bidirectional mean nearest-neighbor cosine similarity in
    [-1.0, 1.0], or 0.0 when either set is empty.
  """
  clean_a = list(
      dict.fromkeys(
          item.strip()
          for item in set_a
          if isinstance(item, str) and item.strip()
      )
  )
  clean_b = list(
      dict.fromkeys(
          item.strip()
          for item in set_b
          if isinstance(item, str) and item.strip()
      )
  )
  if not clean_a or not clean_b:
    return 0.0

  unique_labels = list(dict.fromkeys(clean_a + clean_b))
  raw_embeddings = client.embed_texts(unique_labels)
  unit_by_label = {
      label: embeddings_lib.l2_normalize(vec).astype(np.float64)
      for label, vec in raw_embeddings.items()
  }

  mat_a = np.vstack([unit_by_label[label] for label in clean_a])
  mat_b = np.vstack([unit_by_label[label] for label in clean_b])
  sim_matrix = np.clip(mat_a @ mat_b.T, -1.0, 1.0)
  sim_a_to_b = float(sim_matrix.max(axis=1).mean())
  sim_b_to_a = float(sim_matrix.max(axis=0).mean())
  return 0.5 * (sim_a_to_b + sim_b_to_a)


def filter_matched_quotes(
    run_frames: Mapping[str, pd.DataFrame],
    *,
    key_cols: Sequence[str] = ("participant_id", "topic", "quote"),
    cluster_col: str = "opinion",
    exclude_other: bool = False,
) -> dict[str, pd.DataFrame]:
  """Filters multiple run DataFrames to their shared set of valid quotes.

  Enables apples-to-apples clustering comparisons across runs by retaining only
  rows whose normalized `key_cols` tuple appears as a valid row in every run.
  Input DataFrames are never mutated.

  Args:
    run_frames: Mapping from run name to categorization DataFrame.
    key_cols: Columns defining quote identity across runs.
    cluster_col: Cluster label column checked for non-empty values (and optional
      `"other"` exclusion).
    exclude_other: Whether to exclude rows whose cluster label matches `"other"`
      (case-insensitive) before computing the intersection.

  Returns:
    Mapping from run name to a filtered copy of its DataFrame with reset index.

  Raises:
    ValueError: If `key_cols` is empty or any run DataFrame lacks required
      columns.
  """
  if not key_cols:
    raise ValueError("key_cols must be non-empty.")
  if not run_frames:
    return {}

  key_col_list = list(key_cols)
  required_cols = list(dict.fromkeys([*key_col_list, cluster_col]))

  valid_rows_by_run: dict[str, tuple[list[int], list[tuple[str, ...]]]] = {}
  key_sets: list[set[tuple[str, ...]]] = []

  for run_name, df in run_frames.items():
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
      raise ValueError(
          f"Run {run_name!r} is missing required column(s): {missing_cols}."
      )

    kept_positions: list[int] = []
    kept_keys: list[tuple[str, ...]] = []
    run_key_set: set[tuple[str, ...]] = set()

    # Extract key columns and cluster column in one positional pass.
    cluster_pos = len(key_col_list)
    selected_cols = [*key_col_list, cluster_col]
    for row_idx, row in enumerate(
        df[selected_cols].itertuples(index=False, name=None)
    ):
      cluster_val = _clean_cell(row[cluster_pos])
      if cluster_val is None:
        continue
      if exclude_other and cluster_val.lower() == _OTHER_CLUSTER_LABEL:
        continue
      cleaned_key = tuple(_clean_cell(val) for val in row[:cluster_pos])
      if any(part is None for part in cleaned_key):
        continue
      typed_key = tuple(part for part in cleaned_key if part is not None)
      kept_positions.append(row_idx)
      kept_keys.append(typed_key)
      run_key_set.add(typed_key)

    valid_rows_by_run[run_name] = (kept_positions, kept_keys)
    key_sets.append(run_key_set)

  common_keys = set.intersection(*key_sets)
  matched_frames: dict[str, pd.DataFrame] = {}
  for run_name, df in run_frames.items():
    kept_positions, kept_keys = valid_rows_by_run[run_name]
    matched_positions = [
        pos for pos, key in zip(kept_positions, kept_keys) if key in common_keys
    ]
    matched_frames[run_name] = (
        df.iloc[matched_positions].copy().reset_index(drop=True)
    )
  return matched_frames


def write_clustering_eval_outputs(
    result: SilhouetteEvalResult,
    output_dir: str | pathlib.Path,
) -> None:
  """Writes summary_metrics.csv, metrics.csv, and clustering_summary.json."""
  output_path = pathlib.Path(output_dir)
  output_path.mkdir(parents=True, exist_ok=True)

  summary_df = pd.DataFrame([{
      "mean_score": result.sample_mean_silhouette,
      "count": result.num_samples,
  }])
  summary_df.to_csv(output_path / "summary_metrics.csv", index=False)

  per_cluster_df = result.to_per_cluster_dataframe()
  per_cluster_df.to_csv(output_path / "metrics.csv", index=False)

  summary_json_path = output_path / "clustering_summary.json"
  summary_json_path.write_text(
      json.dumps(result.to_summary_dict(), indent=2) + "\n"
  )


def run_clustering_eval_from_csv(
    input_csv: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    *,
    client: embeddings_lib.EmbeddingsClient,
    config: SilhouetteConfig,
) -> SilhouetteEvalResult:
  """Loads a categorization CSV, computes silhouette metrics, writes outputs."""
  df = pd.read_csv(input_csv, keep_default_na=False, na_values=[""])
  result = evaluate_clustering(df, client=client, config=config)
  write_clustering_eval_outputs(result, output_dir)
  logging.info(
      "Clustering silhouette (%s) completed: sample_mean=%.4f,"
      " cluster_mean=%.4f, samples=%d, clusters=%d, excluded_other=%d.",
      result.method.value,
      result.sample_mean_silhouette,
      result.cluster_mean_silhouette,
      result.num_samples,
      result.num_clusters,
      result.excluded_other_count,
  )
  return result


def build_arg_parser() -> argparse.ArgumentParser:
  """Constructs the command-line argument parser for clustering evaluations."""
  parser = argparse.ArgumentParser(
      description="Compute semantic clustering silhouette evaluations."
  )
  parser.add_argument(
      "--input_csv",
      required=True,
      help="Path to the input categorization CSV file.",
  )
  parser.add_argument(
      "--output_dir",
      required=True,
      help="Directory where summary and per-cluster metric files are written.",
  )
  parser.add_argument(
      "--text_col",
      default="quote",
      help="Name of the column containing text items to embed.",
  )
  parser.add_argument(
      "--cluster_col",
      default="opinion",
      help="Name of the column containing cluster labels.",
  )
  parser.add_argument(
      "--group_by_col",
      default=None,
      help="Optional parent grouping column (e.g., 'topic').",
  )
  parser.add_argument(
      "--method",
      default=SilhouetteMethod.CENTROID.value,
      choices=[method.value for method in SilhouetteMethod],
      help="Silhouette computation method.",
  )
  parser.add_argument(
      "--exclude_other",
      action="store_true",
      help="Exclude rows labeled 'Other' (case-insensitive) from scoring.",
  )
  parser.add_argument(
      "--embedding_model_name",
      default=embeddings_lib.DEFAULT_EMBEDDING_MODEL,
      help="Google GenAI embedding model name.",
  )
  parser.add_argument(
      "--embedding_cache_path",
      default=None,
      help="Optional SQLite database path for persistent embedding caching.",
  )
  parser.add_argument(
      "--max_concurrent_calls",
      type=int,
      default=embeddings_lib.DEFAULT_MAX_CONCURRENT_CALLS,
      help="Maximum concurrent single-text embedding API requests.",
  )
  parser.add_argument(
      "--gemini_api_key",
      default=None,
      help=(
          "Google GenAI API key. Falls back to GEMINI_API_KEY env var. Omit"
          " when using Vertex AI with ADC (GOOGLE_GENAI_USE_VERTEXAI=true)."
      ),
  )
  return parser


def config_from_args(args: argparse.Namespace) -> SilhouetteConfig:
  """Builds a `SilhouetteConfig` from parsed CLI arguments."""
  return SilhouetteConfig(
      text_col=args.text_col,
      cluster_col=args.cluster_col,
      method=SilhouetteMethod(args.method),
      group_by_col=args.group_by_col,
      exclude_other=args.exclude_other,
  )


def main(argv: Sequence[str] | None = None) -> None:
  """CLI entry point for standalone clustering silhouette evaluations."""
  logging.basicConfig(
      level=logging.INFO,
      format="%(asctime)s - %(levelname)s - %(message)s",
  )
  args = build_arg_parser().parse_args(argv)
  config = config_from_args(args)
  api_key = args.gemini_api_key or os.environ.get("GEMINI_API_KEY")
  if not api_key and not genai_model.is_vertexai_enabled():
    raise ValueError(
        "API key is required unless Vertex AI ADC is enabled. Provide"
        " --gemini_api_key, set GEMINI_API_KEY, or set"
        " GOOGLE_GENAI_USE_VERTEXAI=true."
    )
  with embeddings_lib.GenaiEmbeddingsClient(
      api_key=api_key,
      model_name=args.embedding_model_name,
      cache_path=args.embedding_cache_path,
      max_concurrent_calls=args.max_concurrent_calls,
  ) as client:
    run_clustering_eval_from_csv(
        args.input_csv,
        args.output_dir,
        client=client,
        config=config,
    )


if __name__ == "__main__":
  main()
