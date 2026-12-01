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

"""Uploads local files for the File Agent and adds them to the pipeline config.

Each file is uploaded to `<gcs_folder_path>sources/<file name>`, overwriting an
earlier upload of the same name. The pipeline config is created or updated:
`gcs_folder_path` is set, and every uploaded file gets a `file_sources` entry
with an empty `description` and `source_url` for the user to fill in. Entries
that already exist keep their description and source URL, so re-running the
script with a new version of a file only replaces the file. Files are never
deleted from GCS; removing a file from the pipeline means removing its config
entry.

The bucket must already exist, and the caller needs Application Default
Credentials with write access to it (`gcloud auth application-default login`).

Example usage:
python3 -m src.insights.prepare_file_sources \
  --files budget.pdf service_requests.csv \
  --gcs_folder_path gs://<bucket>/<project>/ \
  --config <config.json>
"""

import argparse
import json
import logging
import os

from google.cloud import storage

GCS_PREFIX = "gs://"

# Folder under `gcs_folder_path` that holds the uploaded files. With
# `--gcs_folder_path gs://city-bucket/springfield/`, `budget.pdf` is uploaded to
# `gs://city-bucket/springfield/sources/budget.pdf`.
SOURCES_DIR = "sources"


def parse_gcs_folder_path(gcs_folder_path: str) -> tuple[str, str]:
  """Splits a GCS folder path into its bucket and object path.

  Args:
    gcs_folder_path: A folder path of the form `gs://<bucket>/<path>/`.

  Returns:
    A tuple of `(bucket, path)`, where `path` ends with "/" or is empty.

  Raises:
    ValueError: If `gcs_folder_path` is not a `gs://` folder path.
  """
  if not gcs_folder_path.startswith(GCS_PREFIX) or not gcs_folder_path.endswith(
      "/"
  ):
    raise ValueError(
        f"--gcs_folder_path must look like {GCS_PREFIX}<bucket>/<path>/,"
        f" got {gcs_folder_path}"
    )
  bucket, _, path = gcs_folder_path.removeprefix(GCS_PREFIX).partition("/")
  return bucket, path


def validate_files(paths: list[str]) -> None:
  """Validates the local files before anything is uploaded.

  Args:
    paths: Local paths of the files to upload.

  Raises:
    ValueError: If two files share a name, since they would land on the same
      sandbox path.
    FileNotFoundError: If a file does not exist.
  """
  seen = {}
  for path in paths:
    name = os.path.basename(path)
    if name in seen:
      raise ValueError(
          f"{seen[name]} and {path} have the same file name {name}."
      )
    seen[name] = path
    if not os.path.isfile(path):
      raise FileNotFoundError(path)


def upload_files(
    client: storage.Client, gcs_folder_path: str, paths: list[str]
) -> None:
  """Uploads files to the sources folder under the GCS folder path.

  Args:
    client: The Cloud Storage client.
    gcs_folder_path: The pipeline's GCS folder path, `gs://<bucket>/<path>/`.
    paths: Local paths of the files to upload.
  """
  bucket_name, path = parse_gcs_folder_path(gcs_folder_path)
  bucket = client.bucket(bucket_name)
  for local_path in paths:
    blob = bucket.blob(f"{path}{SOURCES_DIR}/{os.path.basename(local_path)}")
    blob.upload_from_filename(local_path)
    logging.info(
        "Uploaded %s to %s%s/%s",
        local_path,
        GCS_PREFIX,
        bucket_name,
        blob.name,
    )


def update_config(
    config_data: dict, gcs_folder_path: str, file_names: list[str]
) -> dict:
  """Adds the GCS folder path and the uploaded files to a pipeline config.

  Args:
    config_data: The current config JSON, or an empty dict for a new config.
    gcs_folder_path: The pipeline's GCS folder path.
    file_names: Names of the uploaded files.

  Returns:
    `config_data` updated in place. Existing `file_sources` entries are kept
    as they are; new files get an empty `description` and `source_url`.

  Raises:
    ValueError: If the config already uses a different `gcs_folder_path`,
      whose files would not be found under the new one.
  """
  if (
      "gcs_folder_path" in config_data
      and config_data["gcs_folder_path"] != gcs_folder_path
  ):
    raise ValueError(
        "The config already uses gcs_folder_path"
        f" {config_data['gcs_folder_path']}. Upload every file to the new"
        " folder and change gcs_folder_path in the config by hand."
    )
  config_data["gcs_folder_path"] = gcs_folder_path
  file_sources = config_data.setdefault("file_sources", {})
  for name in file_names:
    if name not in file_sources:
      file_sources[name] = {"description": "", "source_url": ""}
  return config_data


def main(args: argparse.Namespace) -> None:
  """Uploads the files and writes the updated config."""
  logging.basicConfig(
      level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
  )
  validate_files(args.files)
  config_data = {}
  if os.path.exists(args.config):
    with open(args.config, "r", encoding="utf-8") as f:
      config_data = json.load(f)
  file_names = []
  for path in args.files:
    file_names.append(os.path.basename(path))
  # Updated before uploading so a mismatched folder path fails without side effects.
  config_data = update_config(config_data, args.gcs_folder_path, file_names)
  config_dir = os.path.dirname(args.config)
  if config_dir:
    os.makedirs(config_dir, exist_ok=True)

  upload_files(storage.Client(), args.gcs_folder_path, args.files)
  with open(args.config, "w", encoding="utf-8") as f:
    json.dump(config_data, f, indent=2, ensure_ascii=False)
    f.write("\n")

  missing = []
  for name, entry in config_data["file_sources"].items():
    if not entry["description"] or not entry["source_url"]:
      missing.append(name)
  logging.info("Wrote %s.", args.config)
  if missing:
    logging.info(
        "Fill in description and source_url for: %s", ", ".join(missing)
    )


def get_args() -> argparse.Namespace:
  """Parses command-line arguments."""
  parser = argparse.ArgumentParser(
      description="Upload File Agent files and add them to the config."
  )
  parser.add_argument(
      "--files", nargs="+", required=True, help="Local files to upload."
  )
  parser.add_argument(
      "--gcs_folder_path",
      required=True,
      help=(
          f"GCS folder for the pipeline's files, {GCS_PREFIX}<bucket>/<path>/."
      ),
  )
  parser.add_argument(
      "--config",
      required=True,
      help="Pipeline config JSON to create or update.",
  )
  return parser.parse_args()


if __name__ == "__main__":
  main(get_args())
