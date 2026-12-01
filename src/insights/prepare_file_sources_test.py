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

"""Tests for prepare_file_sources."""

import argparse
import json
import os
import tempfile
import unittest
from unittest import mock

from src.insights import insights_prompts
from src.insights import prepare_file_sources

_FOLDER_PATH = "gs://city-bucket/springfield/"


def _write(path, content="data"):
  """Writes a small local file."""
  with open(path, "w", encoding="utf-8") as f:
    f.write(content)


class ParseGcsFolderPathTest(unittest.TestCase):

  def test_splits_bucket_and_path(self):
    self.assertEqual(
        prepare_file_sources.parse_gcs_folder_path(_FOLDER_PATH),
        ("city-bucket", "springfield/"),
    )

  def test_bucket_root_has_an_empty_path(self):
    self.assertEqual(
        prepare_file_sources.parse_gcs_folder_path("gs://city-bucket/"),
        ("city-bucket", ""),
    )

  def test_rejects_a_path_that_is_not_a_gcs_folder(self):
    for bad in ("city-bucket/springfield/", "gs://city-bucket/springfield"):
      with self.assertRaises(ValueError):
        prepare_file_sources.parse_gcs_folder_path(bad)


class ValidateFilesTest(unittest.TestCase):

  def test_rejects_two_files_with_the_same_name(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      first = os.path.join(tmp_dir, "a", "budget.pdf")
      second = os.path.join(tmp_dir, "b", "budget.pdf")
      os.makedirs(os.path.dirname(first))
      os.makedirs(os.path.dirname(second))
      _write(first)
      _write(second)
      with self.assertRaises(ValueError):
        prepare_file_sources.validate_files([first, second])

  def test_rejects_a_missing_file(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      with self.assertRaises(FileNotFoundError):
        prepare_file_sources.validate_files([os.path.join(tmp_dir, "x.csv")])


class UploadFilesTest(unittest.TestCase):

  def test_uploads_each_file_to_the_sources_folder(self):
    client = mock.MagicMock()
    bucket = client.bucket.return_value

    prepare_file_sources.upload_files(
        client, _FOLDER_PATH, ["/tmp/x/budget.pdf", "/tmp/y/requests.csv"]
    )

    client.bucket.assert_called_once_with("city-bucket")
    self.assertEqual(
        bucket.blob.call_args_list,
        [
            mock.call("springfield/sources/budget.pdf"),
            mock.call("springfield/sources/requests.csv"),
        ],
    )
    self.assertEqual(
        bucket.blob.return_value.upload_from_filename.call_args_list,
        [mock.call("/tmp/x/budget.pdf"), mock.call("/tmp/y/requests.csv")],
    )


class UpdateConfigTest(unittest.TestCase):

  def test_new_config_gets_the_folder_path_and_empty_entries(self):
    updated = prepare_file_sources.update_config(
        {}, _FOLDER_PATH, ["budget.pdf"]
    )

    self.assertEqual(
        updated,
        {
            "gcs_folder_path": _FOLDER_PATH,
            "file_sources": {
                "budget.pdf": {"description": "", "source_url": ""}
            },
        },
    )

  def test_existing_entries_and_other_sections_are_kept(self):
    current = {
        "gcs_folder_path": _FOLDER_PATH,
        "additional_context": "City of Springfield.",
        "file_sources": {
            "budget.pdf": {
                "description": "FY2027 budget.",
                "source_url": "https://example.com/budget.pdf",
            }
        },
    }

    updated = prepare_file_sources.update_config(
        current, _FOLDER_PATH, ["budget.pdf", "requests.csv"]
    )

    self.assertEqual(updated["additional_context"], "City of Springfield.")
    self.assertEqual(
        updated["file_sources"],
        {
            "budget.pdf": {
                "description": "FY2027 budget.",
                "source_url": "https://example.com/budget.pdf",
            },
            "requests.csv": {"description": "", "source_url": ""},
        },
    )

  def test_rejects_a_different_folder_path(self):
    with self.assertRaises(ValueError):
      prepare_file_sources.update_config(
          {"gcs_folder_path": "gs://other-bucket/"},
          _FOLDER_PATH,
          ["budget.pdf"],
      )


class MainTest(unittest.TestCase):

  def test_uploads_and_writes_a_config_the_pipeline_can_load(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      local_file = os.path.join(tmp_dir, "budget.pdf")
      _write(local_file)
      config_path = os.path.join(tmp_dir, "config.json")
      args = argparse.Namespace(
          files=[local_file], gcs_folder_path=_FOLDER_PATH, config=config_path
      )

      with mock.patch.object(
          prepare_file_sources.storage, "Client"
      ) as client_class:
        prepare_file_sources.main(args)

      bucket = client_class.return_value.bucket.return_value
      bucket.blob.return_value.upload_from_filename.assert_called_once_with(
          local_file
      )
      config = insights_prompts.load_config(config_path)
    self.assertEqual(config.gcs_folder_path, _FOLDER_PATH)
    self.assertEqual(
        config.file_sources,
        {"budget.pdf": {"description": "", "source_url": ""}},
    )

  def test_mismatched_folder_path_uploads_nothing(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      local_file = os.path.join(tmp_dir, "budget.pdf")
      _write(local_file)
      config_path = os.path.join(tmp_dir, "config.json")
      with open(config_path, "w", encoding="utf-8") as f:
        json.dump({"gcs_folder_path": "gs://other-bucket/"}, f)
      args = argparse.Namespace(
          files=[local_file], gcs_folder_path=_FOLDER_PATH, config=config_path
      )

      with mock.patch.object(
          prepare_file_sources.storage, "Client"
      ) as client_class:
        with self.assertRaises(ValueError):
          prepare_file_sources.main(args)

      client_class.assert_not_called()

  def test_creates_missing_parent_directory_for_config(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      local_file = os.path.join(tmp_dir, "budget.pdf")
      _write(local_file)
      config_path = os.path.join(tmp_dir, "nested", "dir", "config.json")
      args = argparse.Namespace(
          files=[local_file], gcs_folder_path=_FOLDER_PATH, config=config_path
      )

      with mock.patch.object(prepare_file_sources.storage, "Client"):
        prepare_file_sources.main(args)

      self.assertTrue(os.path.isfile(config_path))


if __name__ == "__main__":
  unittest.main()
