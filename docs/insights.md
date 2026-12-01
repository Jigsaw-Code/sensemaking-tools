# Panoramic Insights

Turns resident proposals into evidence-backed, citation-verified proposal reports for any jurisdiction. File Agent and citation verification run on [Google Cloud Managed Agents](https://docs.cloud.google.com/gemini-enterprise-agent-platform/build/managed-agents) backed by Google Cloud Storage (GCS).

## Prerequisites

From the repo root, run `pip install -r requirements.txt` and export credentials as environment variables:

- **`GEMINI_API_KEY`**: Required.
- **`DC_API_KEY`**: Required when `data_commons.place_dcid` is set in your config. [Data Commons](https://docs.datacommons.org/api/) provides public demographic, economic, and civic statistics for your target jurisdiction ([request an API key](https://apikeys.datacommons.org)).
- **`GCP_PROJECT`**: Required for File Agent and Managed Agents citation verification (if unset, File Agent is skipped and citation verification uses `GEMINI_API_KEY`). Requires:
  - `aiplatform.googleapis.com` enabled. Verify: `gcloud services list --enabled --project="$GCP_PROJECT" --filter=aiplatform.googleapis.com`.
  - A GCS bucket ([how to create a GCS bucket](https://cloud.google.com/storage/docs/creating-buckets), or run `gcloud storage buckets create gs://<bucket> --project="$GCP_PROJECT"`) and Application Default Credentials (`gcloud auth application-default login`).

## 1. Configure and Upload Files

See `src/insights/config.example.json` for the schema. Omit any top-level key to skip its pathway. Deep Research always runs.

1. **Upload local files for File Agent** (optional): Each source document needs two things: a copy uploaded to GCS so the File Agent can read it, and its public `source_url` in `<your_config>.json` so generated reports can link to the original document. Example workflow for one document:
   - Download the document locally (e.g., `budget_fy2027.pdf`) and note its public URL (e.g., `https://www.whitehouse.gov/wp-content/uploads/2026/04/budget_fy2027.pdf`).
   - Run `prepare_file_sources` with a new `<your_config>.json` path. It uploads `--files` to `<gcs_folder_path>sources/` (creating the prefix automatically), creates `<your_config>.json`, and writes `gcs_folder_path` plus a stub `file_sources` entry keyed by filename (no local path is stored in the config):

     ```bash
     python3 -m src.insights.prepare_file_sources \
       --files budget_fy2027.pdf \
       --gcs_folder_path gs://<bucket>/<project>/ \
       --config <your_config>.json
     ```

   - Each pipeline run stages copies under `<gcs_folder_path>runs/<run_id>/` for verification and does not auto-delete them.

2. **Edit `<your_config>.json`** (using `config.example.json` as reference):
   - If you uploaded files in step 1, fill in `description` and set `source_url` to each document's public URL (e.g., `https://www.whitehouse.gov/wp-content/uploads/2026/04/budget_fy2027.pdf`) so citations link back to the published document. If you skipped step 1, create `<your_config>.json` directly.
   - Add any optional sections you want:
     - **`additional_context`**: Free-text jurisdiction and scope context injected into prompts.
     - **`data_commons`**: Target `place_name` and `place_dcid` from [Data Commons Place Explorer](https://datacommons.org/place) (e.g., `geoId/4224000`).
     - **`tools`**: Optional public, unauthenticated REST APIs (each with an `api` URL and `description`, see `config.example.json`) that the File Agent can query in Python alongside your uploaded files (for example, a municipal GIS GeoJSON endpoint to map addresses to council districts).

## 2. Run the Pipeline

From the repo root, export the required environment variables and run on a CSV with `topic` and `proposal` columns:

```bash
export GEMINI_API_KEY="<your-gemini-key>"
export DC_API_KEY="<your-data-commons-key>"   # if data_commons.place_dcid is set
export GCP_PROJECT="<your-gcp-project>"       # if using File Agent / Managed Agents

bash src/insights/run_insights_pipeline.sh \
  --input_csv <input_csv> \
  --output_dir <output_dir> \
  --config <your_config>.json
```

- **Outputs in `<output_dir>`**: `phase_1_prompts.csv`, `phase_2_*.csv`, `phase_3_structured_insights.csv` (with `*.jsonl` checkpoints), `phase_4_verified_insights.csv`, and `phase_5_proposal_reports.csv` (final reports in the `report_json` column).
- **Resuming**: Re-running retries failed or incomplete Deep Research, File Agent, and verification rows while keeping completed ones. Delete the matching CSV to rerun Phase 1, Data Commons, or Phase 3.
- Omit `--config` for a Deep Research-only run. Run with `--help` for optional flags.

## Unit Tests

```bash
pytest src/insights/
```
