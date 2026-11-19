# Jigsaw Sensemaking Report Generator

This tool automatically generates interactive HTML reports from structured opinion data and AI-generated summaries. It takes CSV and JSON inputs and transforms them into a visual report featuring topic clusters, opinion distributions, and representative quotes.

## Quick start (Report Generation)

If you are just here to generate a report from new data, follow these steps.

### Prerequisites
*   **Node.js**: Ensure you have [Node.js](https://nodejs.org/) installed on your machine.

### Prepare your data
Navigate to the `input/` folder. You must place the following files there, replacing any existing ones:

1.  **`opinions.csv`**: The raw data containing participant quotes.
    *   *Required Columns:* `topic`, `opinion`, `quote`, `participant_id` (participant ID), as written by `categorization_runner.py`.
    *   *Optional:* `AVERAGE_OF_3_BRIDGING`, as written by `get_bridging_scores.py` (used for sorting quotes by importance).
2.  **`summary.json`**: The AI-generated summary of the conversation.
    *   *Structure:* Must contain a `title`, `text` (executive summary), and `sub_contents` (array of topic objects with `title` and `text`).
3.  **`config.json`**: [Basic configuration](#configurationcustomization) and custimazation options (e.g., logo path).
4.  **Logo**: Place an image file (e.g., `logo.png` or `logo.svg`) in the `input/` folder.


#### Configuration/customization
In config.json, optionally add these properties

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `title` | `string` or `object` | `""` | Report title shown in the header and page title (overrides `title` in `summary.json`; in multilingual reports, omit or pass a language map like `{"en": "...", "es": "..."}`). |
| `logo` | `string` | `""` | Header image file. options: `"logo.png"` or `"logo.svg"`. |
| `translations` | `string` | `""` | Optional filename in `input/` for UI translations (e.g., `"translations.json"` or `"es-ES.json"`). Defaults to `input/translations.json` if present. |
| `languages` | `array` | `[]` | Optional list of language codes (e.g., `["en", "es"]`) to build a multilingual report with a header language picker. See [Multilingual Reports](#multilingual-reports-optional). |
| `overview_chart` | `string` | `"toggle"` | Overview chart display mode. Options: `"toggle"`, `"topics"`, or `"opinions"`. |
| `number_of_top_opinions` | `number` | `10` | The number of items to show in the opinions overview chart. |
| `number_of_sample_quotes` | `number` | `4` | The number of quote previews to display for each opinion. |
| `low_sample_warning_threshold` | `number` | `30` | The number at which to warn user of a low sample count. |
| `chart_colors` | `array` | `["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#E69F00", "#2B3E50", "#8C564B"]` | Array of color codes for overview chart. |
| `demographic_colors` | `string` or `array` | `"#4886f7"` | Colors for the participant chart, lightest to darkest. Either a single hex color (e.g. `"#00885F"`), from which an eight-step light-to-dark palette is generated, or an explicit array of eight color codes. |
| `demographic_value_order` | `object` | `{}` | Optional mapping of demographic label (without the `demo:` prefix) to an ordered array of values for logical scale ordering (e.g., `{"Age": ["18-24", "25-34", "35+"]}`). |
| `excluded_topics` | `array` | `[]` | Topic names (exact match to CSV `topic` column) to hide from the report. |
| `excluded_opinions` | `array` | `[]` | Opinion names (exact match to CSV `opinion` column or `propositions.csv` proposition/opinion) to hide from the report. |

### 3. Generate the Report
Install dependencies once in `src/report_ui/`, then generate the report:

```bash
npm install

# Static (default): Best for hosting
npm run static

# OR

# Inline: best for emailing/offline use
npm run inline
```

### 4. Results
All results are in the `output` folder ready to deploy or share. To preview:
*   **Static report**: `npm run preview`
*   **Inline report**: Located in `output/inline/`. This is a single `index.html` file containing all data, scripts, and styles.

---

## Programmatic / CLI usage (optional)

The copy-into-`input/` workflow above is unchanged. If your pipeline already has artefacts on disk, install dependencies once (`npm install`) and pass paths directly instead of copying:

```bash
# Inline (single self-contained HTML) — use --output
node build.js inline \
  --bridging_scores /path/to/bridging_scores.csv \
  --summary /path/to/report_data.json \
  --output /path/to/report.html

# Static (HTML + CSS/JS siblings) — use --outputDir
node build.js static \
  --opinions /path/to/opinions.csv \
  --summary /path/to/report_data.json \
  --outputDir /path/to/out
# → /path/to/out/index.html plus assets
```

`--opinions` and `--bridging_scores` are aliases. Optional flags: `--inputDir`, `--config`, `--propositions`. Defaults still resolve under `./input` when flags are omitted.

Using the wrong output flag for the mode fails with a clear error (`inline` forbids `--outputDir`; `static` forbids `--output`). With no path flags, behaviour matches the Quick start section (`output/static` / `output/inline`).

---

## Configuration and input details

### `opinions.csv` Format
The logic relies on specific headers. Ensure your CSV looks like this:

| topic | opinion | quote | participant_id |

**Demographic Support:** You can add demographic data by including additional columns with the prefix `demo:`. For example, a column named `demo:Age` or `demo:Location`. The tool will automatically use these to build demographic breakdowns and filters. You'll need to merge this data with your opinions.csv file before running the build process.

### `summary.json` Format
This file maps the visual topics to the text summaries.
```json
{
  "title": "# Conversation Title",
  "text": "Executive summary paragraph...",
  "sub_contents": [
    {
      "title": "## Topic", 
      "text": "Summary of the topic..."
    }
  ]
}
```

### `propositions.csv` Format (Optional)
This file contains the topics and their predicted agreement data (such as `selected_propositions.csv` generated by the propositions pipeline) to generate the "Predicted Agreement" tab. Ensure your CSV includes these columns:

| topic | proposition | approval_rate |

### `translations.json` Format (Optional)
The report UI can be localized into any language and writing direction (LTR or RTL).

To translate your report:
1. **Create your translation file**: Make a copy of `src/default-translations.json` and save it to `input/translations.json` (or any custom filename in `input/` specified in `config.json` via `"translations": "your-filename.json"`).
2. **Translate string values**: Replace the English strings in your copy with your translated text. Any keys you omit will automatically fall back to the default English strings in `src/default-translations.json`.
3. **Configure language & direction**: Set the `locale` (a standard BCP 47 language tag like `"es-ES"`, `"fr-FR"`, or `"fa-IR"` used for number formatting and HTML language attributes) and `direction` (`"ltr"` or `"rtl"`) at the root of your JSON file.

> **Right-to-Left (RTL) Languages:**
> For languages written right-to-left (such as Arabic, Persian, or Hebrew), simply set `"direction": "rtl"` and the corresponding `locale` (e.g. `"fa-IR"` or `"ar-EG"`). The document layout, font stacks, chart tooltips, and interactive controls will automatically align to RTL.

### Multilingual Reports (Optional)
*(Skip this section if your report is in a single language—single-language reports keep files directly in `input/` as shown in Quick start.)*

To publish a single report with an interactive language picker in the header (works in both `static` and single-file `inline` modes):

1. Place each language's data files in a matching `input/<code>/` subfolder using the standard filenames, keeping shared `config.json` and `logo.*` at the root of `input/`:
   ```text
   input/
     config.json
     logo.svg
     en/
       opinions.csv
       summary.json
       propositions.csv      # optional
     es/
       opinions.csv
       summary.json
       propositions.csv      # optional
       translations.json     # UI strings for Spanish
   ```
2. Add `"languages"` to `input/config.json` (the first entry is the default language shown on load):
   ```json
   {
     "logo": "logo.svg",
     "languages": ["en", "es"]
   }
   ```
   Picker labels default to each language's native name (e.g. `English`, `Español`, `العربية`). To customize a label or per-language settings (`title`, `excluded_topics`, `excluded_opinions`, `demographic_value_order`), use an object entry such as `{"code": "es", "label": "Español (MX)"}` or add an optional `input/<code>/config.json`.

---

## Development guide

If you are a developer looking to modify the report or build process, here is the architectural overview.

### Project Structure

*   **`input/`**: Raw data entry point.
*   **`src/`**: Source code for the report.
    *   `default-translations.json`: Canonical reference dictionary containing all default UI strings.
    *   `script.js`: Frontend logic and charts.
    *   `language-picker.js`: Conditional frontend language switcher (included only in multilingual builds).
    *   `style.css`: Visual styling.
    *   `index.mustache`: HTML template used during the build.
*   **`data.js`**: The ETL (Extract, Transform, Load) script. It converts the flat CSV into a hierarchical JSON structure (`Topic -> Opinions -> Quotes`).
*   **`multilingual.js`**: Optional multilingual configuration, input staging, and multi-pass ETL helpers.
*   **`build.js`**: The orchestration script. It handles file cleaning, data processing, templating, and asset copying.

### Key Commands

*(Note: Run `npm install` first to install project dependencies.)*

| Command | Description |
| :--- | :--- |
| `npm run static` | Builds the report separating HTML, CSS, JS, and JSON. Loads quotes lazily. |
| `npm run inline` | Builds a single HTML file. Inlines all CSS, JS, and the full dataset. |
| `npm run preview` | Starts a local `browser-sync` server to view the `output/static` build with live reloading. |
| `npm run dev` | Runs the data processing steps without a full build cleanup (useful for debugging data logic and a live server for testing and developing features). |

### Data Pipeline (`data.js`)
1.  **Ingestion**: Parses `opinions.csv` via `papaparse`.
2.  **Grouping**: Groups raw rows by `topic`, then by `opinion`.
4.  **Output**: Generates `data-static.json` (lightweight payload) and `data-inline.json` (heavy payload with all quotes).

### Visualization Logic (`script.js`)
*   **Frameworks**: D3.v7 (charts), Tippy.js (tooltips), Mustache (templating).
*   **Charts**:
    *   *Topic Chart*: A stacked horizontal bar chart summarizing opinion distribution.
    *   *Opinion Chart*: A flattened bar chart of the top opinions across all topics.
    *   *Donut Charts*: Per-topic visualization of opinion breakdown.
*   **Data binding**: Data is injected into `window.PAYLOAD` during the build process.

### Customizing the build
The `build.js` file contains a `tasks` object. You can add new build steps here.