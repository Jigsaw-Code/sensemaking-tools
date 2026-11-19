/**
 * @fileoverview Multilingual report configuration, validation, and ETL pipeline.
 * Isolates multi-language subfolder resolution (`input/<code>/`), native picker
 * label derivation, Mustache body template rendering, and combined payload
 * assembly so single-language processing in `data.js` remains lean.
 */

import fs from "node:fs";
import path from "node:path";
import Mustache from "mustache";

import { parseCsv, processReportData } from "./data.js";

/** Strict BCP 47-style allow-list pattern for language codes used in file paths. */
const SAFE_LANG_CODE_RE = /^[a-zA-Z0-9]{2,8}(-[a-zA-Z0-9]{1,8})*$/;

/** Matches `quotes.json` and per-language `quotes.<code>.json` artifacts. */
const QUOTE_ASSET_RE = /^quotes(\.[a-zA-Z0-9-]+)?\.json$/;

const BODY_START_MARKER = "{{! BEGIN_REPORT_BODY }}";
const BODY_END_MARKER = "{{! END_REPORT_BODY }}";

/**
 * Reads and parses a UTF-8 JSON file, rethrowing syntax errors with `filePath`
 * included in the message for actionable debugging.
 *
 * @param {string} filePath
 * @returns {any}
 */
export function readJsonFile(filePath) {
  const raw = fs.readFileSync(filePath, "utf-8");
  try {
    return JSON.parse(raw);
  } catch (err) {
    throw new Error(`Failed to parse JSON file "${filePath}": ${err.message}`, {
      cause: err,
    });
  }
}

/**
 * Resolves a relative child path inside `baseDir` and verifies that the
 * resolved target stays strictly within `baseDir` to prevent path traversal.
 *
 * @param {string} baseDir
 * @param {string} relativePath
 * @returns {string}
 */
export function resolveSafeChildPath(baseDir, relativePath) {
  if (typeof relativePath !== "string" || relativePath.trim() === "") {
    throw new Error("Invalid empty relative path.");
  }
  const resolvedBase = path.resolve(baseDir);
  const resolvedTarget = path.resolve(resolvedBase, relativePath);
  if (!resolvedTarget.startsWith(resolvedBase + path.sep)) {
    throw new Error(
      `Path "${relativePath}" resolves outside allowed directory "${resolvedBase}".`,
    );
  }
  return resolvedTarget;
}

/**
 * Infers writing direction (`"ltr"` or `"rtl"`) for a BCP 47 locale tag via
 * `Intl.Locale` when not explicitly set in `config.json` or `translations.json`.
 *
 * @param {string} locale
 * @param {string} [fallbackDirection="ltr"]
 * @returns {"ltr"|"rtl"}
 */
export function inferLocaleDirection(locale, fallbackDirection = "ltr") {
  const tag = String(locale || "")
    .trim()
    .replace(/_/g, "-");
  if (tag) {
    try {
      const loc = new Intl.Locale(tag);
      const hasKnownScript = Boolean(loc.script || loc.maximize().script);
      const info =
        typeof loc.getTextInfo === "function" ? loc.getTextInfo() : loc.textInfo;
      if (
        hasKnownScript &&
        (info?.direction === "rtl" || info?.direction === "ltr")
      ) {
        return info.direction;
      }
    } catch {
      // Fall back when locale is not a valid BCP 47 tag.
    }
  }
  return fallbackDirection === "rtl" ? "rtl" : "ltr";
}

/**
 * Resolves a custom translations file path safely within allowed input directories.
 *
 * @param {string|undefined} translationsSetting
 * @param {string} inputDir
 * @param {string|null} [fallbackInputDir]
 * @returns {string|null}
 */
export function resolveTranslationsPath(
  translationsSetting,
  inputDir,
  fallbackInputDir = null,
) {
  const isExistingFile = (p) => fs.existsSync(p) && fs.statSync(p).isFile();
  const searchDirs = [inputDir];
  if (
    fallbackInputDir &&
    path.resolve(fallbackInputDir) !== path.resolve(inputDir)
  ) {
    searchDirs.push(fallbackInputDir);
  }

  if (translationsSetting) {
    for (const dir of searchDirs) {
      const direct = resolveSafeChildPath(dir, String(translationsSetting));
      if (isExistingFile(direct)) return direct;
      const withJson = resolveSafeChildPath(dir, `${translationsSetting}.json`);
      if (isExistingFile(withJson)) return withJson;
    }
  }

  const defaultPath = path.join(inputDir, "translations.json");
  if (isExistingFile(defaultPath)) return defaultPath;
  return null;
}

/**
 * Parses and validates `config.languages` (or `config.language` alias).
 * Returns `null` when unset or empty (single-language mode).
 *
 * @param {Object|null|undefined} config
 * @param {string|null} [inputDir]
 * @returns {Array<{
 *   code: string,
 *   label: string|null,
 *   overrides: Object,
 *   langDir: string|null,
 * }>|null}
 */
export function resolveLanguagesConfig(config, inputDir = null) {
  const rawLanguages = config?.languages ?? config?.language;
  if (
    rawLanguages == null ||
    rawLanguages === "" ||
    (Array.isArray(rawLanguages) && rawLanguages.length === 0)
  ) {
    return null;
  }

  const list =
    typeof rawLanguages === "string" ? [rawLanguages] : rawLanguages;
  if (!Array.isArray(list)) {
    throw new Error(
      "config.languages must be an array of language codes or language configuration objects.",
    );
  }

  const seen = new Set();
  return list.map((entry) => {
    let code;
    let label = null;
    let overrides = {};

    if (typeof entry === "string") {
      code = entry.trim();
    } else if (entry && typeof entry === "object" && !Array.isArray(entry)) {
      const { code: rawCode, label: rawLabel, ...restOverrides } = entry;
      code = typeof rawCode === "string" ? rawCode.trim() : "";
      if (typeof rawLabel === "string" && rawLabel.trim() !== "") {
        label = rawLabel.trim();
      }
      overrides = restOverrides;
    } else {
      throw new Error(
        "Each entry in config.languages must be a language code string or an object with a 'code' property.",
      );
    }

    if (!SAFE_LANG_CODE_RE.test(code)) {
      throw new Error(
        `Invalid language code "${code}" in config.languages. Expected a BCP 47 tag such as "en", "es", or "pt-BR".`,
      );
    }
    const normalizedCode = code.toLowerCase();
    if (seen.has(normalizedCode)) {
      throw new Error(`Duplicate language code "${code}" in config.languages.`);
    }
    seen.add(normalizedCode);

    const langDir = inputDir ? resolveSafeChildPath(inputDir, code) : null;
    return { code, label, overrides, langDir };
  });
}

/**
 * Verifies that every configured language subdirectory contains `opinions.csv`
 * and `summary.json`.
 *
 * @param {NonNullable<ReturnType<typeof resolveLanguagesConfig>>} languages
 */
export function validateMultilingualInputs(languages) {
  for (const { code, langDir } of languages) {
    const langOpinions = path.join(langDir, "opinions.csv");
    if (!fs.existsSync(langOpinions)) {
      throw new Error(
        `Opinions CSV for language "${code}" not found: ${langOpinions}`,
      );
    }
    const langSummary = path.join(langDir, "summary.json");
    if (!fs.existsSync(langSummary)) {
      throw new Error(
        `Summary JSON for language "${code}" not found: ${langSummary}`,
      );
    }
  }
}

/**
 * Resolves a human-readable native autonym label for a language picker option.
 *
 * @param {string} code - Configured language code (e.g. "es").
 * @param {string} [locale] - Effective BCP 47 locale tag (e.g. "es-ES").
 * @param {string|null} [explicitLabel] - Explicit label from config.languages.
 * @param {string|null} [i18nLabel] - Optional `languageLabel` from translations.json.
 * @returns {string}
 */
export function getLanguageLabel(
  code,
  locale = "",
  explicitLabel = null,
  i18nLabel = null,
) {
  if (typeof explicitLabel === "string" && explicitLabel.trim() !== "") {
    return explicitLabel.trim();
  }
  if (typeof i18nLabel === "string" && i18nLabel.trim() !== "") {
    return i18nLabel.trim();
  }
  const displayLocale = locale || code;
  try {
    const displayNames = new Intl.DisplayNames([displayLocale], {
      type: "language",
      fallback: "none",
    });
    const rawName = displayNames.of(code) || displayNames.of(displayLocale);
    if (rawName) {
      return (
        rawName.charAt(0).toLocaleUpperCase(displayLocale) + rawName.slice(1)
      );
    }
  } catch {
    // Fall back to the language code if Intl.DisplayNames rejects the tag.
  }
  return code;
}

/**
 * Extracts the Mustache template substring between `BEGIN_REPORT_BODY` and
 * `END_REPORT_BODY` in `src/index.mustache`.
 *
 * @param {string} indexTemplate
 * @returns {string}
 */
export function extractReportBodyTemplate(indexTemplate) {
  const start = indexTemplate.indexOf(BODY_START_MARKER);
  const end = indexTemplate.indexOf(BODY_END_MARKER);
  if (start === -1 || end === -1 || end <= start) {
    throw new Error(
      "Could not locate BEGIN_REPORT_BODY / END_REPORT_BODY markers in index.mustache.",
    );
  }
  return indexTemplate.slice(start + BODY_START_MARKER.length, end).trim();
}

/**
 * Processes a multilingual report from per-language input subdirectories
 * (`<inputDir>/<code>/`) or pre-parsed `languageData`, writing `quotes.json`,
 * `quotes.<code>.json`, `data-static.json`, and `data-inline.json` into `workDir`.
 *
 * @param {Object} params
 * @param {string} params.inputDir - Root input directory containing `<code>/` folders.
 * @param {string|null} [params.configPath] - Path to root config.json.
 * @param {Object|null} [params.config] - Optional parsed root config override.
 * @param {Object<string, { opinionsRaw: Object[], propositionsRaw?: Object[], summaryPath?: string }>} [params.languageData]
 * @param {string} params.packageRoot - Package root (for default-translations and index.mustache).
 * @param {string} params.workDir - Directory to write JSON output artifacts.
 * @returns {{
 *   dataStatic: Object,
 *   dataInline: Object,
 *   quotesByLang: Object<string, Object[]>,
 *   languages: Array<{ code: string, label: string, isDefault: boolean }>,
 * }}
 */
export function processMultilingualReportData({
  inputDir,
  configPath = null,
  config = null,
  languageData = null,
  packageRoot,
  workDir,
}) {
  const rootConfig =
    config ??
    (configPath && fs.existsSync(configPath) ? readJsonFile(configPath) : {});

  const langEntries = resolveLanguagesConfig(rootConfig, inputDir);
  if (!langEntries || langEntries.length === 0) {
    throw new Error(
      "processMultilingualReportData requires a non-empty 'languages' array in config.",
    );
  }

  if (!fs.existsSync(workDir)) {
    fs.mkdirSync(workDir, { recursive: true });
  }

  const rootTitleIsPlainString =
    typeof rootConfig.title === "string" && rootConfig.title.trim() !== "";
  const rootTitleMap =
    rootConfig.title &&
    typeof rootConfig.title === "object" &&
    !Array.isArray(rootConfig.title)
      ? rootConfig.title
      : null;

  let warnedSharedStringTitle = false;
  const quotesByLang = {};
  const perLangResults = [];

  for (let idx = 0; idx < langEntries.length; idx++) {
    const { code, label: explicitLabel, overrides, langDir } = langEntries[idx];

    const langConfigFile = path.join(langDir, "config.json");
    const langFileConfig = fs.existsSync(langConfigFile)
      ? readJsonFile(langConfigFile)
      : {};

    const baseLangConfig = { ...rootConfig };
    delete baseLangConfig.languages;
    delete baseLangConfig.language;

    const hasPerLangTitleOverride =
      typeof overrides.title === "string" ||
      typeof langFileConfig.title === "string";

    if (rootTitleMap) {
      if (Object.hasOwn(rootTitleMap, code) && rootTitleMap[code] != null) {
        baseLangConfig.title = String(rootTitleMap[code]);
      } else {
        delete baseLangConfig.title;
      }
    } else if (
      rootTitleIsPlainString &&
      langEntries.length > 1 &&
      !hasPerLangTitleOverride &&
      !warnedSharedStringTitle
    ) {
      console.warn(
        `Warning: config.title is a single string ("${rootConfig.title}") and overrides localized summary.json titles across all languages. ` +
          'Use a per-language object map (e.g. {"en": "...", "es": "..."}) or omit config.title to use each language\'s summary.json title.',
      );
      warnedSharedStringTitle = true;
    }

    const effectiveConfig = {
      ...baseLangConfig,
      ...langFileConfig,
      ...overrides,
    };

    const providedData =
      languageData && Object.hasOwn(languageData, code)
        ? languageData[code]
        : null;

    const opinionsCsvPath = path.join(langDir, "opinions.csv");
    const opinionsRaw = providedData?.opinionsRaw
      ? providedData.opinionsRaw
      : parseCsv(fs.readFileSync(opinionsCsvPath, "utf-8"));

    const propositionsCsvPath = path.join(langDir, "propositions.csv");
    const propositionsRaw = providedData?.propositionsRaw
      ? providedData.propositionsRaw
      : fs.existsSync(propositionsCsvPath)
        ? parseCsv(fs.readFileSync(propositionsCsvPath, "utf-8"))
        : [];

    const summaryPath =
      providedData?.summaryPath || path.join(langDir, "summary.json");

    const tempLangWorkDir = resolveSafeChildPath(workDir, `__lang_${code}`);
    let langResult;
    try {
      langResult = processReportData({
        opinionsRaw,
        propositionsRaw,
        summaryPath,
        configOverride: effectiveConfig,
        inputDir: langDir,
        fallbackInputDir: inputDir,
        defaultLocale: code,
        packageRoot,
        workDir: tempLangWorkDir,
      });
    } finally {
      fs.rmSync(tempLangWorkDir, { recursive: true, force: true });
    }

    const resolvedLabel = getLanguageLabel(
      code,
      langResult.dataStatic.i18n?.locale,
      explicitLabel,
      langResult.dataStatic.i18n?.languageLabel,
    );

    quotesByLang[code] = langResult.quotes;
    const quotesFilename = `quotes.${code}.json`;
    const safeQuotesPath = resolveSafeChildPath(workDir, quotesFilename);
    fs.writeFileSync(safeQuotesPath, JSON.stringify(langResult.quotes));
    if (idx === 0) {
      fs.writeFileSync(
        path.join(workDir, "quotes.json"),
        JSON.stringify(langResult.quotes),
      );
    }

    perLangResults.push({
      code,
      label: resolvedLabel,
      quotesFilename,
      result: langResult,
    });
  }

  const languagesMeta = perLangResults.map(({ code, label }, idx) => ({
    code,
    label,
    isDefault: idx === 0,
  }));
  const hasLanguagePicker = languagesMeta.length > 1;
  const defaultLang = languagesMeta[0].code;

  const indexTemplate = fs.readFileSync(
    path.join(packageRoot, "src", "index.mustache"),
    "utf-8",
  );
  const bodyTemplate = extractReportBodyTemplate(indexTemplate);

  const additionalLanguages = perLangResults
    .slice(1)
    .map(({ code, result }) => ({
      code,
      // Escape any literal closing </template> sequence inside rendered content
      // so it can never prematurely terminate the outer <template> element.
      layoutHtml: Mustache.render(bodyTemplate, result.dataStatic).replace(
        /<\/(template)/gi,
        "&lt;/$1",
      ),
    }));

  const staticPayloadsByLang = {};
  const inlinePayloadsByLang = {};

  for (const { code, label, quotesFilename, result } of perLangResults) {
    const {
      quotes: _unusedQuotes,
      quotesFile: _unusedQuotesFile,
      ...restStaticPayload
    } = JSON.parse(result.dataStatic.payload);
    const baseLangPayload = {
      ...restStaticPayload,
      code,
      label,
      title: result.dataStatic.title,
    };
    staticPayloadsByLang[code] = {
      ...baseLangPayload,
      quotesFile: quotesFilename,
    };
    inlinePayloadsByLang[code] = {
      ...baseLangPayload,
      quotes: result.quotes,
    };
  }

  const primaryStatic = perLangResults[0].result.dataStatic;
  const primaryInline = perLangResults[0].result.dataInline;
  const { [defaultLang]: defaultStaticPayload, ...secondaryStaticPayloads } =
    staticPayloadsByLang;
  const { [defaultLang]: defaultInlinePayload, ...secondaryInlinePayloads } =
    inlinePayloadsByLang;

  const combinedStatic = {
    ...primaryStatic,
    hasLanguagePicker,
    languages: languagesMeta,
    additionalLanguages,
    payload: JSON.stringify({
      ...defaultStaticPayload,
      defaultLang,
      languages: languagesMeta,
      payloadsByLang: secondaryStaticPayloads,
    }).replace(/</g, "\\u003c"),
  };

  const combinedInline = {
    ...primaryInline,
    hasLanguagePicker,
    languages: languagesMeta,
    additionalLanguages,
    payload: JSON.stringify({
      ...defaultInlinePayload,
      defaultLang,
      languages: languagesMeta,
      payloadsByLang: secondaryInlinePayloads,
    }).replace(/</g, "\\u003c"),
  };

  fs.writeFileSync(
    path.join(workDir, "data-static.json"),
    JSON.stringify(combinedStatic),
  );
  fs.writeFileSync(
    path.join(workDir, "data-inline.json"),
    JSON.stringify(combinedInline),
  );

  return {
    dataStatic: combinedStatic,
    dataInline: combinedInline,
    quotesByLang,
    languages: languagesMeta,
  };
}

/**
 * Checks whether `configPath` enables `languages`; if so, validates per-language
 * inputs, runs `processMultilingualReportData`, and returns `true`. Otherwise
 * returns `false` so single-language processing can proceed unchanged.
 *
 * @param {Object} params
 * @param {string} params.inputDir
 * @param {string|null} params.configPath
 * @param {string} params.packageRoot
 * @param {string} params.workDir
 * @returns {boolean}
 */
export function maybeProcessMultilingualData({
  inputDir,
  configPath,
  packageRoot,
  workDir,
}) {
  if (!configPath || !fs.existsSync(configPath)) return false;
  const parsedConfig = readJsonFile(configPath);
  const languages = resolveLanguagesConfig(parsedConfig, inputDir);
  if (!languages || languages.length === 0) return false;

  validateMultilingualInputs(languages);
  processMultilingualReportData({
    inputDir,
    configPath,
    config: parsedConfig,
    packageRoot,
    workDir,
  });
  return true;
}

/**
 * Copies custom translation file candidates (`<name>` or `<name>.json`) from
 * `sourceDir` into `destDir` when present and safely contained in `sourceDir`.
 *
 * @param {string|undefined} translationsSetting
 * @param {string} sourceDir
 * @param {string} destDir
 */
export function stageTranslationSettingFile(
  translationsSetting,
  sourceDir,
  destDir,
) {
  if (!translationsSetting || typeof translationsSetting !== "string") return;
  const resolvedSource = path.resolve(sourceDir);
  for (const candidate of [
    translationsSetting,
    `${translationsSetting}.json`,
  ]) {
    const srcPath = path.resolve(resolvedSource, candidate);
    if (!srcPath.startsWith(resolvedSource + path.sep)) continue;
    if (fs.existsSync(srcPath) && fs.statSync(srcPath).isFile()) {
      const relSubpath = path.relative(resolvedSource, srcPath);
      const targetPath = path.join(destDir, relSubpath);
      fs.mkdirSync(path.dirname(targetPath), { recursive: true });
      fs.copyFileSync(srcPath, targetPath);
      return;
    }
  }
}

/**
 * Stages per-language subdirectories (`opinions.csv`, `summary.json`, optional
 * `propositions.csv`, `translations.json`, `config.json`) into `stagedInput`.
 *
 * @param {Object} params
 * @param {Object} params.options - Resolved build options from `resolveBuildOptions`.
 * @param {Object} params.rootConfig - Parsed root `config.json`.
 * @param {string} params.stagedInput - Destination staged input directory.
 * @returns {string} `stagedInput`
 */
export function stageMultilingualInputs({ options, rootConfig, stagedInput }) {
  if (fs.existsSync(options.inputDir)) {
    stageTranslationSettingFile(
      rootConfig.translations,
      options.inputDir,
      stagedInput,
    );
  }
  for (const { code, overrides, langDir } of options.languages) {
    const stagedLangDir = path.join(stagedInput, code);
    fs.mkdirSync(stagedLangDir, { recursive: true });
    fs.copyFileSync(
      path.join(langDir, "opinions.csv"),
      path.join(stagedLangDir, "opinions.csv"),
    );
    fs.copyFileSync(
      path.join(langDir, "summary.json"),
      path.join(stagedLangDir, "summary.json"),
    );
    for (const optFile of [
      "propositions.csv",
      "translations.json",
      "config.json",
    ]) {
      const srcOpt = path.join(langDir, optFile);
      if (fs.existsSync(srcOpt)) {
        fs.copyFileSync(srcOpt, path.join(stagedLangDir, optFile));
      }
    }
    const langConfigPath = path.join(langDir, "config.json");
    const langFileConfig = fs.existsSync(langConfigPath)
      ? readJsonFile(langConfigPath)
      : {};
    const customTrans =
      overrides?.translations ??
      langFileConfig.translations ??
      rootConfig.translations;
    stageTranslationSettingFile(customTrans, langDir, stagedLangDir);
    if (fs.existsSync(options.inputDir)) {
      stageTranslationSettingFile(customTrans, options.inputDir, stagedInput);
    }
  }
  return stagedInput;
}

/**
 * Copies `quotes.json` and any per-language `quotes.<code>.json` artifacts
 * from `workDir` to `staticOutDir`, prunes stale `quotes.<removedLang>.json`
 * artifacts from prior incremental builds, and removes `language-picker.js`
 * when only a single language is active.
 *
 * @param {string} workDir
 * @param {string} staticOutDir
 */
export function finalizeStaticLanguageAssets(workDir, staticOutDir) {
  let hasLanguagePicker = false;
  const freshQuoteFiles = new Set();
  if (fs.existsSync(workDir)) {
    const staticJsonPath = path.join(workDir, "data-static.json");
    if (fs.existsSync(staticJsonPath)) {
      const staticData = readJsonFile(staticJsonPath);
      hasLanguagePicker = Boolean(staticData.hasLanguagePicker);
    }
    for (const file of fs.readdirSync(workDir)) {
      if (QUOTE_ASSET_RE.test(file)) {
        freshQuoteFiles.add(file);
        fs.copyFileSync(
          path.join(workDir, file),
          path.join(staticOutDir, file),
        );
      }
    }
  }
  if (fs.existsSync(staticOutDir)) {
    for (const existing of fs.readdirSync(staticOutDir)) {
      if (QUOTE_ASSET_RE.test(existing) && !freshQuoteFiles.has(existing)) {
        fs.rmSync(path.join(staticOutDir, existing), { force: true });
      }
    }
  }
  if (!hasLanguagePicker) {
    const pickerScript = path.join(staticOutDir, "language-picker.js");
    if (fs.existsSync(pickerScript)) fs.rmSync(pickerScript);
  }
}
