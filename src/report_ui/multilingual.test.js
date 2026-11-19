/**
 * @fileoverview Tests for multilingual report configuration and ETL pipeline.
 * Run with `npm test` (uses the built-in node:test runner).
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import { runBuild } from "./build.js";
import { processReportData, resolveBuildOptions } from "./data.js";
import {
  getLanguageLabel,
  inferLocaleDirection,
  processMultilingualReportData,
  readJsonFile,
  resolveLanguagesConfig,
  resolveSafeChildPath,
  resolveTranslationsPath,
} from "./multilingual.js";

const packageRoot = path.dirname(fileURLToPath(import.meta.url));

/**
 * Creates a temporary multilingual input directory fixture.
 *
 * @param {Array<string|Object>} langsConfig
 * @param {Object} [extraRootConfig]
 * @returns {Object}
 */
export function setupMultilingualFixture(langsConfig, extraRootConfig = {}) {
  const rootDir = fs.mkdtempSync(path.join(os.tmpdir(), "report-ui-multi-"));
  const inputDir = path.join(rootDir, "input");
  const workDir = path.join(rootDir, "work");
  fs.mkdirSync(inputDir, { recursive: true });

  const configPath = path.join(inputDir, "config.json");
  fs.writeFileSync(
    configPath,
    JSON.stringify({
      logo: "logo.svg",
      languages: langsConfig,
      ...extraRootConfig,
    }),
  );

  const writeLang = (
    code,
    { csvRows, summary, translations, propositions, config },
  ) => {
    const dir = path.join(inputDir, code);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, "opinions.csv"), csvRows.join("\n"));
    fs.writeFileSync(path.join(dir, "summary.json"), JSON.stringify(summary));
    if (translations) {
      fs.writeFileSync(
        path.join(dir, "translations.json"),
        JSON.stringify(translations),
      );
    }
    if (propositions) {
      fs.writeFileSync(
        path.join(dir, "propositions.csv"),
        propositions.join("\n"),
      );
    }
    if (config) {
      fs.writeFileSync(
        path.join(dir, "config.json"),
        JSON.stringify(config),
      );
    }
  };

  return { rootDir, inputDir, workDir, configPath, writeLang };
}

describe("resolveSafeChildPath, resolveLanguagesConfig, and getLanguageLabel", () => {
  it("returns null when languages is unset or empty", () => {
    assert.equal(resolveLanguagesConfig({}), null);
    assert.equal(resolveLanguagesConfig({ languages: [] }), null);
    assert.equal(resolveLanguagesConfig({ language: "" }), null);
  });

  it("supports string arrays, singular 'language' alias, and object entries", () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "report-ui-lang-"));
    try {
      const parsed = resolveLanguagesConfig(
        {
          languages: [
            "en",
            {
              code: "es-419",
              label: "Español (Latinoamérica)",
              excluded_topics: ["Otro"],
            },
          ],
        },
        tmp,
      );
      assert.equal(parsed.length, 2);
      assert.equal(parsed[0].code, "en");
      assert.equal(parsed[0].label, null);
      assert.equal(parsed[0].langDir, path.join(tmp, "en"));
      assert.equal(parsed[1].code, "es-419");
      assert.equal(parsed[1].label, "Español (Latinoamérica)");
      assert.deepEqual(parsed[1].overrides, { excluded_topics: ["Otro"] });

      const fromAlias = resolveLanguagesConfig({ language: ["en", "fr"] }, tmp);
      assert.deepEqual(
        fromAlias.map((e) => e.code),
        ["en", "fr"],
      );
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("rejects path traversal, invalid tags, and duplicate language codes", () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "report-ui-lang-sec-"));
    try {
      for (const bad of ["../evil", "en/../../etc", ".", "", "<script>", "a"]) {
        assert.throws(
          () => resolveLanguagesConfig({ languages: [bad] }, tmp),
          /Invalid language code/,
        );
      }
      assert.throws(
        () => resolveSafeChildPath(tmp, "../outside.json"),
        /resolves outside allowed directory/,
      );
      assert.throws(
        () => resolveLanguagesConfig({ languages: ["en", "en"] }, tmp),
        /Duplicate language code/,
      );
      assert.throws(
        () => resolveLanguagesConfig({ languages: ["pt-BR", "pt-br"] }, tmp),
        /Duplicate language code/,
      );

      // resolveTranslationsPath skips matching directory names and resolves .json files
      fs.mkdirSync(path.join(tmp, "es"), { recursive: true });
      fs.writeFileSync(path.join(tmp, "es.json"), "{}");
      assert.equal(
        resolveTranslationsPath("es", path.join(tmp, "es"), tmp),
        path.join(tmp, "es.json"),
      );

      // readJsonFile surfaces the failing file path on malformed JSON
      const badJsonPath = path.join(tmp, "broken-config.json");
      fs.writeFileSync(badJsonPath, "{ invalid json");
      assert.throws(() => readJsonFile(badJsonPath), /broken-config\.json/);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("derives native autonym labels and infers RTL directions accurately", () => {
    assert.equal(getLanguageLabel("en"), "English");
    assert.equal(getLanguageLabel("es", "es-ES"), "Español");
    assert.equal(getLanguageLabel("ar", "ar-EG"), "العربية");
    assert.match(getLanguageLabel("cn", "zh-CN"), /^中文/);
    assert.equal(getLanguageLabel("xx", "xx"), "xx");
    assert.equal(
      getLanguageLabel("es", "es-MX", "Custom Español", "Ignored"),
      "Custom Español",
    );
    assert.equal(
      getLanguageLabel("es", "es-MX", null, "From Translations"),
      "From Translations",
    );
    assert.equal(inferLocaleDirection("ar-EG"), "rtl");
    assert.equal(inferLocaleDirection("fa"), "rtl");
    assert.equal(inferLocaleDirection("az-Arab"), "rtl");
    assert.equal(inferLocaleDirection("ku-Latn"), "ltr");
    assert.equal(inferLocaleDirection("ar-Latn"), "ltr");
    assert.equal(inferLocaleDirection("en", "rtl"), "ltr");
    assert.equal(inferLocaleDirection("xx", "rtl"), "rtl");
    assert.equal(inferLocaleDirection("es-ES"), "ltr");
  });
});

describe("processMultilingualReportData and multilingual resolveBuildOptions", () => {
  it("processes multiple languages, infers RTL, writes per-language quotes, and escapes unsafe tags", () => {
    const env = setupMultilingualFixture(["en", "es", "ar"]);
    const origLog = console.log;
    console.log = () => {};
    try {
      env.writeLang("en", {
        csvRows: [
          "topic,opinion,quote,participant_id,AVERAGE_OF_3_BRIDGING",
          'Economy,Lower taxes,"English quote </script>",p1,0.9',
        ],
        summary: {
          title: "# English Title",
          text: "English executive summary.",
          sub_contents: [{ title: "## Economy", text: "English topic summary." }],
        },
      });
      env.writeLang("es", {
        csvRows: [
          "topic,opinion,quote,participant_id,AVERAGE_OF_3_BRIDGING",
          'Economía,Bajar impuestos,"Cita en español",p1,0.9',
        ],
        summary: {
          title: "# Título en Español",
          text: "Resumen ejecutivo </template><script>alert(1)</script>.",
          sub_contents: [
            { title: "## Economía", text: "Resumen del tema." },
          ],
        },
        translations: {
          executiveSummary: { title: "Resumen Ejecutivo" },
        },
      });
      env.writeLang("ar", {
        csvRows: [
          "topic,opinion,quote,participant_id,AVERAGE_OF_3_BRIDGING",
          "الاقتصاد,خفض الضرائب,اقتباس عربي,p1,0.9",
        ],
        summary: {
          title: "# عنوان التقرير",
          text: "ملخص تنفيذي.",
          sub_contents: [{ title: "## الاقتصاد", text: "ملخص الموضوع." }],
        },
      });

      const out = processMultilingualReportData({
        inputDir: env.inputDir,
        configPath: env.configPath,
        packageRoot,
        workDir: env.workDir,
      });

      assert.equal(out.dataStatic.hasLanguagePicker, true);
      assert.deepEqual(out.languages, [
        { code: "en", label: "English", isDefault: true },
        { code: "es", label: "Español", isDefault: false },
        { code: "ar", label: "العربية", isDefault: false },
      ]);

      assert.equal(out.dataStatic.title, "English Title");
      assert.equal(out.dataStatic.i18n.locale, "en");
      assert.equal(out.dataStatic.i18n.direction, "ltr");

      assert.equal(out.dataStatic.additionalLanguages.length, 2);
      assert.equal(out.dataStatic.additionalLanguages[0].code, "es");
      assert.match(
        out.dataStatic.additionalLanguages[0].layoutHtml,
        /Título en Español/,
      );
      assert.doesNotMatch(
        out.dataStatic.additionalLanguages[0].layoutHtml,
        /<\/template>/i,
      );

      assert.doesNotMatch(out.dataStatic.payload, /<\/script>/i);
      const staticPayload = JSON.parse(out.dataStatic.payload);
      assert.equal(staticPayload.defaultLang, "en");
      assert.equal(staticPayload.quotesFile, "quotes.en.json");
      assert.equal(staticPayload.payloadsByLang.en, undefined);
      assert.equal(staticPayload.payloadsByLang.es.quotesFile, "quotes.es.json");
      assert.equal(staticPayload.payloadsByLang.ar.i18n.locale, "ar");
      assert.equal(staticPayload.payloadsByLang.ar.i18n.direction, "rtl");

      const inlinePayload = JSON.parse(out.dataInline.payload);
      assert.equal(inlinePayload.quotes.length, 1);
      assert.equal(inlinePayload.payloadsByLang.en, undefined);
      assert.equal(inlinePayload.payloadsByLang.es.quotes.length, 1);
      assert.equal(
        inlinePayload.payloadsByLang.es.quotes[0].quote,
        "Cita en español",
      );

      assert.equal(fs.existsSync(path.join(env.workDir, "quotes.json")), true);
      assert.equal(fs.existsSync(path.join(env.workDir, "quotes.en.json")), true);
      assert.equal(fs.existsSync(path.join(env.workDir, "quotes.es.json")), true);
      assert.equal(fs.existsSync(path.join(env.workDir, "quotes.ar.json")), true);
    } finally {
      console.log = origLog;
      fs.rmSync(env.rootDir, { recursive: true, force: true });
    }
  });

  it("supports per-language title maps and warns when a single root title string overrides multiple languages", () => {
    const envMap = setupMultilingualFixture(
      ["en", { code: "es", direction: "rtl", logo: "" }],
      { logo: "logo.svg", title: { en: "Custom EN" } },
    );
    const origLog = console.log;
    console.log = () => {};
    try {
      for (const code of ["en", "es"]) {
        envMap.writeLang(code, {
          csvRows: [
            "topic,opinion,quote,participant_id,AVERAGE_OF_3_BRIDGING",
            "T,O,Q,p1,0.5",
          ],
          summary: {
            title: `# Summary ${code}`,
            text: "S",
            sub_contents: [{ title: "## T", text: "TS" }],
          },
          translations: { locale: code, direction: "ltr" },
        });
      }
      const out = processMultilingualReportData({
        inputDir: envMap.inputDir,
        configPath: envMap.configPath,
        packageRoot,
        workDir: envMap.workDir,
      });
      const payload = JSON.parse(out.dataStatic.payload);
      assert.equal(payload.title, "Custom EN");
      assert.equal(payload.payloadsByLang.es.title, "Summary es");
      assert.equal(payload.options.logo, "logo.svg");
      assert.equal(payload.payloadsByLang.es.options.logo, "");
      assert.equal(payload.i18n.direction, "ltr");
      assert.equal(payload.payloadsByLang.es.i18n.direction, "rtl");
    } finally {
      console.log = origLog;
      fs.rmSync(envMap.rootDir, { recursive: true, force: true });
    }

    const envWarn = setupMultilingualFixture(["en", "es"], {
      title: "Shared Root Title",
    });
    const warnings = [];
    const origWarn = console.warn;
    console.warn = (m) => warnings.push(String(m));
    console.log = () => {};
    try {
      for (const code of ["en", "es"]) {
        envWarn.writeLang(code, {
          csvRows: [
            "topic,opinion,quote,participant_id,AVERAGE_OF_3_BRIDGING",
            "T,O,Q,p1,0.5",
          ],
          summary: {
            title: `# Summary ${code}`,
            text: "S",
            sub_contents: [{ title: "## T", text: "TS" }],
          },
        });
      }
      processMultilingualReportData({
        inputDir: envWarn.inputDir,
        configPath: envWarn.configPath,
        packageRoot,
        workDir: envWarn.workDir,
      });
      assert.equal(
        warnings.some((w) => w.includes("config.title is a single string")),
        true,
      );
    } finally {
      console.warn = origWarn;
      console.log = origLog;
      fs.rmSync(envWarn.rootDir, { recursive: true, force: true });
    }
  });

  it("validates per-language subdirectories in resolveBuildOptions without requiring root opinions.csv", () => {
    const env = setupMultilingualFixture(["en", "es"]);
    try {
      env.writeLang("en", {
        csvRows: ["topic,opinion,quote,participant_id", "T,O,Q,p1"],
        summary: { title: "T", text: "S", sub_contents: [] },
      });

      assert.throws(
        () =>
          resolveBuildOptions(
            ["node", "build.js", "static", "--inputDir", env.inputDir],
            env.rootDir,
          ),
        /Opinions CSV for language "es" not found/,
      );

      env.writeLang("es", {
        csvRows: ["topic,opinion,quote,participant_id", "T,O,Q,p1"],
        summary: { title: "T", text: "S", sub_contents: [] },
      });

      const resolved = resolveBuildOptions(
        ["node", "build.js", "static", "--inputDir", env.inputDir],
        env.rootDir,
      );
      assert.equal(resolved.isMultilingual, true);
      assert.equal(resolved.languages.length, 2);
    } finally {
      fs.rmSync(env.rootDir, { recursive: true, force: true });
    }
  });

  it("builds a complete static multilingual report via runBuild and omits language-picker.js from single-language builds", async () => {
    const env = setupMultilingualFixture(["en", "es"], {
      translations: "ui.json",
    });
    const outDir = path.join(env.rootDir, "static-out");
    fs.writeFileSync(path.join(env.inputDir, "logo.svg"), "<svg></svg>");
    const origLog = console.log;
    console.log = () => {};
    try {
      env.writeLang("en", {
        csvRows: [
          "topic,opinion,quote,participant_id,AVERAGE_OF_3_BRIDGING",
          "Climate,Clean energy,Solar is key,p1,0.8",
        ],
        summary: {
          title: "# Climate Report",
          text: "Summary EN",
          sub_contents: [{ title: "## Climate", text: "Climate summary EN" }],
        },
        propositions: [
          "topic,proposition,approval_rate",
          "Climate,Invest in solar,0.85",
        ],
      });
      env.writeLang("es", {
        csvRows: [
          "topic,opinion,quote,participant_id,AVERAGE_OF_3_BRIDGING",
          "Clima,Energía limpia,La energía solar es clave,p1,0.8",
        ],
        summary: {
          title: "# Informe Climático",
          text: "Resumen ES",
          sub_contents: [{ title: "## Clima", text: "Resumen climático ES" }],
        },
        propositions: [
          "topic,proposition,approval_rate",
          "Clima,Invertir en energía solar,0.85",
        ],
      });
      fs.writeFileSync(
        path.join(env.inputDir, "es", "ui.json"),
        JSON.stringify({
          locale: "es-ES",
          sections: { executiveSummary: "Resumen Ejecutivo UI" },
        }),
      );

      const res = await runBuild(
        [
          "node",
          "build.js",
          "static",
          "--inputDir",
          env.inputDir,
          "--outputDir",
          outDir,
        ],
        env.rootDir,
      );
      assert.equal(res.outputDir, outDir);
      assert.equal(fs.existsSync(path.join(outDir, "index.html")), true);
      assert.equal(fs.existsSync(path.join(outDir, "logo.svg")), true);
      assert.equal(fs.existsSync(path.join(outDir, "quotes.json")), true);
      assert.equal(fs.existsSync(path.join(outDir, "quotes.en.json")), true);
      assert.equal(fs.existsSync(path.join(outDir, "quotes.es.json")), true);
      assert.equal(fs.existsSync(path.join(outDir, "index.mustache")), false);

      const builtHtml = fs.readFileSync(path.join(outDir, "index.html"), "utf-8");
      assert.match(builtHtml, /Resumen Ejecutivo UI/);

      const esQuotes = JSON.parse(
        fs.readFileSync(path.join(outDir, "quotes.es.json"), "utf-8"),
      );
      assert.equal(esQuotes[0].quote, "La energía solar es clave");

      // Incremental static finalization prunes stale quotes.<removedLang>.json files
      const staleWorkDir = path.join(env.rootDir, "inc-work");
      fs.mkdirSync(staleWorkDir, { recursive: true });
      fs.writeFileSync(
        path.join(staleWorkDir, "data-static.json"),
        JSON.stringify({ hasLanguagePicker: false }),
      );
      fs.writeFileSync(path.join(staleWorkDir, "quotes.json"), "[]");
      fs.writeFileSync(path.join(outDir, "quotes.fr.json"), "[]");
      const { finalizeStaticLanguageAssets } = await import("./multilingual.js");
      finalizeStaticLanguageAssets(staleWorkDir, outDir);
      assert.equal(fs.existsSync(path.join(outDir, "quotes.fr.json")), false);
      assert.equal(fs.existsSync(path.join(outDir, "quotes.es.json")), false);
      assert.equal(fs.existsSync(path.join(outDir, "quotes.json")), true);

      // Explicit --opinions / --summary flags still run a single-language build
      const singleOutDir = path.join(env.rootDir, "single-out");
      await runBuild(
        [
          "node",
          "build.js",
          "static",
          "--opinions",
          path.join(env.inputDir, "es", "opinions.csv"),
          "--summary",
          path.join(env.inputDir, "es", "summary.json"),
          "--config",
          env.configPath,
          "--outputDir",
          singleOutDir,
        ],
        env.rootDir,
      );
      assert.equal(fs.existsSync(path.join(singleOutDir, "index.html")), true);
      assert.equal(fs.existsSync(path.join(singleOutDir, "quotes.json")), true);
      assert.equal(
        fs.existsSync(path.join(singleOutDir, "quotes.es.json")),
        false,
      );
      assert.equal(
        fs.existsSync(path.join(singleOutDir, "language-picker.js")),
        false,
      );
    } finally {
      console.log = origLog;
      fs.rmSync(env.rootDir, { recursive: true, force: true });
    }
  });
});

describe("index.mustache conditional picker and src/language-picker.js", () => {
  const indexTemplate = fs.readFileSync(
    path.join(packageRoot, "src", "index.mustache"),
    "utf-8",
  );
  const pickerSrc = fs.readFileSync(
    path.join(packageRoot, "src", "language-picker.js"),
    "utf-8",
  );

  it("omits language-picker.js and picker markup in single-language HTML and includes them when multilingual", async () => {
    const Mustache = (await import("mustache")).default;
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "report-ui-single-"));
    const origLog = console.log;
    console.log = () => {};
    try {
      const summaryPath = path.join(tmpDir, "summary.json");
      fs.writeFileSync(
        summaryPath,
        JSON.stringify({
          title: "Single",
          text: "Summary",
          sub_contents: [{ title: "Topic", text: "Topic summary" }],
        }),
      );
      const single = processReportData({
        opinionsRaw: [
          {
            topic: "Topic",
            opinion: "Opinion",
            quote: "Quote",
            participant_id: "p1",
            AVERAGE_OF_3_BRIDGING: "0.9",
          },
        ],
        summaryPath,
        inputDir: tmpDir,
        packageRoot,
        workDir: tmpDir,
      });

      const singleHtml = Mustache.render(indexTemplate, single.dataStatic);
      assert.doesNotMatch(singleHtml, /id="language-select"/);
      assert.doesNotMatch(singleHtml, /language-picker\.js/);
      assert.doesNotMatch(singleHtml, /class="lang-layout-template"/);
    } finally {
      console.log = origLog;
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }

    const env = setupMultilingualFixture(["en", "ar"]);
    console.log = () => {};
    try {
      env.writeLang("en", {
        csvRows: [
          "topic,opinion,quote,participant_id,AVERAGE_OF_3_BRIDGING",
          "Economy,Jobs,More jobs,p1,0.8",
        ],
        summary: {
          title: "English Report",
          text: "EN summary",
          sub_contents: [{ title: "Economy", text: "EN topic" }],
        },
      });
      env.writeLang("ar", {
        csvRows: [
          "topic,opinion,quote,participant_id,AVERAGE_OF_3_BRIDGING",
          "الاقتصاد,الوظائف,المزيد من الوظائف,p1,0.8",
        ],
        summary: {
          title: "تقرير عربي",
          text: "ملخص",
          sub_contents: [{ title: "الاقتصاد", text: "موضوع" }],
        },
      });

      const multi = processMultilingualReportData({
        inputDir: env.inputDir,
        configPath: env.configPath,
        packageRoot,
        workDir: env.workDir,
      });
      const multiHtml = Mustache.render(indexTemplate, multi.dataStatic);
      assert.match(multiHtml, /id="language-select"/);
      assert.match(multiHtml, /<script src="language-picker\.js" inline><\/script>/);
      assert.match(
        multiHtml,
        /<option value="en" selected>English<\/option>/,
      );
      assert.match(multiHtml, /<option value="ar">العربية<\/option>/);
      assert.match(
        multiHtml,
        /<template class="lang-layout-template" data-lang="ar">/,
      );
    } finally {
      console.log = origLog;
      fs.rmSync(env.rootDir, { recursive: true, force: true });
    }
  });

  it("applies initial ?lang= pre-mount, switches languages via REPORT_UI, and blocks unknown codes", () => {
    class MockFrag {
      constructor(marker) {
        this.marker = marker;
      }
      cloneNode() {
        return new MockFrag(this.marker);
      }
    }

    const payloadsByLang = {
      en: {
        code: "en",
        label: "English",
        title: "English Report",
        topics: [{ topicID: "en-t" }],
        demographics: [],
        options: { overviewChart: "toggle" },
        i18n: {
          locale: "en",
          direction: "ltr",
          meta: {
            titlePrefix: "Report",
            skipToMain: "Skip EN",
            logoAlt: "Logo EN",
            openMenuAlt: "Menu EN",
            languagePickerLabel: "Language",
          },
        },
      },
      ar: {
        code: "ar",
        label: "العربية",
        title: "تقرير عربي",
        topics: [{ topicID: "ar-t" }],
        demographics: [],
        options: { overviewChart: "toggle" },
        i18n: {
          locale: "ar",
          direction: "rtl",
          meta: {
            titlePrefix: "تقرير",
            skipToMain: "تخطي",
            logoAlt: "شعار",
            openMenuAlt: "قائمة",
            languagePickerLabel: "اللغة",
          },
        },
      },
    };

    const htmlAttrs = new Map([
      ["lang", "en"],
      ["dir", "ltr"],
    ]);
    const skipEl = { textContent: "Skip EN" };
    const logoImg = {
      attrs: new Map(),
      setAttribute(k, v) {
        this.attrs.set(k, v);
      },
    };
    const menuImg = {
      attrs: new Map(),
      setAttribute(k, v) {
        this.attrs.set(k, v);
      },
    };
    const pickerLabelEl = { textContent: "Language" };
    let selectChangeHandler = null;
    const selectEl = {
      value: "en",
      attrs: new Map(),
      setAttribute(k, v) {
        this.attrs.set(k, v);
      },
      addEventListener(evt, fn) {
        if (evt === "change") selectChangeHandler = fn;
      },
    };
    const bodyContainer = {
      childNodes: [new MockFrag("en-initial")],
      currentContent: null,
      replaceChildren(frag) {
        this.currentContent = frag;
      },
    };
    const arTemplateEl = {
      getAttribute(k) {
        return k === "data-lang" ? "ar" : null;
      },
      content: new MockFrag("ar-template"),
    };

    let scrolledTarget = false;
    const hashTargetEl = {
      scrollIntoView() {
        scrolledTarget = true;
      },
    };

    let currentHref =
      "https://example.org/report/index.html?lang=ar#topic-ar";
    let teardownCalls = 0;
    let mountCalls = 0;
    const rafQueue = [];

    const sandbox = {
      URL,
      URLSearchParams,
      Object,
      Array,
      Map,
      setTimeout,
      window: {
        PAYLOAD: {
          ...payloadsByLang.en,
          defaultLang: "en",
          languages: [
            { code: "en", label: "English", isDefault: true },
            { code: "ar", label: "العربية", isDefault: false },
          ],
          payloadsByLang: { ar: payloadsByLang.ar },
        },
        location: {
          get href() {
            return currentHref;
          },
          get search() {
            return new URL(currentHref).search;
          },
          get hash() {
            return new URL(currentHref).hash;
          },
        },
        history: {
          replaceState(_state, _title, nextUrl) {
            currentHref = String(nextUrl);
          },
        },
        requestAnimationFrame(fn) {
          rafQueue.push(fn);
        },
      },
      document: {
        title: "Report - English Report",
        documentElement: {
          setAttribute(k, v) {
            htmlAttrs.set(k, v);
          },
        },
        createDocumentFragment() {
          return {
            appendChild() {},
            cloneNode() {
              return new MockFrag("en-restored");
            },
          };
        },
        getElementById(id) {
          if (id === "report-body-container") return bodyContainer;
          if (id === "language-select") return selectEl;
          if (id === "topic-ar") return hashTargetEl;
          return null;
        },
        querySelector(sel) {
          if (sel === ".skip-to-main") return skipEl;
          if (sel === "header .logo") return logoImg;
          if (sel === "header .button-menu img") return menuImg;
          if (sel === 'label[for="language-select"]') return pickerLabelEl;
          return null;
        },
        querySelectorAll(sel) {
          if (sel === "template.lang-layout-template") return [arTemplateEl];
          return [];
        },
      },
    };

    // 1. Boot language-picker.js BEFORE script.js registers window.REPORT_UI:
    //    ?lang=ar should swap DOM & PAYLOAD immediately without needing remount.
    vm.runInNewContext(pickerSrc, sandbox);
    assert.equal(htmlAttrs.get("lang"), "ar");
    assert.equal(htmlAttrs.get("dir"), "rtl");
    assert.equal(selectEl.value, "ar");
    assert.equal(bodyContainer.currentContent.marker, "ar-template");
    assert.equal(sandbox.window.PAYLOAD.code, "ar");
    assert.equal(teardownCalls, 0);
    assert.equal(mountCalls, 0);

    // Simulate script.js mounting and rAF firing for deep-link hash scroll
    sandbox.window.REPORT_UI = {
      teardown() {
        teardownCalls += 1;
      },
      mount() {
        mountCalls += 1;
      },
    };
    rafQueue.forEach((fn) => fn());
    assert.equal(scrolledTarget, true);

    // 2. Reject unknown / prototype keys
    assert.equal(sandbox.window.LANGUAGE_PICKER.switchLanguage("fr"), false);
    assert.equal(
      sandbox.window.LANGUAGE_PICKER.switchLanguage("__proto__"),
      false,
    );

    // 3. User switches back to "en" via #language-select (hydrated from top-level PAYLOAD)
    selectChangeHandler({ target: { value: "en" } });
    assert.equal(teardownCalls, 1);
    assert.equal(mountCalls, 1);
    assert.equal(htmlAttrs.get("lang"), "en");
    assert.equal(htmlAttrs.get("dir"), "ltr");
    assert.equal(sandbox.window.PAYLOAD.code, "en");
    assert.equal(sandbox.window.PAYLOAD.title, "English Report");
    assert.equal(bodyContainer.currentContent.marker, "en-restored");
    assert.equal(currentHref, "https://example.org/report/index.html#topic-ar");
  });
});


