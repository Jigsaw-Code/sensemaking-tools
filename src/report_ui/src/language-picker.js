/**
 * @fileoverview Client-side language switcher for multilingual reports.
 * Conditionally included in `index.mustache` ONLY when `hasLanguagePicker` is
 * true, right before `script.js`. Captures pristine pre-D3 layout templates,
 * applies any initial `?lang=` URL parameter before initial chart mount, and
 * coordinates in-place template swapping via `window.REPORT_UI`.
 */

(() => {
  const initialPayload = window.PAYLOAD || {};
  if (!initialPayload.payloadsByLang || !initialPayload.defaultLang) {
    return;
  }

  const {
    defaultLang,
    languages = [],
    payloadsByLang: rawPayloadsByLang,
    ...defaultLangPayload
  } = initialPayload;

  const hydratedPayloadsByLang = Object.assign(
    Object.create(null),
    { [defaultLang]: defaultLangPayload },
    rawPayloadsByLang,
  );

  const multilingualRegistry = {
    defaultLang,
    languages,
    payloadsByLang: hydratedPayloadsByLang,
  };

  /** @type {Map<string, DocumentFragment>} */
  const layoutTemplatesByLang = new Map();

  /**
   * Snapshots the server/build-rendered default language DOM (before D3 mutates
   * chart containers) alongside inert `template.lang-layout-template` fragments
   * for secondary languages.
   */
  function initLanguageTemplates() {
    const bodyContainer = document.getElementById("report-body-container");
    if (bodyContainer) {
      const defaultFragment = document.createDocumentFragment();
      Array.from(bodyContainer.childNodes).forEach((node) => {
        defaultFragment.appendChild(node.cloneNode(true));
      });
      layoutTemplatesByLang.set(
        multilingualRegistry.defaultLang,
        defaultFragment,
      );
    }

    document
      .querySelectorAll("template.lang-layout-template")
      .forEach((tplEl) => {
        const code = tplEl.getAttribute("data-lang");
        if (code && tplEl.content) {
          layoutTemplatesByLang.set(code, tplEl.content);
        }
      });
  }

  /**
   * Updates `<html lang dir>`, `<title>`, and persistent `<header>` labels
   * using safe DOM APIs (`setAttribute`, `textContent`, `.value`).
   *
   * @param {string} code
   * @param {Object} payload
   */
  function updateDocumentAndHeaderForLanguage(code, payload) {
    const activeI18n = payload.i18n || {};
    const locale = activeI18n.locale || code;
    const direction = activeI18n.direction === "rtl" ? "rtl" : "ltr";

    document.documentElement.setAttribute("lang", locale);
    document.documentElement.setAttribute("dir", direction);

    const titlePrefix =
      activeI18n.meta?.titlePrefix || "Jigsaw Sensemaking Report";
    document.title = payload.title
      ? `${titlePrefix} - ${payload.title}`
      : titlePrefix;

    const skipEl = document.querySelector(".skip-to-main");
    if (skipEl) {
      skipEl.textContent =
        activeI18n.meta?.skipToMain || "Skip to main content";
    }

    const logoEl = document.querySelector("header .logo");
    if (logoEl) {
      const logoAlt =
        `${payload.title || ""} ${activeI18n.meta?.logoAlt || "Logo"}`.trim();
      logoEl.setAttribute("aria-label", logoAlt);
      if (logoEl.tagName?.toUpperCase() === "IMG") {
        logoEl.setAttribute("alt", logoAlt);
      }
    }

    const hedEl = document.querySelector("header .hed");
    if (hedEl) {
      hedEl.textContent = titlePrefix;
    }

    const openMenuLabel = activeI18n.meta?.openMenuAlt || "Open menu";
    const menuBtn = document.querySelector("header .button-menu");
    if (menuBtn) {
      menuBtn.setAttribute("aria-label", openMenuLabel);
    }
    const menuImg = document.querySelector("header .button-menu img");
    if (menuImg) {
      menuImg.setAttribute("alt", openMenuLabel);
    }

    const pickerLabelText = activeI18n.meta?.languagePickerLabel || "Language";
    const pickerLabelEl = document.querySelector(
      'label[for="language-select"]',
    );
    if (pickerLabelEl) {
      pickerLabelEl.textContent = pickerLabelText;
    }
    const selectEl = document.getElementById("language-select");
    if (selectEl) {
      selectEl.setAttribute("aria-label", pickerLabelText);
      selectEl.value = code;
    }
  }

  /**
   * Synchronizes `?lang=<code>` in the address bar without reloading, removing
   * `?lang` when returning to the default language.
   *
   * @param {string} code
   */
  function syncLanguageUrlParam(code) {
    if (!window.history?.replaceState || !window.location?.href) return;
    try {
      const urlObj = new URL(window.location.href);
      if (code === multilingualRegistry.defaultLang) {
        urlObj.searchParams.delete("lang");
      } else {
        urlObj.searchParams.set("lang", code);
      }
      window.history.replaceState(null, "", urlObj.toString());
    } catch {
      // Ignore history errors in restricted/sandboxed origins.
    }
  }

  /**
   * Switches the active report language, swapping the pre-rendered layout
   * fragment and remounting D3 charts if `script.js` has already initialized.
   *
   * @param {string} code
   * @param {{ updateUrl?: boolean, remount?: boolean }} [opts]
   * @returns {boolean}
   */
  function switchLanguage(code, { updateUrl = true, remount = true } = {}) {
    const payloadsByLang = multilingualRegistry.payloadsByLang;
    if (!Object.hasOwn(payloadsByLang, code)) {
      return false;
    }

    const nextPayload = payloadsByLang[code];
    const tplFragment = layoutTemplatesByLang.get(code);
    const bodyContainer = document.getElementById("report-body-container");
    if (!bodyContainer || !tplFragment) {
      return false;
    }

    if (remount) {
      window.REPORT_UI?.teardown?.();
    }

    window.PAYLOAD = {
      ...nextPayload,
      ...multilingualRegistry,
    };
    updateDocumentAndHeaderForLanguage(code, nextPayload);
    bodyContainer.replaceChildren(tplFragment.cloneNode(true));

    if (updateUrl) {
      syncLanguageUrlParam(code);
    }

    if (remount) {
      window.REPORT_UI?.mount?.(window.PAYLOAD);
    }
    return true;
  }

  initLanguageTemplates();

  const selectEl = document.getElementById("language-select");
  if (selectEl) {
    selectEl.addEventListener("change", (event) => {
      switchLanguage(event.target.value, { updateUrl: true, remount: true });
    });
  }

  // Apply initial `?lang=` BEFORE `script.js` executes its first mount pass.
  if (window.location?.search) {
    const requestedLang = new URLSearchParams(window.location.search).get(
      "lang",
    );
    if (
      requestedLang &&
      requestedLang !== multilingualRegistry.defaultLang &&
      Object.hasOwn(multilingualRegistry.payloadsByLang, requestedLang)
    ) {
      const switched = switchLanguage(requestedLang, {
        updateUrl: false,
        remount: false,
      });
      if (switched && window.location.hash) {
        const targetId = window.location.hash.slice(1);
        const scheduleScroll =
          window.requestAnimationFrame || ((fn) => setTimeout(fn, 0));
        scheduleScroll(() => {
          const targetEl = targetId ? document.getElementById(targetId) : null;
          targetEl?.scrollIntoView?.();
        });
      }
    }
  }

  window.LANGUAGE_PICKER = { switchLanguage };
})();
