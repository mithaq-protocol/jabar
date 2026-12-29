// JABAR dashboard i18n: fetch pack, apply RTL/LTR, translate [data-i18n].
// Usage: await JABAR_I18N.init();  // ?lang= > localStorage > navigator.language > ar
window.JABAR_I18N = (() => {
  const SUPPORTED = ["ar", "en", "fr", "es"], RTL = ["ar", "fa", "ur", "he"];
  const norm = t => { const b = String(t || "").toLowerCase().split(/[-_]/)[0]; return SUPPORTED.includes(b) ? b : null; };
  function detect() {
    return norm(new URLSearchParams(location.search).get("lang"))
      || norm(localStorage.getItem("jabar_lang"))
      || (navigator.languages || [navigator.language]).map(norm).find(Boolean)
      || "ar";
  }
  let strings = {}, locale = "ar";
  async function init(base = "i18n/") {
    locale = detect();
    try { strings = (await (await fetch(base + locale + ".json")).json()).strings || {}; } catch (e) { strings = {}; }
    document.documentElement.lang = locale;
    document.documentElement.dir = RTL.includes(locale) ? "rtl" : "ltr";
    document.querySelectorAll("[data-i18n]").forEach(el => { const v = t(el.dataset.i18n); if (v) el.textContent = v; });
    document.querySelectorAll("[data-i18n-placeholder]").forEach(el => { const v = t(el.dataset.i18nPlaceholder); if (v) el.placeholder = v; });
    return locale;
  }
  const t = key => strings[key] || key;
  const set = async loc => { localStorage.setItem("jabar_lang", loc); return init(); };
  return { init, t, set, detect, get locale() { return locale; } };
})();
