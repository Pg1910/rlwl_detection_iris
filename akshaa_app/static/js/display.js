// Display preferences shared by the sign-in page and the app. Saved on this computer and applied
// before first paint (load this file in <head>, without defer), so pages never flash the wrong look.
(function () {
  const KEY = "akshaa-display";
  const DEFAULTS = { text: "m", contrast: "normal", motion: "system", intro: "always" };
  const root = document.documentElement;
  let p = { ...DEFAULTS };
  try { Object.assign(p, JSON.parse(localStorage.getItem(KEY) || "{}")); } catch (e) {}
  try { root.dataset.theme = localStorage.getItem("akshaa-theme") || "dark"; } catch (e) { root.dataset.theme = "dark"; }

  function apply() {
    root.dataset.text = p.text;
    root.dataset.contrast = p.contrast;
    root.dataset.motion = p.motion;
  }
  apply();

  window.akshaaDisplay = {
    get: () => ({ ...p }),
    set(k, v) {
      p[k] = v;
      apply();
      try { localStorage.setItem(KEY, JSON.stringify(p)); } catch (e) {}
    },
    theme(t) {
      if (t) {
        root.dataset.theme = t;
        try { localStorage.setItem("akshaa-theme", t); } catch (e) {}
      }
      return root.dataset.theme;
    },
    reducedMotion: () => p.motion === "reduce" || matchMedia("(prefers-reduced-motion: reduce)").matches,
  };
})();
