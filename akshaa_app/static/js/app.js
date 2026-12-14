// Akshaa Infra front end: hash router + four views (new, job, library, settings). No framework.
import { bars, fmtTime, heat, hideTip, presence, share, smallMultiples } from "./charts.js";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const view = $("#view");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const state = { me: null, prefs: null, cleanup: [], nav: 0, uploading: false };
// Each route gets a number. A view that awaited the server checks it is still current before drawing, so a slow
// answer never paints over the page the person has since moved to.
const stale = (nav) => nav !== state.nav;
// Any action that fails tells the person, instead of failing silently.
window.addEventListener("unhandledrejection", (e) => {
  const m = e.reason?.message;
  if (m && m !== "signed out") toast(m);
});
// Closing the tab during an upload would lose it: ask first.
window.addEventListener("beforeunload", (e) => { if (state.uploading) { e.preventDefault(); e.returnValue = ""; } });
// Guard a button against double clicks while its request runs.
async function busy(btn, fn) {
  if (btn.disabled) return;
  btn.disabled = true;
  try { await fn(); } finally { if (btn.isConnected) btn.disabled = false; }
}

// ------------------------------------------------------------------------------------- helpers
async function api(path, opts = {}) {
  const r = await fetch(path, { headers: opts.body && !(opts.body instanceof FormData) ? { "Content-Type": "application/json" } : {}, ...opts });
  if (r.status === 401) { location.href = "/login"; throw new Error("signed out"); }
  if (!r.ok) {
    let msg = `Request failed (${r.status}).`;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return r.headers.get("content-type")?.includes("json") ? r.json() : r;
}
let toastT;
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toastT);
  toastT = setTimeout(() => t.classList.remove("show"), 2600);
}
const clone = (o) => JSON.parse(JSON.stringify(o));
const cap = (s) => String(s).charAt(0).toUpperCase() + String(s).slice(1);
const setTitle = (s) => { $("#title").textContent = s; document.title = `${s} · Akshaa Infra`; };
const ago = (ts) => {
  const d = (Date.now() / 1000 - ts) / 60;
  if (d < 1) return "just now";
  if (d < 60) return `${Math.round(d)} min ago`;
  if (d < 1440) return `${Math.round(d / 60)} h ago`;
  return new Date(ts * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
};
const RUNNING = ["uploading", "queued", "analysing", "rendering"];
const STATUS = { uploading: "Uploading", queued: "Waiting", analysing: "Finding Objects", rendering: "Drawing Overlays", done: "Ready", failed: "Failed", cancelled: "Cancelled" };
const statusChip = (s) => `<span class="status ${s === "done" ? "done" : s === "failed" ? "failed" : RUNNING.includes(s) ? "run" : ""}">${s === "done" ? "✓ " : s === "failed" ? "⚠ " : ""}${STATUS[s] || s}</span>`;
function rangeFill(inp) {
  const p = ((inp.value - inp.min) / (inp.max - inp.min)) * 100;
  inp.style.setProperty("--p", p + "%");
}
const RATES = [[0, "Every frame"], [25, "25 a second"], [10, "10 a second"]];
// Railway track and road run through the frame instead of appearing as separate things, so one length of
// track is seen as many pieces. They are reported by presence per frame, never by a count.
const continuous = () => new Set(state.me?.continuous ?? [0, 1]);
const isCont = (c) => continuous().has(+c);
const PRESETS = [
  ["fast", "Fast", "Quickest preview"],
  ["balanced", "Balanced", "About twice as fast as Detail"],
  ["detail", "Detail", "Most accurate, recommended"],
];

// --------------------------------------------------------------------------------------- shell
async function boot() {
  state.me = await api("/api/me");
  state.prefs = state.me.prefs;
  applyTheme(state.prefs.theme);
  $("#who").textContent = (state.me.name || state.me.email)[0].toUpperCase();
  accountMenu();
  gpuLoop();
  window.addEventListener("hashchange", route);
  route();
}
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem("akshaa-theme", t); } catch {}
}
function accountMenu() {
  const b = $("#who");
  b.onclick = (e) => {
    e.stopPropagation();
    const open = b.parentElement.querySelector(".pop");
    if (open) { open.remove(); b.setAttribute("aria-expanded", "false"); return; }
    const pop = document.createElement("div");
    pop.className = "pop";
    pop.style.left = "0"; pop.style.right = "auto"; pop.style.bottom = "0"; pop.style.transform = "translateX(52px)";
    pop.innerHTML = `<div style="padding:.5rem .7rem;font-size:var(--t-s)"><b>${esc(state.me.name)}</b><br><span style="color:var(--text-3)">${esc(state.me.email)}</span></div>
      <button data-a="theme">Switch to ${state.prefs.theme === "dark" ? "light" : "dark"} theme</button><button data-a="out">Sign out</button>`;
    b.parentElement.appendChild(pop);
    b.setAttribute("aria-expanded", "true");
    pop.onclick = async (ev) => {
      const a = ev.target.dataset.a;
      if (a === "out") { await api("/api/logout", { method: "POST" }); location.href = "/login"; }
      if (a === "theme") { state.prefs.theme = state.prefs.theme === "dark" ? "light" : "dark"; applyTheme(state.prefs.theme); savePrefs(); pop.remove(); }
    };
  };
  document.addEventListener("click", () => { $(".rail .pop")?.remove(); b.setAttribute("aria-expanded", "false"); });
}
async function savePrefs() { await api("/api/prefs", { method: "PUT", body: JSON.stringify(state.prefs) }); }
async function gpuLoop() {
  try {
    const s = await api("/api/system");
    if (s.gpu) {
      $("#gpu-name").textContent = s.gpu.name;
      $("#gpu-mem").textContent = `${(s.gpu.used / 1024).toFixed(1)} / ${(s.gpu.total / 1024).toFixed(0)}`;
      $("#gpu-bar").style.transform = `scaleX(${s.gpu.used / s.gpu.total})`;
      $("#gpu").title = `${s.gpu.name}: ${s.gpu.util}% busy, ${s.gpu.temp} °C. Memory in use by every program on this card, including model training.`;
    } else $("#gpu").hidden = true;
  } catch {}
  setTimeout(gpuLoop, document.hidden ? 15000 : 4000);
}

function route() {
  state.cleanup.splice(0).forEach((f) => f());
  hideTip();
  closeDrawer();
  const [, page = "new", id] = location.hash.split("/");
  $$(".rail nav a").forEach((a) => a.toggleAttribute("aria-current", a.dataset.nav === page || (page === "job" && a.dataset.nav === "library")));
  $$(".rail nav a").forEach((a) => a.hasAttribute("aria-current") && a.setAttribute("aria-current", "page"));
  view.classList.remove("view-enter"); void view.offsetWidth; view.classList.add("view-enter");
  const nav = ++state.nav;
  const show = { new: newView, library: libraryView, settings: settingsView, job: () => jobView(id, nav) }[page] || newView;
  Promise.resolve().then(() => show(nav)).catch((e) => {
    if (stale(nav) || e.message === "signed out") return;
    view.innerHTML = `<div class="err-box"><h2 class="h2">This Page Couldn't Load</h2><p>${esc(e.message)}</p>
      <div class="row"><button class="btn primary" id="reload">Try again</button><a class="btn" href="#/library">Open the library</a></div></div>`;
    $("#reload").onclick = route;
  });
}
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("#drawer").classList.contains("open")) closeDrawer(); });

// ------------------------------------------------------------------------------- new analysis
function newView() {
  setTitle("New Analysis");
  const s = clone(state.prefs.settings);
  view.innerHTML = `
    <label class="drop" id="drop" tabindex="0">
      <span class="corner tl"></span><span class="corner tr"></span><span class="corner bl"></span><span class="corner br"></span>
      <div id="drop-body">
        <h2>Drop Survey Videos Here</h2>
        <p>Akshaa Infra traces every railway track, road, building, tree, pole and water body in it, then charts what it finds and writes you a report.</p>
        <span class="btn primary">Choose videos</span>
        <p class="formats">One or several at once. Several are analysed side by side as far as the GPU allows; the rest wait their turn.</p>
        <p class="formats">MP4, MOV, AVI, MKV, MTS, WMV, WebM and most other video files</p>
      </div>
      <input type="file" id="file" accept="video/*,.mts,.m2ts,.ts,.dav,.mkv" multiple hidden>
    </label>
    <section class="panel">
      <h2>For This Video</h2>
      <p class="note">Your defaults come from Settings. Changes here apply to this video only.</p>
      <div class="quick">
        <div class="opt"><span class="lbl">Quality</span><div class="presets" id="q"></div></div>
        <div class="opt"><span class="lbl">Analyse</span>
          <div class="seg" id="stride">${RATES.map(([v, t]) => `<button data-v="${v}">${t}</button>`).join("")}</div>
          <span class="hint">10 a second is recommended: about five times faster on 50 fps footage, and overlays follow the camera in between.</span></div>
      </div>
      <div class="opt" style="margin-top:1.2rem"><span class="lbl">Find these classes</span><div class="chips" id="cls"></div></div>
      <div class="opt" style="margin-top:1.2rem"><span class="lbl">Draw these classes on the video</span><div id="ovl"></div></div>
    </section>`;
  const q = $("#q");
  const drawPresets = () => (q.innerHTML = PRESETS.map(([k, n, d]) => `<button class="preset" data-k="${k}" aria-pressed="${s.quality === k}"><b>${n}</b><span>${d}</span></button>`).join(""));
  drawPresets();
  q.onclick = (e) => { const b = e.target.closest(".preset"); if (b) { s.quality = b.dataset.k; drawPresets(); } };
  const st = $("#stride");
  if (s.rate == null) s.rate = 10;
  const drawStride = () => $$("button", st).forEach((b) => b.setAttribute("aria-pressed", +b.dataset.v === +s.rate));
  drawStride();
  st.onclick = (e) => { if (e.target.dataset.v != null) { s.rate = +e.target.dataset.v; drawStride(); } };
  classChips($("#cls"), s.classes, (list) => (s.classes = list));
  overlayChips($("#ovl"), s.style, () => {});

  const drop = $("#drop"), file = $("#file");
  drop.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), file.click()));
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => e.dataTransfer.files.length && uploadAll([...e.dataTransfer.files], s));
  // clear the picker afterwards, so choosing the same file again (e.g. after a failed upload) still starts it
  file.onchange = () => { const list = [...file.files]; file.value = ""; if (list.length) uploadAll(list, s); };
}

function classChips(host, selected, onChange) {
  const sel = new Set(selected);
  host.innerHTML = state.me.order.map((c) => {
    const k = state.me.classes[c];
    return `<button class="chip" data-c="${c}" aria-pressed="${sel.has(c)}"><i style="background:${k.color}"></i>${k.name}</button>`;
  }).join("");
  host.onclick = (e) => {
    const b = e.target.closest(".chip");
    if (!b) return;
    const c = +b.dataset.c;
    if (sel.has(c) && sel.size === 1) return toast("Keep at least one class selected.");
    sel.has(c) ? sel.delete(c) : sel.add(c);
    b.setAttribute("aria-pressed", sel.has(c));
    onChange([...sel].sort((a, b) => a - b));
  };
}

// Which classes are drawn on the output video. Hidden classes are still found, counted and charted.
const OVERLAY_SETS = [
  ["all", "All classes", [0, 1, 2, 3, 4, 5, 6, 7, 8]],
  ["infra", "Infrastructure only", [0, 1, 2, 4, 5, 6, 8]],
  ["rail", "Railway only", [0, 5, 6, 8]],
];
function overlayChips(host, style, onChange) {
  const all = state.me.order;
  const shown = () => all.filter((c) => !(style.hidden || []).includes(c));
  const draw = () => {
    const vis = new Set(shown());
    host.innerHTML = `
      <div class="quick-sets" role="group" aria-label="Quick choices">${OVERLAY_SETS.map(([k, n, list]) => {
        const on = list.length === vis.size && list.every((c) => vis.has(c));
        return `<button class="btn ghost sm" data-set="${k}" aria-pressed="${on}">${n}</button>`;
      }).join("")}</div>
      <div class="chips" role="group" aria-label="Classes drawn on the video">${all.map((c) => {
        const k = state.me.classes[c];
        return `<button class="chip" data-c="${c}" aria-pressed="${vis.has(c)}"><i style="background:${style.colors[c] || k.color}"></i>${k.name}</button>`;
      }).join("")}</div>
      <p class="hint" aria-live="polite">${vis.size === all.length ? "Every class is drawn on the video."
        : `${vis.size} of ${all.length} classes drawn. The others are still counted in the charts and tables.`}</p>`;
  };
  draw();
  host.onclick = (e) => {
    const set = e.target.closest("[data-set]"), chip = e.target.closest(".chip");
    if (set) {
      const keep = new Set(OVERLAY_SETS.find((x) => x[0] === set.dataset.set)[2]);
      style.hidden = all.filter((c) => !keep.has(c));
    } else if (chip) {
      const c = +chip.dataset.c, h = new Set(style.hidden || []);
      if (!h.has(c) && shown().length === 1) return toast("Keep at least one class on the video.");
      h.has(c) ? h.delete(c) : h.add(c);
      style.hidden = [...h].sort((a, b) => a - b);
    } else return;
    draw();
    host.querySelector(set ? `[data-set="${set.dataset.set}"]` : `.chip[data-c="${chip.dataset.c}"]`)?.focus();
    onChange();
  };
}

// Upload one file; resolves with the new job, rejects with a message the person can act on.
function sendFile(f, settings, onProgress) {
  return new Promise((resolve, reject) => {
    const fd = new FormData();
    fd.append("file", f);
    fd.append("settings", JSON.stringify(settings));
    const x = new XMLHttpRequest();
    x.open("POST", "/api/jobs");
    x.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    x.onload = () => {
      if (x.status === 200) return resolve(JSON.parse(x.responseText));
      let msg = "The upload failed. Try again.";
      try { msg = JSON.parse(x.responseText).detail || msg; } catch {}
      reject(new Error(msg));
    };
    x.onerror = () => reject(new Error("Akshaa Infra isn't responding. Check that the app is running, then choose the video again."));
    x.send(fd);
  });
}

// Upload videos one after another. Each is queued the moment its upload finishes, so the first can start
// analysing while the rest are still uploading.
async function uploadAll(files, settings) {
  if (state.uploading) return toast("Wait for the current upload to finish.");
  const nav = state.nav;
  const body = $("#drop-body"), drop = $("#drop");
  drop.style.pointerEvents = "none";
  state.uploading = true;
  const total = files.reduce((t, f) => t + f.size, 0) || 1;
  let sent = 0;
  const done = [], failed = [];
  try {
    for (const [k, f] of files.entries()) {
      const mb = Math.max(1, Math.round(f.size / 2 ** 20));
      body.innerHTML = `<h2>${files.length > 1 ? `Uploading ${k + 1} of ${files.length}` : "Uploading"}: ${esc(f.name)}</h2>
        <p class="up-t">0% of ${mb} MB</p><div class="upbar"><i class="up-b"></i></div>
        ${done.length ? `<p class="formats">${done.length} queued so far. Keep this tab open until the uploads finish.</p>` : ""}`;
      const bar = $(".up-b", body), txt = $(".up-t", body);  // kept even if the person moves to another page
      try {
        const job = await sendFile(f, settings, (r) => {
          const all = (sent + r * f.size) / total;
          bar.style.transform = `scaleX(${files.length > 1 ? all : r})`;
          txt.textContent = `${Math.round(r * 100)}% of ${mb} MB`;
        });
        done.push(job);
      } catch (e) {
        failed.push([f.name, e.message]);
      }
      sent += f.size;
    }
  } finally {
    state.uploading = false;
    drop.style.pointerEvents = "";
  }
  if (stale(nav)) {  // the person moved on: tell them, don't pull them back
    toast(failed.length ? `${done.length} queued, ${failed.length} couldn't start` : `${done.length} video${done.length > 1 ? "s" : ""} queued`);
    if (location.hash === "#/library") route();
    return;
  }
  if (!failed.length && done.length === 1) { location.hash = `#/job/${done[0].id}`; return; }
  if (!failed.length) { toast(`${done.length} videos queued`); location.hash = "#/library"; return; }
  body.innerHTML = `<h2>${done.length ? `${done.length} queued, ${failed.length} couldn't start` : files.length > 1 ? "These Videos Couldn't Start" : "This Video Couldn't Start"}</h2>
    ${failed.map(([n, m]) => `<p><b>${esc(n)}</b>: ${esc(m)}</p>`).join("")}
    ${done.length ? `<a class="btn" href="#/library">Open the library</a> ` : ""}<span class="btn primary">Choose other videos</span>`;
}

// ------------------------------------------------------------------------------------ job view
async function jobView(id, nav) {
  let job;
  try { job = await api(`/api/jobs/${id}`); } catch (e) {
    if (stale(nav)) return;
    setTitle("Analysis Not Found");
    view.innerHTML = `<div class="empty"><h2>This Analysis Isn't Here</h2><p>${esc(e.message)}</p><a class="btn primary" href="#/library">Open the library</a></div>`;
    return;
  }
  if (stale(nav)) return;
  setTitle(job.name);
  if (RUNNING.includes(job.status)) return processingView(job);
  if (job.status === "done") return resultsView(job, nav);
  view.innerHTML = `<div class="err-box"><h2 class="h2">${job.status === "cancelled" ? "This Analysis Was Cancelled" : "This Analysis Didn't Finish"}</h2>
    <p>${esc(job.error || "It was stopped before the results were ready.")}</p>
    <div class="row"><button class="btn primary" id="retry">Run it again</button><button class="btn danger" id="del"><svg><use href="#i-trash"/></svg>Delete</button></div></div>`;
  $("#retry").onclick = (e) => busy(e.currentTarget, async () => { await api(`/api/jobs/${id}/retry`, { method: "POST" }); route(); });
  $("#del").onclick = () => removeJob(id);
}

function processingView(job) {
  const rerender = job.status === "rendering" || (job.version || 0) > 0;
  view.innerHTML = `
    <div class="proc">
      <div class="live" id="live"><img id="pv" alt="Live preview of the frames being analysed"><div class="scanline"></div></div>
      <aside class="panel">
        <h2>${rerender ? "Updating Overlay" : "Analysing Your Video"}</h2>
        <div class="bigpct" id="pct">0%</div>
        <div class="bar"><i id="pb" style="transform:scaleX(0)"></i></div>
        <dl class="facts">
          <div><dt>Speed</dt><dd id="fps">—</dd></div>
          <div><dt>Time Left</dt><dd id="eta">—</dd></div>
          <div><dt>Video</dt><dd id="vid">—</dd></div>
          <div><dt>Quality</dt><dd>${PRESETS.find((p) => p[0] === job.settings.quality)?.[1] || job.settings.quality}</dd></div>
        </dl>
        <ol class="steps" id="steps"><li data-s="queued">Wait for the GPU</li><li data-s="analysing">Find and track objects</li><li data-s="rendering">Draw overlays and encode</li><li data-s="done">Results ready</li></ol>
        <button class="btn danger" id="cancel" style="margin-top:1rem;width:100%"><svg><use href="#i-x"/></svg>Cancel</button>
      </aside>
    </div>`;
  const live = $("#live"), pv = $("#pv");
  const setH = () => live.style.setProperty("--h", live.clientHeight + "px");
  setH();
  const ro = new ResizeObserver(setH); ro.observe(live);
  let busy = false;
  const refresh = () => {
    if (busy) return;
    busy = true;
    const img = new Image();
    img.src = `/api/jobs/${job.id}/preview.jpg?t=${Date.now()}`;
    img.decode().then(() => (pv.src = img.src)).catch(() => {}).finally(() => (busy = false));
  };
  const order = ["queued", "analysing", "rendering", "done"];
  const apply = (m) => {
    $("#pct").textContent = Math.floor((m.progress || 0) * 100) + "%";
    $("#pb").style.transform = `scaleX(${m.progress || 0})`;
    $("#fps").textContent = m.fps_proc ? `${m.fps_proc.toFixed(0)} fps` : "—";
    $("#eta").textContent = m.status === "queued" ? (m.queue > 1 ? `${m.queue - 1} ahead` : "Starting") : m.eta != null ? fmtTime(m.eta) : "—";
    if (m.video) $("#vid").textContent = `${fmtTime(m.video.duration)} · ${m.video.height}p`;
    const k = order.indexOf(m.status === "uploading" ? "queued" : m.status);
    $$("#steps li").forEach((li, i) => { li.className = i < k ? "done" : i === k ? "now" : ""; });
  };
  apply(job);
  const tick = setInterval(refresh, 500);
  const es = new EventSource(`/api/jobs/${job.id}/events`);
  es.onmessage = (e) => {
    const m = JSON.parse(e.data);
    apply(m);
    if (m.status === "done") { es.close(); toast(rerender ? "Overlay updated" : "Analysis ready"); route(); }
    else if (["failed", "cancelled"].includes(m.status)) { es.close(); route(); }
  };
  $("#cancel").onclick = (e) => busy(e.currentTarget, async () => { await api(`/api/jobs/${job.id}/cancel`, { method: "POST" }); toast("Cancelling…"); });
  state.cleanup.push(() => { clearInterval(tick); es.close(); ro.disconnect(); });
}

async function resultsView(job, nav) {
  const stats = await api(`/api/jobs/${job.id}/stats`);
  if (stale(nav)) return;
  const v = job.video, ver = job.version || 1;
  const cont = new Set(stats.continuous ?? [...continuous()]);
  const counted = stats.objects.filter((o) => !cont.has(o.cls));   // track and road are never counted
  const objectsTotal = counted.length;
  const dominant = stats.per_class.slice().sort((a, b) => b.mean - a.mean)[0];
  const contRows = stats.order.filter((c) => cont.has(c));
  const hidden = new Set();
  view.innerHTML = `
    <div class="results">
      <div style="display:grid;gap:1.5rem;min-width:0">
        <div class="player">
          <div class="stage" id="stage" data-mode="overlay" style="--ar:${job.out_size ? job.out_size[0] + "/" + job.out_size[1] : "16/9"}">
            <video id="vo" src="/api/jobs/${job.id}/video/overlay?v=${ver}" preload="auto" playsinline></video>
            <video id="vs" class="under" preload="none" muted playsinline></video>
            <div class="handle" id="handle" tabindex="0" role="slider" aria-label="Compare position" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50"></div>
            <span class="tag l">Original</span><span class="tag r">Akshaa Infra</span>
          </div>
          <div class="controls">
            <button class="btn icon-btn" id="play" aria-label="Play"><svg><use href="#i-play"/></svg></button>
            <span class="time" id="time">0:00 / ${fmtTime(v.duration)}</span>
            <div class="scrub"><div class="heat" id="heat"></div><input type="range" id="scrub" min="0" max="1000" value="0" aria-label="Video position"></div>
            <div class="seg" id="mode" role="group" aria-label="View"><button data-m="overlay" aria-pressed="true">Overlay</button><button data-m="compare" aria-pressed="false">Compare</button><button data-m="original" aria-pressed="false">Original</button></div>
            <div class="seg speed" id="speed" role="group" aria-label="Playback speed"><button data-r="0.5">½×</button><button data-r="1" aria-pressed="true">1×</button><button data-r="2">2×</button></div>
            <button class="btn icon-btn" id="fs" aria-label="Full screen"><svg><use href="#i-full"/></svg></button>
          </div>
        </div>
        <section class="panel">
          <div class="row" style="justify-content:space-between;align-items:flex-start">
            <div><h2>Coverage Over Time</h2><p class="note">Share of the frame each class covers. Each row is scaled to its own peak. Click a moment to jump the video there.</p></div>
          </div>
          <div class="chips" id="legend" style="margin-bottom:.6rem"></div>
          <div class="apply-row" id="apply-row" hidden><span id="apply-note"></span><button class="btn primary sm" id="apply-ovl">Show only these classes in the video</button></div>
          <div style="height:.4rem"></div>
          <div id="sm"></div>
        </section>
        <section class="panel">
          <h2>Continuous Features</h2>
          <p class="note">${cap(contRows.map((c) => stats.classes[c].name).join(" and "))} run through the frame rather than appearing as separate things, so one length of them would be counted many times over. They are reported by presence instead: a solid block means the class is in that frame.</p>
          <div id="cont"></div>
        </section>
        <section class="panel">
          <div class="tabs" role="tablist"><button role="tab" aria-selected="true" data-t="classes">By Class</button><button role="tab" aria-selected="false" data-t="objects">Every Object (${objectsTotal.toLocaleString()})</button></div>
          <div id="tab"></div>
        </section>
      </div>
      <div class="side">
        <dl class="kpis">
          <div class="kpi"><dt>Video Length</dt><dd>${fmtTime(v.duration)}</dd></div>
          <div class="kpi"><dt>Objects Counted</dt><dd>${objectsTotal.toLocaleString()}</dd></div>
          <div class="kpi"><dt>Dominant Class</dt><dd style="font-size:var(--t-l)">${dominant.mean > 0 ? stats.classes[dominant.cls].name : "—"}</dd></div>
          <div class="kpi"><dt>Processed At</dt><dd>${job.analyse_seconds ? Math.round(v.frames / job.analyse_seconds) : "—"}<small>fps</small></dd></div>
        </dl>
        <section class="panel"><h2>Average Frame Share</h2><div id="share"></div></section>
        <section class="panel"><h2>Objects Found</h2><p class="note">Each object is counted once, however long it stays in view. Track and road are continuous, so they are shown by presence instead.</p><div id="bars"></div></section>
        <section class="panel">
          <h2>Report And Video</h2>
          <p class="note">One PDF holds every statistic, chart and reading from this analysis.</p>
          <div style="display:grid;gap:.5rem;margin-top:.8rem">
            <a class="btn primary" id="pdf" href="/api/jobs/${job.id}/report.pdf"><svg><use href="#i-down"/></svg>Download the PDF report</a>
            <a class="btn" href="/api/jobs/${job.id}/video/overlay?download=1&v=${ver}"><svg><use href="#i-down"/></svg>Download video with overlays</a>
            <button class="btn" id="restyle"><svg><use href="#i-brush"/></svg>Overlay Style</button>
            <button class="btn ghost danger" id="del"><svg><use href="#i-trash"/></svg>Delete this analysis</button>
          </div>
        </section>
      </div>
    </div>`;

  // ---- player
  const vo = $("#vo"), vs = $("#vs"), stage = $("#stage"), scrub = $("#scrub"), playB = $("#play");
  let srcLoaded = false;
  const needSrc = () => {
    if (srcLoaded) return;
    srcLoaded = true;
    vs.addEventListener("loadeddata", () => { vs.currentTime = vo.currentTime; vs.playbackRate = vo.playbackRate; if (!vo.paused) vs.play().catch(() => {}); }, { once: true });
    vs.src = `/api/jobs/${job.id}/video/source`; vs.preload = "auto";
  };
  const sync = () => { if (srcLoaded && Math.abs(vs.currentTime - vo.currentTime) > 0.08) vs.currentTime = vo.currentTime; };
  const toggle = () => (vo.paused ? vo.play().catch(() => {}) : vo.pause());
  vo.addEventListener("play", () => { playB.innerHTML = `<svg><use href="#i-pause"/></svg>`; playB.setAttribute("aria-label", "Pause"); if (srcLoaded) vs.play().catch(() => {}); loop(); });
  vo.addEventListener("pause", () => { playB.innerHTML = `<svg><use href="#i-play"/></svg>`; playB.setAttribute("aria-label", "Play"); if (srcLoaded) vs.pause(); sync(); });
  vo.addEventListener("seeked", () => { sync(); paint(); });
  vo.addEventListener("ratechange", () => { if (srcLoaded) vs.playbackRate = vo.playbackRate; });
  playB.onclick = toggle;
  stage.addEventListener("click", (e) => { if (e.target !== $("#handle")) toggle(); });
  let raf = 0, lastSync = 0;
  const paint = () => {
    const t = vo.currentTime, d = vo.duration || v.duration;
    scrub.value = (t / d) * 1000; rangeFill(scrub);
    $("#time").textContent = `${fmtTime(t)} / ${fmtTime(d)}`;
    sm?.setTime(t);
    pres?.setTime(t);
  };
  const loop = () => {
    cancelAnimationFrame(raf);
    const step = (now) => { paint(); if (now - lastSync > 500) { sync(); lastSync = now; } if (!vo.paused) raf = requestAnimationFrame(step); };
    raf = requestAnimationFrame(step);
  };
  scrub.oninput = () => { vo.currentTime = (scrub.value / 1000) * (vo.duration || v.duration); rangeFill(scrub); };
  const seek = (sec) => { vo.currentTime = sec; paint(); stage.scrollIntoView({ behavior: "smooth", block: "nearest" }); };
  $("#mode").onclick = (e) => {
    const m = e.target.dataset.m; if (!m) return;
    stage.dataset.mode = m;
    $$("#mode button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.m === m));
    if (m !== "overlay") { needSrc(); if (!vo.paused) vs.play().catch(() => {}); }
  };
  $("#speed").onclick = (e) => {
    const r = +e.target.dataset.r; if (!r) return;
    vo.playbackRate = r;
    $$("#speed button").forEach((b) => b.setAttribute("aria-pressed", +b.dataset.r === r));
  };
  $("#fs").onclick = () => (document.fullscreenElement ? document.exitFullscreen() : stage.requestFullscreen());
  const handle = $("#handle");
  const setCut = (p) => { p = Math.max(0, Math.min(100, p)); stage.style.setProperty("--cut", p + "%"); handle.setAttribute("aria-valuenow", Math.round(p)); };
  handle.addEventListener("pointerdown", (e) => {
    e.preventDefault(); handle.setPointerCapture(e.pointerId);
    const move = (ev) => { const r = stage.getBoundingClientRect(); setCut(((ev.clientX - r.left) / r.width) * 100); };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", () => handle.removeEventListener("pointermove", move), { once: true });
  });
  handle.addEventListener("keydown", (e) => { const cur = parseFloat(stage.style.getPropertyValue("--cut")) || 50; if (e.key === "ArrowLeft") setCut(cur - 5); if (e.key === "ArrowRight") setCut(cur + 5); });
  const keys = (e) => {
    // Space on a focused button or link must press that control, not also play/pause the video
    if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest("input, textarea, select, button, a, [role=slider], .drawer")) return;
    if (e.code === "Space") { e.preventDefault(); toggle(); }
    if (e.key === "ArrowRight" && e.target === document.body) vo.currentTime += 5;
    if (e.key === "ArrowLeft" && e.target === document.body) vo.currentTime -= 5;
  };
  document.addEventListener("keydown", keys);

  // ---- charts & tables
  heat($("#heat"), stats);
  let sm, pres;
  const redraw = () => {
    sm?.destroy();
    pres?.destroy();
    sm = smallMultiples($("#sm"), stats, { hidden, onSeek: seek });
    pres = presence($("#cont"), stats, { classes: contRows, onSeek: seek });
    share($("#share"), stats, { hidden });
    bars($("#bars"), stats, { hidden: new Set([...hidden, ...cont]) });  // never a count for continuous classes
    renderTab();
    paint();
  };
  // legend chips filter the charts and tables; "Show only these classes in the video" carries the choice to the video
  const legend = $("#legend");
  legend.innerHTML = stats.order.map((c) => `<button class="chip" data-c="${c}" aria-pressed="true"><i style="background:${stats.classes[c].color}"></i>${stats.classes[c].name}</button>`).join("");
  const vidHidden = new Set(job.settings.style.hidden || []);
  const same = () => hidden.size === vidHidden.size && [...hidden].every((c) => vidHidden.has(c));
  const syncApply = () => {
    const row = $("#apply-row"), n = stats.order.length - hidden.size;
    row.hidden = same() || n === 0;
    $("#apply-note").textContent = `The video draws ${stats.order.length - vidHidden.size} of ${stats.order.length} classes. Make it match the ${n} selected here?`;
  };
  // start the charts from what the video shows, so the two agree
  vidHidden.forEach((c) => hidden.add(c));
  $$(".chip", legend).forEach((b) => b.setAttribute("aria-pressed", !hidden.has(+b.dataset.c)));
  legend.onclick = (e) => {
    const b = e.target.closest(".chip"); if (!b) return;
    const c = +b.dataset.c;
    hidden.has(c) ? hidden.delete(c) : hidden.add(c);
    b.setAttribute("aria-pressed", !hidden.has(c));
    redraw(); syncApply();
  };
  $("#apply-ovl").onclick = (e) => busy(e.currentTarget, async () => {
    const style = { ...clone(job.settings.style), hidden: [...hidden].sort((a, b) => a - b) };
    await api(`/api/jobs/${job.id}/render`, { method: "POST", body: JSON.stringify({ style }) });
    toast("Redrawing the video with the classes you chose");
    route();
  });

  let tab = "classes", sort = { classes: ["objects", -1], objects: ["first", 1] }, shown = 300, objFilter = "all";
  $$(".tabs button").forEach((b) => (b.onclick = () => {
    tab = b.dataset.t;
    $$(".tabs button").forEach((x) => x.setAttribute("aria-selected", x === b));
    renderTab();
  }));
  function sortRows(rows, [k, dir]) { return rows.sort((a, b) => ((a[k] ?? -1) > (b[k] ?? -1) ? 1 : (a[k] ?? -1) < (b[k] ?? -1) ? -1 : 0) * dir); }
  function header(cols, key) {
    return `<tr>${cols.map(([k, n]) => `<th data-k="${k}" ${sort[key][0] === k ? `aria-sort="${sort[key][1] > 0 ? "ascending" : "descending"}"` : ""}>${n}</th>`).join("")}</tr>`;
  }
  function renderTab() {
    const host = $("#tab");
    const nm = (c) => `<span class="sw" style="background:${stats.classes[c].color}"></span>${stats.classes[c].name}`;
    if (tab === "classes") {
      const cols = [["cls", "Class"], ["objects", "Objects"], ["mean", "Avg Share"], ["peak", "Peak Share"], ["peak_t", "Peak At"], ["presence", "In View"], ["first", "First Seen"], ["per_frame", "Avg In Frame"]];
      const rows = sortRows(stats.per_class.filter((r) => !hidden.has(r.cls)).map((r) => ({ ...r })), sort.classes);
      host.innerHTML = `<div class="tbl-wrap"><table><thead>${header(cols, "classes")}</thead><tbody>${rows.map((r) => `<tr class="seek" data-t="${r.peak_t}" title="Jump to this class's peak">
        <td>${nm(r.cls)}</td><td>${cont.has(r.cls) ? `<span class="muted">continuous</span>` : r.objects.toLocaleString()}</td><td>${r.mean}%</td><td>${r.peak}%</td><td>${fmtTime(r.peak_t)}</td><td>${r.presence}%</td><td>${r.first == null ? "—" : fmtTime(r.first)}</td><td>${cont.has(r.cls) ? "—" : r.per_frame}</td></tr>`).join("")}</tbody></table></div>`;
    } else {
      const cols = [["id", "Object"], ["cls", "Class"], ["first", "First Seen"], ["last", "Last Seen"], ["seen", "Time In View"], ["peak", "Largest Size"]];
      let rows = counted.filter((o) => !hidden.has(o.cls) && (objFilter === "all" || o.cls === +objFilter));
      rows = sortRows(rows.slice(), sort.objects);
      host.innerHTML = `<div class="row" style="margin-bottom:.8rem"><label class="lbl" for="of">Show</label>
        <select class="input" id="of" style="width:auto;height:2.3rem"><option value="all">All classes</option>${stats.order.filter((c) => !cont.has(c) && stats.per_class[c].objects).map((c) => `<option value="${c}" ${objFilter == c ? "selected" : ""}>${stats.classes[c].name} (${stats.per_class[c].objects})</option>`).join("")}</select>
        <span class="lbl">${rows.length.toLocaleString()} objects · click a row to see it in the video</span></div>
        <div class="tbl-wrap"><table><thead>${header(cols, "objects")}</thead><tbody>${rows.slice(0, shown).map((o) => `<tr class="seek" data-t="${o.first}">
        <td>#${o.id}</td><td>${nm(o.cls)}</td><td>${fmtTime(o.first)}</td><td>${fmtTime(o.last)}</td><td>${o.seen.toFixed(1)} s</td><td>${o.peak}% of frame</td></tr>`).join("")}</tbody></table></div>
        ${rows.length > shown ? `<button class="btn" id="more" style="margin-top:.8rem">Show ${Math.min(300, rows.length - shown)} more</button>` : ""}`;
      $("#of").onchange = (e) => { objFilter = e.target.value; shown = 300; renderTab(); };
      $("#more") && ($("#more").onclick = () => { shown += 300; renderTab(); });
    }
    $$("th", host).forEach((th) => (th.onclick = () => {
      const k = th.dataset.k, cur = sort[tab];
      sort[tab] = [k, cur[0] === k ? -cur[1] : k === "cls" || k === "first" || k === "id" ? 1 : -1];
      renderTab();
    }));
    $$("tr.seek", host).forEach((tr) => (tr.onclick = () => { seek(+tr.dataset.t); vo.play().catch(() => {}); }));
  }
  redraw(); // once, now that the table state above exists
  syncApply();

  $("#restyle").onclick = () => openStyleDrawer(job);
  $("#del").onclick = () => removeJob(job.id);
  state.cleanup.push(() => { cancelAnimationFrame(raf); sm?.destroy(); pres?.destroy(); document.removeEventListener("keydown", keys); vo.pause(); vs.pause(); vo.removeAttribute("src"); vs.removeAttribute("src"); vo.load(); vs.load(); });
}

async function removeJob(id) {
  if (!confirm("Delete this analysis? The video, overlays and statistics are removed from this computer.")) return false;
  await api(`/api/jobs/${id}`, { method: "DELETE" });
  toast("Analysis deleted");
  if (location.hash === "#/library") route(); else location.hash = "#/library";
  return true;
}

// --------------------------------------------------------------------------- overlay style UI
function styleControls(host, style, onChange, outHeight) {
  const colors = style.colors;
  host.innerHTML = `
    <div class="set wide"><span class="t">Classes in the video</span><span class="d">Choose which classes are drawn. Every class is still counted in the charts and tables.</span><div class="ctl" id="ovl"></div></div>
    <div class="set"><span class="t">Fill strength</span><span class="d" id="op-v">${Math.round(style.opacity * 100)}%</span><div class="ctl" style="width:160px"><input type="range" id="op" min="0" max="0.9" step="0.01" value="${style.opacity}"></div></div>
    <div class="set"><span class="t">Outline</span><span class="d">Edge line around each object</span><div class="ctl"><div class="seg" id="ol">${[[0, "None"], [1, "Thin"], [2, "Medium"], [3, "Bold"]].map(([v, n]) => `<button data-v="${v}" aria-pressed="${+style.outline === v}">${n}</button>`).join("")}</div></div></div>
    <div class="set"><span class="t">Class names on large objects</span><span class="d">Labels skip small objects to keep the view clear</span><div class="ctl"><input type="checkbox" class="switch" id="lb" ${style.labels ? "checked" : ""}></div></div>
    <div class="set"><span class="t">Object numbers</span><span class="d">Matches the numbers in the object list</span><div class="ctl"><input type="checkbox" class="switch" id="ids" ${style.ids ? "checked" : ""}></div></div>
    ${outHeight !== undefined ? `<div class="set"><span class="t">Output size</span><span class="d">Smaller files encode faster</span><div class="ctl"><div class="seg" id="oh">${[[720, "720p"], [1080, "1080p"], [0, "Original"]].map(([v, n]) => `<button data-v="${v}" aria-pressed="${+outHeight === v}">${n}</button>`).join("")}</div></div></div>` : ""}
    <div class="set wide"><span class="t">Class colours</span>
      <div class="ctl colors">${state.me.order.map((c) => `<label><input type="color" data-c="${c}" value="${colors[c]}">${state.me.classes[c].name}</label>`).join("")}</div>
      <button class="btn ghost" id="reset-col" style="justify-self:start;margin-top:.4rem">Reset colours</button></div>`;
  const ovl = $("#ovl", host);
  overlayChips(ovl, style, onChange);
  const op = $("#op", host); rangeFill(op);
  op.oninput = () => { style.opacity = +op.value; rangeFill(op); $("#op-v", host).textContent = Math.round(op.value * 100) + "%"; onChange(); };
  $("#ol", host).onclick = (e) => { if (e.target.dataset.v == null) return; style.outline = +e.target.dataset.v; $$("#ol button", host).forEach((b) => b.setAttribute("aria-pressed", b === e.target)); onChange(); };
  $("#lb", host).onchange = (e) => { style.labels = e.target.checked; onChange(); };
  $("#ids", host).onchange = (e) => { style.ids = e.target.checked; onChange(); };
  $("#oh", host) && ($("#oh", host).onclick = (e) => { if (e.target.dataset.v == null) return; host.dataset.oh = e.target.dataset.v; $$("#oh button", host).forEach((b) => b.setAttribute("aria-pressed", b === e.target)); });
  $$("input[type=color]", host).forEach((i) => (i.oninput = () => { colors[i.dataset.c] = i.value; const sw = $(`.chip[data-c="${i.dataset.c}"] i`, ovl); if (sw) sw.style.background = i.value; onChange(); }));
  $("#reset-col", host).onclick = () => { state.me.classes.forEach((k) => (colors[k.id] = k.color)); $$("input[type=color]", host).forEach((i) => (i.value = colors[i.dataset.c])); onChange(); };
}

let sample;
async function stylePreview(canvas, style) {
  if (!sample) {
    const img = new Image(); img.src = "/static/img/sample.jpg"; await img.decode();
    sample = { img, polys: await (await fetch("/static/img/sample.json")).json() };
  }
  const { img, polys } = sample, W = img.naturalWidth, H = img.naturalHeight;
  canvas.width = W; canvas.height = H;
  const g = canvas.getContext("2d");
  const paint = () => {
    const hidden = new Set(style.hidden || []);
    g.globalAlpha = 1; g.drawImage(img, 0, 0);
    const path = (p) => { g.beginPath(); for (let i = 0; i < p.length; i += 2) g[i ? "lineTo" : "moveTo"](p[i] * W, p[i + 1] * H); g.closePath(); };
    for (const o of polys) { if (hidden.has(o.c)) continue; path(o.p); g.globalAlpha = style.opacity; g.fillStyle = style.colors[o.c]; g.fill(); }
    g.globalAlpha = 1;
    if (style.outline) for (const o of polys) { if (hidden.has(o.c)) continue; path(o.p); g.lineWidth = style.outline * 1.3; g.strokeStyle = style.colors[o.c]; g.stroke(); }
    if (style.labels || style.ids) {
      g.font = "600 13px 'Barlow Condensed', sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
      polys.forEach((o, k) => {
        if (hidden.has(o.c)) return;
        let xs = 0, ys = 0, n = o.p.length / 2, minx = 1, maxx = 0, miny = 1, maxy = 0;
        for (let i = 0; i < o.p.length; i += 2) { xs += o.p[i]; ys += o.p[i + 1]; minx = Math.min(minx, o.p[i]); maxx = Math.max(maxx, o.p[i]); miny = Math.min(miny, o.p[i + 1]); maxy = Math.max(maxy, o.p[i + 1]); }
        if ((maxx - minx) * (maxy - miny) < 0.008) return;
        const t = `${style.labels ? state.me.classes[o.c].name : ""}${style.ids ? ` #${k + 1}` : ""}`.trim();
        const x = (xs / n) * W, y = (ys / n) * H, w = g.measureText(t).width + 10;
        g.fillStyle = style.colors[o.c]; g.fillRect(x - w / 2, y - 10, w, 20); g.fillStyle = "#fff"; g.fillText(t, x, y + 1);
      });
    }
  };
  paint();
  return paint;
}

function closeDrawer() {
  $("#drawer").classList.remove("open"); $("#scrim").classList.remove("open"); $("#drawer").setAttribute("aria-hidden", "true");
}
function openStyleDrawer(job) {
  const d = $("#drawer"), style = clone(job.settings.style);
  d.innerHTML = `<div class="row" style="justify-content:space-between"><h2 class="h2">Overlay Style</h2><button class="btn icon-btn ghost" id="dx" aria-label="Close"><svg><use href="#i-x"/></svg></button></div>
    <div class="body"><canvas id="dpv" aria-label="Preview of the overlay style"></canvas><div id="dctl"></div></div>
    <div class="row"><button class="btn primary" id="dgo" style="flex:1">Update the video</button></div>
    <p class="note" style="margin:0">The objects are already found, so only the drawing is redone. This takes about as long as the video plays.</p>`;
  d.classList.add("open"); $("#scrim").classList.add("open"); d.setAttribute("aria-hidden", "false");
  let paint = () => {};
  stylePreview($("#dpv"), style).then((p) => (paint = p));
  const ctl = $("#dctl");
  styleControls(ctl, style, () => paint(), job.settings.out_height);
  $("#dx").onclick = closeDrawer; $("#scrim").onclick = closeDrawer;
  $("#dgo").onclick = (e) => busy(e.currentTarget, async () => {
    const oh = ctl.dataset.oh;
    await api(`/api/jobs/${job.id}/render`, { method: "POST", body: JSON.stringify({ style, out_height: oh == null ? undefined : +oh }) });
    closeDrawer(); route();
  });
  $("#dx").focus();
}

// ------------------------------------------------------------------------------------- library
const LIB_FILTERS = [
  ["all", "All", () => true],
  ["ready", "Ready", (j) => j.status === "done"],
  ["running", "Running", (j) => RUNNING.includes(j.status)],
  ["stopped", "Stopped", (j) => ["failed", "cancelled"].includes(j.status)],
];
async function libraryView(nav) {
  setTitle("Library");
  let timer = 0, last = "", jobs = [], filter = "all", query = "";
  state.cleanup.push(() => clearTimeout(timer));
  const chip = (j) => RUNNING.includes(j.status) && j.status !== "queued" && j.progress
    ? statusChip(j.status).replace("</span>", ` ${Math.floor(j.progress * 100)}%</span>`) : statusChip(j.status);
  const quality = (j) => PRESETS.find((p) => p[0] === j.settings.quality)?.[1] || "";
  const keep = (j) => {
    const q = query.trim().toLowerCase();
    if (q && !j.name.toLowerCase().includes(q)) return false;
    return (LIB_FILTERS.find((f) => f[0] === filter) || LIB_FILTERS[0])[2](j);
  };

  const card = (j) => {
    const run = RUNNING.includes(j.status);
    return `<a class="card" href="#/job/${j.id}">
      <div class="shot">
        ${j.video || j.status === "done"
          ? `<img src="/api/jobs/${j.id}/thumb.jpg" alt="" loading="lazy" onerror="this.replaceWith(Object.assign(document.createElement('div'),{className:'ph'}))">`
          : `<div class="ph"></div>`}
        ${j.video ? `<span class="dur">${fmtTime(j.video.duration)}</span>` : ""}
        <span class="open" aria-hidden="true"><svg><use href="#i-play"/></svg></span>
        ${run ? `<span class="cbar"><i style="transform:scaleX(${j.progress || 0})"></i></span>` : ""}
      </div>
      <div class="cmeta">
        <h3 title="${esc(j.name)}">${esc(j.name)}</h3>
        <p>${ago(j.created)}${j.video ? ` · ${j.video.width}×${j.video.height}` : ""}${quality(j) ? ` · ${quality(j)}` : ""}</p>
        <div class="crow">${chip(j)}
          <button class="btn icon-btn ghost danger" data-del="${j.id}" aria-label="Delete ${esc(j.name)}" title="Delete"><svg><use href="#i-trash"/></svg></button>
        </div>
      </div>
    </a>`;
  };

  // The grid redraws on its own, so typing in the search box never loses the cursor to a background refresh.
  const drawGrid = () => {
    const grid = $("#grid");
    if (!grid) return;
    const list = jobs.filter(keep);
    grid.innerHTML = list.length
      ? `<div class="lib">${list.map(card).join("")}</div>`
      : jobs.length
        ? `<div class="empty"><h2>Nothing Matches</h2><p>No analysis here is called “${esc(query)}”${filter === "all" ? "" : " with that status"}.</p><button class="btn" id="clear">Clear the filters</button></div>`
        : `<div class="empty"><h2>No Analyses Yet</h2><p>Analysed videos appear here with their overlays, charts and PDF report.</p><a class="btn primary" href="#/new">Analyse a video</a></div>`;
    $$("[data-del]", grid).forEach((b) => (b.onclick = (e) => { e.preventDefault(); e.stopPropagation(); removeJob(b.dataset.del); }));
    $("#clear") && ($("#clear").onclick = () => { query = ""; filter = "all"; $("#q").value = ""; drawTools(); drawGrid(); });
  };
  const drawTools = () => {
    $$("#filt button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === filter)));
    const ready = jobs.filter((j) => j.status === "done").length, run = jobs.filter((j) => RUNNING.includes(j.status)).length;
    $("#lib-count").textContent = jobs.length
      ? `${jobs.length} ${jobs.length === 1 ? "analysis" : "analyses"} · ${ready} ready${run ? ` · ${run} running` : ""}`
      : "Nothing here yet";
  };

  view.innerHTML = `
    <div class="lib-head">
      <div><h2>Your Analyses</h2><p class="note" id="lib-count">Loading…</p></div>
      <div class="lib-tools">
        <label class="search"><svg aria-hidden="true"><use href="#i-search"/></svg>
          <input id="q" type="search" placeholder="Search by name" aria-label="Search analyses by name"></label>
        <div class="seg" id="filt" role="group" aria-label="Filter by status">${LIB_FILTERS.map(([v, n]) => `<button data-v="${v}">${n}</button>`).join("")}</div>
        <a class="btn primary" href="#/new"><svg><use href="#i-plus"/></svg>New Analysis</a>
      </div>
    </div>
    <div id="grid"><div class="lib skeleton">${"<div class=\"card ghost\"></div>".repeat(3)}</div></div>`;
  $("#q").oninput = (e) => { query = e.target.value; drawGrid(); };
  $("#filt").onclick = (e) => { const v = e.target.dataset.v; if (!v) return; filter = v; drawTools(); drawGrid(); };

  const load = async () => {
    const fresh = await api("/api/jobs");
    if (stale(nav)) return;
    // redraw only when something visible changed, so thumbnails don't flicker on every refresh
    const sig = JSON.stringify(fresh.map((j) => [j.id, j.status, j.name, Math.floor((j.progress || 0) * 100), !!j.video]));
    if (sig !== last) {
      last = sig;
      jobs = fresh;
      drawTools();
      drawGrid();
    }
    if (fresh.some((j) => RUNNING.includes(j.status))) timer = setTimeout(() => load().catch(() => {}), 3000);
  };
  await load();
}

// ------------------------------------------------------------------------------------ settings
function settingsView() {
  setTitle("Settings");
  const p = clone(state.prefs), s = p.settings;
  view.innerHTML = `
    <div class="settings">
      <div class="set-list">
        <section class="panel"><h2>Appearance</h2>
          <div class="set"><span class="t">Theme</span><span class="d">Dark suits watching video; light suits printing tables</span><div class="ctl"><div class="seg" id="th"><button data-v="dark">Dark</button><button data-v="light">Light</button></div></div></div>
        </section>
        <section class="panel"><h2>Accessibility</h2><p class="note">These apply straight away and are saved on this computer, including for the sign-in page.</p>
          <div class="set"><span class="t">Text size</span><span class="d">Scales all text and controls</span><div class="ctl"><div class="seg" data-dk="text">${[["s", "Small"], ["m", "Default"], ["l", "Large"], ["xl", "Largest"]].map(([v, n]) => `<button data-v="${v}">${n}</button>`).join("")}</div></div></div>
          <div class="set"><span class="t">Contrast</span><span class="d">Makes secondary text and borders stronger</span><div class="ctl"><div class="seg" data-dk="contrast"><button data-v="normal">Standard</button><button data-v="more">Higher</button></div></div></div>
          <div class="set"><span class="t">Motion</span><span class="d">Reduce turns off animations and the moving scan line</span><div class="ctl"><div class="seg" data-dk="motion"><button data-v="system">Follow device</button><button data-v="reduce">Reduce</button></div></div></div>
          <div class="set"><span class="t">Logo intro on sign-in</span><span class="d">The animated logo shown before the sign-in page</span><div class="ctl"><div class="seg" data-dk="intro"><button data-v="always">Every visit</button><button data-v="once">Once per session</button><button data-v="off">Off</button></div></div></div>
        </section>
        <section class="panel"><h2>Analysis Defaults</h2><p class="note">Used for every new video. You can change them per video before it starts.</p>
          <div class="set wide"><span class="t">Quality</span><div class="ctl presets" id="q"></div></div>
          <div class="set"><span class="t">Detection confidence</span><span class="d" id="cf-v">Objects the model is less than ${Math.round(s.conf * 100)}% sure of are left out</span><div class="ctl" style="width:160px"><input type="range" id="cf" min="0.1" max="0.7" step="0.05" value="${s.conf}"></div></div>
          <div class="set"><span class="t">Analyse</span><span class="d">Frames per second of video the model looks at. Overlays follow the camera in between, so 10 a second looks smooth and is much faster.</span><div class="ctl"><div class="seg" id="st">${RATES.map(([v, t]) => `<button data-v="${v}">${t}</button>`).join("")}</div></div></div>
          <div class="set"><span class="t">Spot platforms as railway stations</span><span class="d">A long, narrow roof running alongside a track counts as a station</span><div class="ctl"><input type="checkbox" class="switch" id="sr" ${s.station_rule ? "checked" : ""}></div></div>
          <div class="set wide"><span class="t">Classes to find</span><div class="ctl chips" id="cls"></div></div>
        </section>
        <section class="panel"><h2>Output Video</h2>
          <div class="set"><span class="t">Size</span><span class="d">720p encodes fastest and makes the smallest files</span><div class="ctl"><div class="seg" id="oh">${[[720, "720p"], [1080, "1080p"], [0, "Original"]].map(([v, n]) => `<button data-v="${v}">${n}</button>`).join("")}</div></div></div>
          <div class="set"><span class="t">Keep the original sound</span><span class="d">Copies the audio track into the output video</span><div class="ctl"><input type="checkbox" class="switch" id="au" ${s.audio ? "checked" : ""}></div></div>
        </section>
        <section class="panel"><h2>Overlay Style</h2><p class="note">How objects are drawn on the video. The preview updates as you change it.</p><div id="sty"></div></section>
        <div class="row"><button class="btn primary" id="save">Save settings</button><button class="btn ghost" id="revert">Discard changes</button></div>
      </div>
      <aside class="panel preview"><h2>Style Preview</h2><p class="note">A frame from the validation set with your style applied.</p><canvas id="spv"></canvas></aside>
    </div>`;
  const pressed = (host, v) => $$("button", host).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v) === String(v)));
  const disp = window.akshaaDisplay, dv = disp.get();
  $$("[data-dk]").forEach((g) => {
    pressed(g, dv[g.dataset.dk]);
    g.onclick = (e) => { const v = e.target.dataset.v; if (!v) return; disp.set(g.dataset.dk, v); pressed(g, v); };
  });
  const th = $("#th"); pressed(th, p.theme);
  th.onclick = (e) => { if (!e.target.dataset.v) return; p.theme = e.target.dataset.v; pressed(th, p.theme); applyTheme(p.theme); };
  const q = $("#q");
  const dq = () => (q.innerHTML = PRESETS.map(([k, n, d]) => `<button class="preset" data-k="${k}" aria-pressed="${s.quality === k}"><b>${n}</b><span>${d}</span></button>`).join(""));
  dq(); q.onclick = (e) => { const b = e.target.closest(".preset"); if (b) { s.quality = b.dataset.k; dq(); } };
  const cf = $("#cf"); rangeFill(cf);
  cf.oninput = () => { s.conf = +cf.value; rangeFill(cf); $("#cf-v").textContent = `Objects the model is less than ${Math.round(s.conf * 100)}% sure of are left out`; };
  if (s.rate == null) s.rate = 10;
  const st = $("#st"); pressed(st, s.rate); st.onclick = (e) => { if (e.target.dataset.v != null) { s.rate = +e.target.dataset.v; pressed(st, s.rate); } };
  const oh = $("#oh"); pressed(oh, s.out_height); oh.onclick = (e) => { if (e.target.dataset.v != null) { s.out_height = +e.target.dataset.v; pressed(oh, s.out_height); } };
  $("#sr").onchange = (e) => (s.station_rule = e.target.checked);
  $("#au").onchange = (e) => (s.audio = e.target.checked);
  classChips($("#cls"), s.classes, (l) => (s.classes = l));
  let paint = () => {};
  stylePreview($("#spv"), s.style).then((f) => (paint = f));
  styleControls($("#sty"), s.style, () => paint());
  // save a copy: the controls keep editing `p`, and those later edits stay unsaved until Save is pressed again
  $("#save").onclick = (e) => busy(e.currentTarget, async () => { state.prefs = clone(p); await savePrefs(); toast("Settings saved"); });
  $("#revert").onclick = () => { applyTheme(state.prefs.theme); settingsView(); toast("Changes discarded"); };
  state.cleanup.push(() => applyTheme(state.prefs.theme));
}

boot().catch((e) => { if (e.message !== "signed out") view.innerHTML = `<div class="err-box">Akshaa Infra couldn't start: ${esc(e.message)}</div>`; });
