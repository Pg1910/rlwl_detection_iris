// Akshaa Infra charts: plain SVG, no library. Colour follows the class (fixed, validated palette);
// text always uses text tokens. Every chart has a hover layer; time charts are linked to the video.

const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, parent) => {
  const n = document.createElementNS(NS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  parent && parent.appendChild(n);
  return n;
};
export const fmtTime = (s) => {
  s = Math.max(0, s || 0);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = Math.floor(s % 60);
  const mmss = `${m}:${String(r).padStart(2, "0")}`;
  return h ? `${h}:${mmss.padStart(5, "0")}` : mmss;
};
const pct = (v) => (v >= 10 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : v.toFixed(2)) + "%";

const tip = () => document.getElementById("tip");
export function showTip(x, y, html) {
  const t = tip();
  t.innerHTML = html;
  t.style.display = "block";
  const w = t.offsetWidth, h = t.offsetHeight;
  t.style.left = Math.min(window.innerWidth - w - 12, x + 16) + "px";
  t.style.top = Math.max(8, Math.min(window.innerHeight - h - 8, y - h / 2)) + "px";
}
export const hideTip = () => (tip().style.display = "none");

/**
 * Coverage over time as small multiples: one row per class, shared time axis, each row scaled to its
 * own peak (printed on the right) so thin classes like poles stay readable.
 */
export function smallMultiples(host, stats, { hidden = new Set(), onSeek } = {}) {
  host.innerHTML = "";
  const { t, coverage } = stats.timeline;
  const dur = stats.duration || t[t.length - 1] || 1;
  const wrap = document.createElement("div");
  wrap.className = "sm";
  host.appendChild(wrap);
  const per = Object.fromEntries(stats.per_class.map((p) => [p.cls, p]));
  const rows = [];
  for (const c of stats.order) {
    const cls = stats.classes[c], ys = coverage[c], peak = Math.max(...ys, 0);
    const row = document.createElement("div");
    row.className = "sm-row" + (hidden.has(c) ? " off" : "");
    row.innerHTML = `<div class="nm"><i style="background:${cls.color}"></i><span>${cls.name}</span></div><div class="plot"></div>
      <div class="val">${peak > 0 ? pct(per[c].mean) : "—"}<small>${peak > 0 ? "peak " + pct(peak) : "not seen"}</small></div>`;
    wrap.appendChild(row);
    rows.push({ row, c, ys, peak, plot: row.querySelector(".plot") });
  }

  const draw = () => {
    const W = rows[0].plot.clientWidth || 400, H = 36;
    for (const r of rows) {
      r.plot.innerHTML = "";
      const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", "aria-hidden": "true" }, r.plot);
      el("line", { x1: 0, x2: W, y1: H - 0.5, y2: H - 0.5, stroke: "var(--line)", "stroke-width": 1 }, svg);
      if (!r.peak) continue;
      const col = stats.classes[r.c].color;
      let d = "";
      r.ys.forEach((v, i) => {
        const x = (t[i] / dur) * W, y = H - 1 - (v / r.peak) * (H - 4);
        d += (i ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1);
      });
      el("path", { d: d + `L${W} ${H - 1}L0 ${H - 1}Z`, fill: col, "fill-opacity": 0.18 }, svg);
      el("path", { d, fill: "none", stroke: col, "stroke-width": 2, "stroke-linejoin": "round", "vector-effect": "non-scaling-stroke" }, svg);
    }
    place();
  };

  // shared hover layer, crosshair and video playhead span all rows
  const hit = document.createElement("div"), line = document.createElement("div"), play = document.createElement("div");
  hit.className = "sm-hit"; line.className = "sm-line"; play.className = "sm-play";
  wrap.append(hit, line, play);
  const place = () => {
    const a = rows[0].plot.getBoundingClientRect(), b = wrap.getBoundingClientRect();
    for (const n of [hit, line, play]) { n.style.left = a.left - b.left + "px"; }
    hit.style.width = a.width + "px";
  };
  const idxAt = (sec) => {
    let lo = 0, hi = t.length - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; t[m] < sec ? (lo = m + 1) : (hi = m); }
    return lo;
  };
  const secAt = (ev) => {
    const r = hit.getBoundingClientRect();
    return Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)) * dur;
  };
  hit.addEventListener("pointermove", (ev) => {
    const s = secAt(ev), i = idxAt(s), r = hit.getBoundingClientRect();
    line.style.display = "block";
    line.style.transform = `translateX(${ev.clientX - r.left}px)`;
    let html = `<h4>${fmtTime(s)} · share of frame</h4>`;
    for (const c of stats.order) {
      if (!rows.find((x) => x.c === c).peak) continue;
      const cl = stats.classes[c];
      html += `<div><i style="background:${cl.color}"></i>${cl.name}<b>${pct(coverage[c][i])}</b></div>`;
    }
    showTip(ev.clientX, ev.clientY, html + `<div style="color:var(--text-3);margin-top:.3rem">Click to jump the video here</div>`);
  });
  hit.addEventListener("pointerleave", () => { line.style.display = "none"; hideTip(); });
  hit.addEventListener("click", (ev) => onSeek && onSeek(secAt(ev)));

  const ro = new ResizeObserver(() => requestAnimationFrame(draw));
  ro.observe(wrap);
  draw();
  return {
    setTime(sec) { play.style.transform = `translateX(${(sec / dur) * hit.clientWidth}px)`; },
    destroy() { ro.disconnect(); },
  };
}

/**
 * Presence over time for the continuous classes (railway track, road). They run through the frame rather
 * than appearing as separate things, so one length of track would be counted many times over. Instead each
 * moment of the video is shown as present or not, with a live reading of the frame the video is on.
 */
export function presence(host, stats, { classes = [], onSeek } = {}) {
  host.innerHTML = "";
  const { t, coverage } = stats.timeline;
  const dur = stats.duration || t[t.length - 1] || 1;
  if (!classes.length) return { setTime() {}, destroy() {} };
  const wrap = document.createElement("div");
  wrap.className = "pres";
  host.appendChild(wrap);
  const N = 240;  // blocks across the strip; one per ~2 px at full width
  const idxAt = (sec) => Math.max(0, Math.min(t.length - 1, Math.round((sec / dur) * (t.length - 1))));
  const rows = [];
  for (const c of classes) {
    const cls = stats.classes[c], ys = coverage[c], p = stats.per_class[c];
    let blocks = "";
    for (let k = 0; k < N; k++) {
      const a = Math.floor((k / N) * ys.length), b = Math.max(a + 1, Math.floor(((k + 1) / N) * ys.length));
      let on = false;
      for (let i = a; i < b && !on; i++) on = ys[i] > 0;
      blocks += `<i${on ? ` style="background:${cls.color}"` : ' class="off"'}></i>`;
    }
    const row = document.createElement("div");
    row.className = "pres-row";
    row.innerHTML = `<div class="nm"><i style="background:${cls.color}"></i><span>${cls.name}</span></div>
      <div class="strip" tabindex="0" role="img" aria-label="${cls.name} is in view for ${p.presence}% of the video">${blocks}<b class="ph"></b></div>
      <div class="val"><b class="now">—</b><small>${p.presence}% of frames</small></div>`;
    wrap.appendChild(row);
    const strip = row.querySelector(".strip");
    const secAt = (ev) => {
      const r = strip.getBoundingClientRect();
      return Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)) * dur;
    };
    strip.addEventListener("pointermove", (ev) => {
      const sec = secAt(ev), on = ys[idxAt(sec)] > 0;
      showTip(ev.clientX, ev.clientY, `<h4>${fmtTime(sec)}</h4><div><i style="background:${cls.color}"></i>${cls.name}<b>${on ? "In frame" : "Not in frame"}</b></div>
        <div style="color:var(--text-3);margin-top:.3rem">Click to jump the video here</div>`);
    });
    strip.addEventListener("pointerleave", hideTip);
    strip.addEventListener("click", (ev) => onSeek && onSeek(secAt(ev)));
    rows.push({ ys, ph: row.querySelector(".ph"), now: row.querySelector(".now") });
  }
  return {
    setTime(sec) {
      const i = idxAt(sec), x = `${Math.max(0, Math.min(100, (sec / dur) * 100))}%`;
      for (const r of rows) {
        r.ph.style.left = x;
        const on = r.ys[i] > 0;
        if (r.now.dataset.on !== String(on)) {
          r.now.dataset.on = String(on);
          r.now.textContent = on ? "In frame" : "Not in frame";
        }
      }
    },
    destroy() { host.innerHTML = ""; },
  };
}

/** Horizontal bars: unique objects per class, sorted, value at the bar end. */
export function bars(host, stats, { hidden = new Set() } = {}) {
  host.innerHTML = "";
  const rows = stats.per_class.filter((p) => !hidden.has(p.cls)).sort((a, b) => b.objects - a.objects);
  const max = Math.max(1, ...rows.map((r) => r.objects));
  const box = document.createElement("div");
  box.className = "bars";
  for (const r of rows) {
    const cl = stats.classes[r.cls];
    const row = document.createElement("div");
    row.className = "brow";
    row.innerHTML = `<div class="nm">${cl.name}</div><div class="track"><div class="b" style="width:${(r.objects / max) * 82}%;background:${cl.color}"></div><span class="v">${r.objects.toLocaleString()}</span></div>`;
    row.addEventListener("pointermove", (ev) => showTip(ev.clientX, ev.clientY,
      `<h4>${cl.name}</h4><div>Different objects<b>${r.objects.toLocaleString()}</b></div><div>Average in view<b>${r.per_frame}</b></div><div>First seen<b>${r.first == null ? "—" : fmtTime(r.first)}</b></div>`));
    row.addEventListener("pointerleave", hideTip);
    box.appendChild(row);
  }
  host.appendChild(box);
}

/** 100% bar: average share of the frame each class covers (the rest is unlabelled ground). */
export function share(host, stats, { hidden = new Set() } = {}) {
  const items = stats.order.map((c) => ({ c, v: stats.per_class[c].mean })).filter((x) => x.v > 0 && !hidden.has(x.c));
  const other = Math.max(0, 100 - items.reduce((a, x) => a + x.v, 0));
  host.innerHTML = `<div class="share" role="img" aria-label="Average share of the frame by class">${items
    .map((x) => `<i data-c="${x.c}" style="flex-grow:${x.v};background:${stats.classes[x.c].color}"></i>`).join("")}<i style="flex-grow:${other};background:var(--s3)"></i></div>
    <div class="share-legend">${items.map((x) => `<span><i style="background:${stats.classes[x.c].color}"></i>${stats.classes[x.c].name}<b>${pct(x.v)}</b></span>`).join("")}
    <span><i style="background:var(--s3)"></i>Other ground<b>${pct(other)}</b></span></div>`;
  host.querySelectorAll(".share i[data-c]").forEach((n) => {
    const c = +n.dataset.c;
    n.addEventListener("pointermove", (ev) => showTip(ev.clientX, ev.clientY, `<h4>${stats.classes[c].name}</h4><div>Average share of frame<b>${pct(stats.per_class[c].mean)}</b></div>`));
    n.addEventListener("pointerleave", hideTip);
  });
}

/** Scrubber background: which class dominates each moment of the video. */
export function heat(host, stats) {
  const { t, coverage } = stats.timeline, n = Math.min(120, t.length);
  let html = "";
  for (let k = 0; k < n; k++) {
    const i = Math.floor((k / n) * t.length);
    let best = -1, bv = 0;
    for (const c of stats.order) if (coverage[c][i] > bv) { bv = coverage[c][i]; best = c; }
    html += `<i style="background:${best < 0 ? "var(--s3)" : stats.classes[best].color};opacity:.55"></i>`;
  }
  host.innerHTML = html;
}
