"""
The single Akshaa Infra deliverable: one PDF per analysis, holding every statistic, chart and output the
person needs. Built with matplotlib (already a dependency) so nothing new has to be installed.

Continuous classes (railway track, road) run through the frame instead of appearing as separate things, so
they are reported by presence per frame, never by a count.
"""
from __future__ import annotations

import io
import textwrap
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.transforms import Affine2D, Bbox, TransformedBbox

from engine import CLASSES, CONTINUOUS

# print palette: dark ink on paper, accent from the app's brand
INK = "#0a2730"
INK_2 = "#3d5c63"
INK_3 = "#7c9aa0"
LINE = "#c2d7d6"
PAPER = "#ffffff"
TILE = "#f3faf9"
ACCENT = "#2a9f9a"
A4 = (8.27, 11.69)
# watermark: share of the page width, opacity on paper, opacity over a photograph, draw order
WM_WIDTH, WM_ALPHA, WM_PHOTO_ALPHA, WM_Z = 0.46, 0.07, 0.16, 30
MARGIN = 0.62 / A4[0]          # left/right margin in figure units
WIDTH = 1 - 2 * MARGIN

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "text.color": INK,
    "axes.edgecolor": LINE,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_3,
    "ytick.color": INK_3,
    "figure.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "pdf.fonttype": 42,        # real text in the PDF, so it can be searched and copied
})


# --------------------------------------------------------------------------------------- helpers
def fmt_time(s: float) -> str:
    s = max(0, int(round(s or 0)))
    h, m, r = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{r:02d}" if h else f"{m}:{r:02d}"


def pct(v: float) -> str:
    return f"{v:.0f}%" if v >= 10 else f"{v:.1f}%" if v >= 1 else f"{v:.2f}%"


def _colors(job, stats) -> dict:
    """The colours the overlays were drawn with, so the report matches the video."""
    out = {c["id"]: c["color"] for c in stats["classes"]}
    for k, v in (job.get("settings", {}).get("style", {}).get("colors") or {}).items():
        try:
            out[int(k)] = v
        except (TypeError, ValueError):
            pass
    return out


def _frame(job_dir: Path, stats) -> np.ndarray | None:
    """A representative frame with the overlays drawn, taken from the busiest moment of the video."""
    try:
        import cv2
    except Exception:
        return None
    t = stats["timeline"]["t"]
    cov = np.array(stats["timeline"]["coverage"], dtype=float)
    at = float(t[int(cov.sum(0).argmax())]) if len(t) else 0.0
    for src, seek in ((job_dir / "overlay.mp4", at), (job_dir / "source.mp4", at)):
        if not src.exists():
            continue
        cap = cv2.VideoCapture(str(src))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, seek * 1000)
            ok, f = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_MSEC, 0)
                ok, f = cap.read()
            if ok:
                return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
    thumb = job_dir / "thumb.jpg"
    if thumb.exists():
        return cv2.cvtColor(cv2.imread(str(thumb)), cv2.COLOR_BGR2RGB)
    return None


def _width(fig, text: str, **kw) -> float:
    """Width of a piece of text in figure units, so two-colour lines never overlap."""
    t = fig.text(0, 0, text, **kw)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width
    t.remove()
    return w


BRAND = Path(__file__).parent / "static/img/brand"
_logo_cache: tuple | None = None


def _logo() -> tuple:
    """The Akshaa mark and wordmark as one matplotlib path, read from the brand outlines the app already
    ships (tools/make_logo.py writes them). Vector, so the watermark stays crisp at any zoom."""
    global _logo_cache
    if _logo_cache is None:
        box, d = (BRAND / "logo_d.txt").read_text().splitlines()[:2]
        x0, y0, w, h = (float(v) for v in box.split())
        verts, codes = [], []
        for sub in d.split("M"):            # "M x,y x,y ... Z" per closed contour
            pts = [p for p in sub.replace("Z", " ").split() if "," in p]
            if len(pts) < 3:
                continue
            xy = [tuple(float(v) for v in p.split(",")) for p in pts]
            verts += xy + [xy[0]]
            codes += [MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 1) + [MPath.CLOSEPOLY]
        _logo_cache = (MPath(verts, codes), (x0, y0, w, h))
    return _logo_cache


def _logo_patch(fig: plt.Figure, color: str, alpha: float, clip: tuple | None = None) -> PathPatch:
    path, (x0, y0, w, h) = _logo()
    sx = WM_WIDTH / w
    sy = sx * (A4[0] / A4[1])               # figure units are square-normalised: undo the page's aspect
    tr = (Affine2D().translate(-(x0 + w / 2), -(y0 + h / 2)).scale(sx, -sy).translate(0.5, 0.5))
    patch = PathPatch(tr.transform_path(path), facecolor=color, edgecolor="none", alpha=alpha,
                      transform=fig.transFigure, zorder=WM_Z)
    if clip is not None:
        patch.set_clip_box(TransformedBbox(Bbox.from_extents(*clip), fig.transFigure))
        patch.set_clip_on(True)
    fig.add_artist(patch)
    return patch


def _watermark(fig: plt.Figure, photo: tuple | None = None):
    """The logo, very faint and centred, over the whole page. It sits above the content, not behind it, so
    it reads the same on every page. Where a photograph covers part of it, that part is repeated in white
    instead of ink, so the mark carries across the picture in one piece."""
    if photo is None:
        _logo_patch(fig, INK, WM_ALPHA)
        return
    _logo_patch(fig, INK, WM_ALPHA, clip=(0, 0, 1, photo[1]))       # the paper below the photo
    _logo_patch(fig, PAPER, WM_PHOTO_ALPHA, clip=photo)             # and the part lying on the photo


def _page(title: str, sub: str = "", watermark: bool = True) -> plt.Figure:
    fig = plt.figure(figsize=A4)
    if watermark:
        _watermark(fig)
    fig.text(MARGIN, 0.962, "AKSHAA", fontsize=15, fontweight="bold", color=INK, va="center")
    fig.text(MARGIN + _width(fig, "AKSHAA ", fontsize=15, fontweight="bold"), 0.962, "INFRA",
             fontsize=15, fontweight="bold", color=ACCENT, va="center")
    fig.text(1 - MARGIN, 0.962, title.upper(), fontsize=9.5, fontweight="bold", color=INK_2, ha="right", va="center")
    fig.add_artist(plt.Line2D([MARGIN, 1 - MARGIN], [0.948, 0.948], color=LINE, lw=1))
    if sub:
        fig.text(MARGIN, 0.934, sub, fontsize=8.5, color=INK_3, va="top")
    return fig


def _foot(fig: plt.Figure, page: int, pages: int, name: str):
    fig.add_artist(plt.Line2D([MARGIN, 1 - MARGIN], [0.045, 0.045], color=LINE, lw=1))
    fig.text(MARGIN, 0.032, f"Iris Aerial Innovations Pvt. Ltd.  ·  {name}", fontsize=7.5, color=INK_3, va="center")
    fig.text(1 - MARGIN, 0.032, f"Page {page} of {pages}", fontsize=7.5, color=INK_3, ha="right", va="center")


def _tile(fig, x, y, w, h, label, value, unit=""):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                  facecolor=TILE, edgecolor=LINE, lw=1, transform=fig.transFigure, zorder=0))
    fig.text(x + 0.016, y + h - 0.013, label.upper(), fontsize=7.2, color=INK_3, va="top", fontweight="bold")
    fig.text(x + 0.016, y + 0.013, value, fontsize=16, color=INK, va="bottom", fontweight="bold")
    if unit:
        fig.text(x + 0.020 + _width(fig, value, fontsize=16, fontweight="bold"), y + 0.016, unit,
                 fontsize=8.5, color=INK_2, va="bottom")


def _heading(fig, y, text, note=""):
    fig.text(MARGIN, y, text, fontsize=12.5, fontweight="bold", color=INK, va="top")
    if note:
        fig.text(MARGIN, y - 0.016, note, fontsize=8, color=INK_3, va="top")


# ----------------------------------------------------------------------------------------- pages
def _cover(pdf, job, stats, cols, name, pages):
    v = job.get("video") or {}
    per = {p["cls"]: p for p in stats["per_class"]}
    cont = set(stats.get("continuous") or CONTINUOUS)
    counted = [p for p in stats["per_class"] if p["cls"] not in cont]
    objects = sum(1 for o in stats["objects"] if o["cls"] not in cont)
    present = [c for c in stats["order"] if per[c]["presence"] > 0]
    quality = {"fast": "Fast", "balanced": "Balanced", "detail": "Detail"}.get(job.get("settings", {}).get("quality"), "—")

    fig = _page("Survey Report", watermark=False)
    fig.text(MARGIN, 0.918, name, fontsize=20, fontweight="bold", color=INK, va="top")
    made = datetime.fromtimestamp(job.get("finished") or job.get("created") or 0)
    meta = f"{fmt_time(v.get('duration', 0))} of footage  ·  {v.get('width', '?')}×{v.get('height', '?')}  ·  " \
           f"{v.get('fps', 0):.0f} fps  ·  {quality} quality  ·  Report made {made:%d %b %Y, %H:%M}"
    fig.text(MARGIN, 0.896, meta, fontsize=8.5, color=INK_3, va="top")

    # ---- representative frame
    img = _frame(Path(job["_dir"]), stats)
    top = 0.878
    _watermark(fig, (MARGIN, top - WIDTH * img.shape[0] / img.shape[1] * (A4[0] / A4[1]), 1 - MARGIN, top)
               if img is not None else None)
    if img is not None:
        h = WIDTH * img.shape[0] / img.shape[1] * (A4[0] / A4[1])
        ax = fig.add_axes([MARGIN, top - h, WIDTH, h])
        ax.imshow(img)
        ax.set_axis_off()
        ax.text(0.012, 0.03, "Overlays as drawn on the output video", transform=ax.transAxes, fontsize=7.5,
                color="#ffffff", va="bottom",
                bbox=dict(facecolor="#0a2730", edgecolor="none", alpha=0.72, pad=3))
        top -= h + 0.028

    # ---- key numbers
    gap, cw = 0.014, (WIDTH - 3 * 0.014) / 4
    th = 0.062
    _tile(fig, MARGIN, top - th, cw, th, "Footage", fmt_time(v.get("duration", 0)))
    _tile(fig, MARGIN + (cw + gap), top - th, cw, th, "Objects counted", f"{objects:,}")
    _tile(fig, MARGIN + 2 * (cw + gap), top - th, cw, th, "Classes present", f"{len(present)}", f"of {len(CLASSES)}")
    _tile(fig, MARGIN + 3 * (cw + gap), top - th, cw, th, "Frames analysed", f"{stats.get('analysed', 0):,}")
    top -= th + 0.035

    # ---- continuous features: presence only, never a count
    _heading(fig, top, "Continuous Features",
             "Track and road run through the frame, so only their presence is reported, never a count.")
    top -= 0.042
    rows = [c for c in stats["order"] if c in cont]
    bh = 0.03
    for c in rows:
        p = per[c]
        fig.add_artist(FancyBboxPatch((MARGIN, top - bh), WIDTH, bh, boxstyle="round,pad=0,rounding_size=0.01",
                                      facecolor=TILE, edgecolor=LINE, lw=1, transform=fig.transFigure, zorder=0))
        fig.add_artist(Rectangle((MARGIN + 0.014, top - bh / 2 - 0.005), 0.012, 0.0085, facecolor=cols[c],
                                 edgecolor="none", transform=fig.transFigure))
        fig.text(MARGIN + 0.034, top - bh / 2, stats["classes"][c]["name"].title(), fontsize=9.5, color=INK, va="center")
        seen = p["presence"] > 0
        fig.text(MARGIN + 0.20, top - bh / 2, "Present in the footage" if seen else "Not present", fontsize=9,
                 color=ACCENT if seen else INK_3, va="center", fontweight="bold")
        bx, bw = MARGIN + 0.44, WIDTH - 0.60
        fig.add_artist(Rectangle((bx, top - bh / 2 - 0.006), bw, 0.012, facecolor="#e4efee", edgecolor="none",
                                 transform=fig.transFigure))
        fig.add_artist(Rectangle((bx, top - bh / 2 - 0.006), bw * p["presence"] / 100, 0.012, facecolor=cols[c],
                                 edgecolor="none", transform=fig.transFigure))
        fig.text(1 - MARGIN - 0.004, top - bh / 2, f"{p['presence']:.1f}% of frames", fontsize=8.5, color=INK_2,
                 ha="right", va="center")
        top -= bh + 0.008
    top -= 0.024

    # ---- average share of the frame
    _heading(fig, top, "Average Frame Share", "How much of an average frame each class covers.")
    top -= 0.05
    items = [(c, per[c]["mean"]) for c in stats["order"] if per[c]["mean"] > 0]
    other = max(0.0, 100 - sum(v for _, v in items))
    ax = fig.add_axes([MARGIN, top - 0.028, WIDTH, 0.028])
    left = 0.0
    for c, val in items + [(None, other)]:
        ax.barh(0, val, left=left, height=1, color=cols[c] if c is not None else "#dbe8e7", edgecolor=PAPER, lw=1.2)
        left += val
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.5)
    ax.set_axis_off()
    top -= 0.045
    cells = items + [(None, other)]
    for k, (c, val) in enumerate(cells):
        x = MARGIN + (k % 3) * (WIDTH / 3)
        y = top - (k // 3) * 0.021
        fig.add_artist(Rectangle((x, y - 0.004), 0.011, 0.008, facecolor=cols[c] if c is not None else "#dbe8e7",
                                 edgecolor="none", transform=fig.transFigure))
        nm = stats["classes"][c]["name"].title() if c is not None else "Other Ground"
        fig.text(x + 0.019, y, nm, fontsize=8.5, color=INK_2, va="center")
        fig.text(x + WIDTH / 3 - 0.03, y, pct(val), fontsize=8.5, color=INK, va="center", ha="right", fontweight="bold")

    _foot(fig, 1, pages, name)
    pdf.savefig(fig)
    plt.close(fig)


def _timeline(pdf, stats, cols, name, pages):
    fig = _page("Coverage Over Time", "Share of the frame each class covers through the video. Each row is scaled to "
                                      "its own peak, so thin classes stay readable.")
    t = np.array(stats["timeline"]["t"], dtype=float)
    cov = np.array(stats["timeline"]["coverage"], dtype=float)
    dur = stats.get("duration") or (t[-1] if len(t) else 1)
    order = list(stats["order"])
    per = {p["cls"]: p for p in stats["per_class"]}
    n = len(order)
    top, bottom = 0.905, 0.42
    rh = (top - bottom) / n
    for k, c in enumerate(order):
        y = top - (k + 1) * rh
        ax = fig.add_axes([MARGIN + 0.17, y, WIDTH - 0.28, rh * 0.74])
        ys = cov[c]
        peak = float(ys.max()) if len(ys) else 0.0
        ax.fill_between(t, 0, ys, color=cols[c], alpha=0.2, lw=0)
        ax.plot(t, ys, color=cols[c], lw=1.1)
        ax.set_xlim(0, dur)
        ax.set_ylim(0, max(peak * 1.12, 1e-6))
        ax.set_yticks([])
        ax.set_xticks([])
        for sp in ("top", "left", "right"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(LINE)
        fig.add_artist(Rectangle((MARGIN, y + rh * 0.3), 0.011, 0.008, facecolor=cols[c], edgecolor="none",
                                 transform=fig.transFigure))
        fig.text(MARGIN + 0.019, y + rh * 0.34, stats["classes"][c]["name"].title(), fontsize=8.5, color=INK,
                 va="center")
        fig.text(1 - MARGIN, y + rh * 0.42, pct(per[c]["mean"]) if peak > 0 else "—", fontsize=8.5, color=INK,
                 ha="right", va="center", fontweight="bold")
        fig.text(1 - MARGIN, y + rh * 0.18, f"peak {pct(peak)}" if peak > 0 else "not seen", fontsize=7.2,
                 color=INK_3, ha="right", va="center")
    # shared time axis
    ax = fig.add_axes([MARGIN + 0.17, bottom - 0.022, WIDTH - 0.28, 0.001])
    ax.set_xlim(0, dur)
    ax.set_yticks([])
    for sp in ("top", "left", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ticks = np.linspace(0, dur, 7)
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt_time(x) for x in ticks], fontsize=7.5)
    ax.tick_params(length=0, pad=2)

    # ---- presence strips for the continuous classes
    cont = [c for c in stats["order"] if c in set(stats.get("continuous") or CONTINUOUS)]
    y = bottom - 0.075
    _heading(fig, y, "Presence Per Frame",
             "Where track and road are visible in the frame. Solid means present at that moment.")
    y -= 0.055
    for c in cont:
        ax = fig.add_axes([MARGIN + 0.17, y - 0.03, WIDTH - 0.315, 0.03])
        seen = cov[c] > 0
        ax.fill_between(t, 0, 1, where=seen, step="mid", color=cols[c], lw=0)
        ax.set_xlim(0, dur)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_xticks([])
        for sp in ax.spines.values():
            sp.set_color(LINE)
        fig.add_artist(Rectangle((MARGIN, y - 0.019), 0.011, 0.008, facecolor=cols[c], edgecolor="none",
                                 transform=fig.transFigure))
        fig.text(MARGIN + 0.019, y - 0.015, stats["classes"][c]["name"].title(), fontsize=8.5, color=INK, va="center")
        share = 100 * float(seen.mean()) if len(seen) else 0.0
        fig.text(1 - MARGIN, y - 0.015, f"{share:.1f}% of frames", fontsize=8, color=INK_2, ha="right", va="center")
        y -= 0.052
    _foot(fig, 2, pages, name)
    pdf.savefig(fig)
    plt.close(fig)


def _tables(pdf, stats, cols, name, pages):
    cont = set(stats.get("continuous") or CONTINUOUS)
    per = {p["cls"]: p for p in stats["per_class"]}
    fig = _page("Objects And Statistics")

    # ---- objects per class (continuous classes excluded by design)
    rows = sorted([p for p in stats["per_class"] if p["cls"] not in cont], key=lambda r: -r["objects"])
    _heading(fig, 0.912, "Different Objects Found",
             "Each object is counted once, however long it stays in view. Track and road are not counted.")
    h = 0.028 * max(1, len(rows))
    ax = fig.add_axes([MARGIN + 0.17, 0.845 - h, WIDTH - 0.19, h])
    ys = np.arange(len(rows))[::-1]
    ax.barh(ys, [r["objects"] for r in rows], color=[cols[r["cls"]] for r in rows], height=0.62)
    top = max(1, max((r["objects"] for r in rows), default=1))
    for y, r in zip(ys, rows):
        ax.text(r["objects"] + top * 0.012, y, f"{r['objects']:,}", va="center", fontsize=8.5, color=INK,
                fontweight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels([stats["classes"][r["cls"]]["name"].title() for r in rows], fontsize=8.5, color=INK)
    ax.set_xlim(0, top * 1.16)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)

    # ---- full class table
    y = 0.845 - h - 0.07
    _heading(fig, y, "Every Class In Detail",
             "Share of frame is the area a class covers; in view is the share of analysed frames it appears in.")
    y -= 0.05
    head = ["Class", "Objects", "Avg Share", "Peak Share", "Peak At", "In View", "First Seen", "Avg In Frame"]
    widths = [0.215, 0.10, 0.10, 0.105, 0.09, 0.09, 0.105, 0.135]
    xs, acc = [], MARGIN
    for w in widths:
        xs.append(acc)
        acc += w * WIDTH / sum(widths)
    cw = [w * WIDTH / sum(widths) for w in widths]

    def row(vals, yy, bold=False, color=INK):
        for k, (vx, w, val) in enumerate(zip(xs, cw, vals)):
            ha = "left" if k == 0 else "right"
            fig.text(vx if k == 0 else vx + w - 0.006, yy, val, fontsize=7.8, color=color, va="center", ha=ha,
                     fontweight="bold" if bold else "normal")

    row(head, y, bold=True, color=INK_2)
    fig.add_artist(plt.Line2D([MARGIN, 1 - MARGIN], [y - 0.012, y - 0.012], color=LINE, lw=1))
    y -= 0.028
    for c in stats["order"]:
        p = per[c]
        fig.add_artist(Rectangle((MARGIN, y - 0.004), 0.009, 0.008, facecolor=cols[c], edgecolor="none",
                                 transform=fig.transFigure))
        vals = [
            "   " + stats["classes"][c]["name"].title(),
            "continuous" if c in cont else f"{p['objects']:,}",
            pct(p["mean"]), pct(p["peak"]), fmt_time(p["peak_t"]),
            f"{p['presence']:.1f}%",
            "—" if p["first"] is None else fmt_time(p["first"]),
            "—" if c in cont else f"{p['per_frame']:.2f}",
        ]
        row(vals, y)
        fig.add_artist(plt.Line2D([MARGIN, 1 - MARGIN], [y - 0.014, y - 0.014], color="#e8f1f0", lw=0.8))
        y -= 0.026

    y -= 0.02
    fig.text(MARGIN, y, "How to read this report", fontsize=9.5, fontweight="bold", color=INK, va="top")
    note = ("Every figure comes from the frames Akshaa Infra analysed in this video. Railway track and road are "
            "continuous features: one length of track can be seen as many separate pieces, so counting them would "
            "mislead. They are reported by presence instead — whether they are in the frame, and for how much of "
            "the footage. All other classes are counted once per object, however long it stays in view.")
    fig.text(MARGIN, y - 0.016, textwrap.fill(note, 112), fontsize=8, color=INK_2, va="top", linespacing=1.6)
    _foot(fig, 3, pages, name)
    pdf.savefig(fig)
    plt.close(fig)


def build(job: dict, job_dir: Path, stats: dict) -> bytes:
    """Return the finished PDF for one analysis."""
    job = dict(job)
    job["_dir"] = str(job_dir)
    name = job.get("name") or "Survey video"
    cols = _colors(job, stats)
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        _cover(pdf, job, stats, cols, name, 3)
        _timeline(pdf, stats, cols, name, 3)
        _tables(pdf, stats, cols, name, 3)
        d = pdf.infodict()
        d["Title"] = f"{name} — Akshaa Infra survey report"
        d["Author"] = "Iris Aerial Innovations Pvt. Ltd."
        d["Subject"] = "Aerial infrastructure segmentation report"
        d["Creator"] = "Akshaa Infra"
    return buf.getvalue()
