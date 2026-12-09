"""
Review sheets for SAM3 labels.

  python review_labels.py            -> review/class_<id>_<name>.jpg  (one sheet per class)

Each class sheet has two rows of crops around individual detections:
  top row    : highest-scoring detections  (what SAM3 is sure about)
  bottom row : detections just above the class threshold (where false positives live)
Raise a class's threshold in classes.json if the bottom row is mostly wrong.
"""
import argparse, glob, json, random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
from paths import BASE_MODELS, CONFIG, DATA, FULL_MODEL, MODELS, OUTPUTS, RESULTS, RUNS, TILE_MODEL
TILE = 260


def crop_tile(path, det, cache):
    if path not in cache:
        if len(cache) > 40:
            cache.clear()
        img = cv2.imread(path)
        s = 1280 / max(img.shape[:2])
        cache[path] = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    img = cache[path]
    H, W = img.shape[:2]
    vis = img.copy()
    for p in det["polys"]:
        pts = (np.array(p).reshape(-1, 2) * [W, H]).astype(np.int32)
        ov = vis.copy()
        cv2.fillPoly(ov, [pts], (0, 255, 255))
        vis = cv2.addWeighted(ov, 0.35, vis, 0.65, 0)
        cv2.polylines(vis, [pts], True, (0, 255, 255), 2)
    x1, y1, x2, y2 = det["box"][0] * W, det["box"][1] * H, det["box"][2] * W, det["box"][3] * H
    side = max(x2 - x1, y2 - y1) * 1.6 + 40
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = min(side, H, W)
    x0 = int(np.clip(cx - side / 2, 0, W - side))
    y0 = int(np.clip(cy - side / 2, 0, H - side))
    t = cv2.resize(vis[y0:y0 + int(side), x0:x0 + int(side)], (TILE, TILE))
    cv2.rectangle(t, (0, 0), (TILE, 22), (0, 0, 0), -1)
    cv2.putText(t, f'{det["score"]:.2f}  {Path(path).parent.name}/{Path(path).stem}', (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(DATA / "sam3_raw/json"))
    ap.add_argument("--out", default=str(OUTPUTS / "review"))
    ap.add_argument("--classes", default=str(CONFIG / "sam3_prompts.json"), help="SAM3 prompt list (raw class ids)")
    ap.add_argument("--min-score", type=float, default=0.15)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()

    cfg = json.load(open(a.classes))["classes"]
    names = [c["class_name"] for c in cfg]
    thr = [max(c["threshold"] / 100, a.min_score) for c in cfg]
    per = defaultdict(list)
    for f in glob.glob(str(Path(a.raw) / "*.json")):
        d = json.load(open(f))
        for x in d["dets"]:
            if x["score"] >= thr[x["cls"]] and x["area"] <= 0.85:
                per[x["cls"]].append((x["score"], d["path"], x))
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    rng, cache = random.Random(0), {}
    for c, n in enumerate(names):
        items = sorted(per[c], key=lambda t: -t[0])
        blank = np.full((TILE, TILE, 3), 40, np.uint8)
        # top: best detections from different frames; bottom: random sample just above threshold
        top, seen = [], set()
        for s, p, x in items:
            if p not in seen:
                top.append((p, x)); seen.add(p)
            if len(top) == a.n:
                break
        border = [(p, x) for s, p, x in items if s < thr[c] + 0.10]
        border = rng.sample(border, min(a.n, len(border)))
        rows = []
        for label, group in (("most confident", top), (f"just above threshold {thr[c]:.2f}", border)):
            tiles = [crop_tile(p, x, cache) for p, x in group] + [blank] * (a.n - len(group))
            bar = np.full((26, TILE * a.n, 3), 25, np.uint8)
            cv2.putText(bar, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
            rows += [bar, np.hstack(tiles)]
        head = np.full((34, TILE * a.n, 3), 0, np.uint8)
        cv2.putText(head, f"{c}: {n}   ({len(items)} detections >= {thr[c]:.2f})", (6, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out / f"class_{c:02d}_{n.replace(' ', '_')}.jpg"), np.vstack([head] + rows),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{n:26s} {len(items):7d} detections")


if __name__ == "__main__":
    main()
