"""
Step 2: turn SAM3 raw detections (sam3_raw/json) into YOLO-seg label files for the TRAINING classes.

SAM3 was prompted with the 16 names in sam3_prompts.json; the raw JSON class ids refer to that list.
classes.json holds the training classes; each lists the SAM3 prompts it is made from
("sam3_sources", with that prompt's own score threshold). Prompts not used by any class are dropped,
several prompts can merge into one class (river + lake + small pond -> water body).

Rules (cheap to re-run, tune freely):
  * score >= the source prompt's threshold
  * drop near full-frame masks (SAM3 sometimes paints the whole image at low score)
  * overlapping masks that compete for the same pixels keep only the higher score:
      - same training class coming from different prompts (a lake also called "river")
      - classes in one GROUP (a roof called both "building" and "complex")
  * frames listed in excluded_frames.txt (graphics / title cards) get no label file
  * touching tree masks are merged into canopy regions (--merge), tiny specks dropped

  python build_labels.py                    # -> labels/<id>.txt
  python build_labels.py --review 40        # also draw the final labels on 40 frames -> labels_review/
"""
import argparse, glob, json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
from paths import BASE_MODELS, CONFIG, DATA, FULL_MODEL, MODELS, OUTPUTS, RESULTS, RUNS, TILE_MODEL
# classes that compete for the same pixels; within a group the EARLIER name wins (more specific first),
# because the generic "building" usually scores higher on the same roof
GROUPS = [["railway station", "complex", "building"]]
GRID = (320, 180)  # raster size for overlap tests


def raster(polys):
    m = np.zeros(GRID[::-1], np.uint8)
    for p in polys:
        cv2.fillPoly(m, [(np.array(p).reshape(-1, 2) * GRID).astype(np.int32)], 1)
    return m.astype(bool)


def load_excluded(path):
    p = Path(path)
    if not p.exists():
        return set()
    return {ln.split()[0] for ln in p.read_text().splitlines() if ln.strip() and not ln.startswith("#")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(DATA / "sam3_raw/json"))
    ap.add_argument("--out", default=str(DATA / "labels"))
    ap.add_argument("--classes", default=str(CONFIG / "classes.json"))
    ap.add_argument("--prompts", default=str(CONFIG / "sam3_prompts.json"))
    ap.add_argument("--exclude", default=str(CONFIG / "excluded_frames.txt"))
    ap.add_argument("--max-area", type=float, default=0.85, help="drop masks covering more of the frame")
    ap.add_argument("--overlap", type=float, default=0.6, help="intersection / smaller mask")
    ap.add_argument("--merge", nargs="*", default=["tree"],
                    help="classes whose touching instances become one region (canopy); pass --merge to disable")
    ap.add_argument("--merge-min-area", type=float, default=0.0003, help="drop merged regions smaller than this")
    ap.add_argument("--review", type=int, default=0)
    a = ap.parse_args()

    prompts = [c["class_name"] for c in json.load(open(a.prompts))["classes"]]
    classes = json.load(open(a.classes))["classes"]
    names = [c["class_name"] for c in classes]
    # raw prompt id -> (training class id, threshold)
    remap = {}
    for ci, c in enumerate(classes):
        for src, thr in c["sam3_sources"].items():
            remap[prompts.index(src)] = (ci, thr / 100)
    group_of = {names.index(n): gi for gi, g in enumerate(GROUPS) for n in g if n in names}
    rank = {names.index(n): r for g in GROUPS for r, n in enumerate(g) if n in names}
    merged = {ci for ci, c in enumerate(classes) if len(c["sam3_sources"]) > 1}
    excluded = load_excluded(a.exclude)
    names_cache.update(enumerate(names))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.txt"):
        old.unlink()
    files = sorted(glob.glob(str(Path(a.raw) / "*.json")))
    kept, dropped, imgs_with = Counter(), Counter(), Counter()
    review = set(files[:: max(1, len(files) // a.review)][: a.review]) if a.review else set()
    n_frames = 0
    for f in files:
        d = json.load(open(f))
        if d["id"] in excluded:
            dropped["excluded frame"] += 1
            continue
        n_frames += 1
        dets = []
        for x in d["dets"]:
            if x["cls"] not in remap:
                dropped["removed class"] += 1
                continue
            ci, thr = remap[x["cls"]]
            if x["score"] < thr:
                dropped["low score"] += 1
            elif x["area"] > a.max_area:
                dropped["full frame"] += 1
            else:
                dets.append(dict(x, cls=ci, src=x["cls"]))

        dets.sort(key=lambda x: -x["score"])
        masks, alive = [None] * len(dets), [True] * len(dets)
        for i in range(len(dets)):
            if not alive[i]:
                continue
            ci = dets[i]["cls"]
            for j in range(i + 1, len(dets)):
                cj = dets[j]["cls"]
                compete = (ci == cj and ci in merged and dets[i]["src"] != dets[j]["src"]) or \
                          (ci != cj and ci in group_of and group_of.get(cj) == group_of[ci])
                if not alive[j] or not compete:
                    continue
                masks[i] = raster(dets[i]["polys"]) if masks[i] is None else masks[i]
                masks[j] = raster(dets[j]["polys"]) if masks[j] is None else masks[j]
                small = max(1, min(masks[i].sum(), masks[j].sum()))
                if (masks[i] & masks[j]).sum() / small > a.overlap:
                    loser = j if ci == cj or rank[ci] < rank[cj] else i
                    alive[loser] = False
                    dropped["overlap"] += 1
                    if loser == i:
                        break
        dets = [x for x, ok in zip(dets, alive) if ok]
        for cname in a.merge:
            dets = merge_regions(dets, names.index(cname), d["width"], d["height"], a.merge_min_area, dropped)

        lines =[f'{x["cls"]} ' + " ".join(f"{v:.5f}" for v in p) for x in dets for p in x["polys"]]
        (out / f'{d["id"]}.txt').write_text("\n".join(lines) + ("\n" if lines else ""))
        for x in dets:
            kept[x["cls"]] += 1
        for c in {x["cls"] for x in dets}:
            imgs_with[c] += 1
        if f in review:
            draw_review(d, dets, names, OUTPUTS / "labels_review")

    print(f"{n_frames} frames labelled -> {out}  (excluded {len(excluded)} listed frames)")
    print(f"dropped detections: {dict(dropped)}")
    print(f"{'class':20s} {'instances':>10s} {'frames':>7s}")
    for i, n in enumerate(names):
        print(f"{i:2d} {n:17s} {kept[i]:10d} {imgs_with[i]:7d}")


def merge_regions(dets, ci, width, height, min_area, dropped, max_side=1280):
    """Union all masks of class ci, close small gaps, and return one det per connected region.

    Dense tree canopy otherwise becomes 100+ touching instances per frame, which blows up YOLO's
    label-assignment memory (batch x objects x anchors) on a 4 GB card and adds little information.
    """
    from mask_to_yolo import mask_to_yolo_lines

    parts = [x for x in dets if x["cls"] == ci]
    if not parts:
        return dets
    s = max_side / max(width, height)
    W, H = round(width * s), round(height * s)
    m = np.zeros((H, W), np.uint8)
    for x in parts:
        for p in x["polys"]:
            cv2.fillPoly(m, [(np.array(p).reshape(-1, 2) * [W, H]).astype(np.int32)], 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    lines = mask_to_yolo_lines(m, ci, min_area=min_area * W * H, epsilon=0.0015)
    merged = []
    for ln in lines:
        poly = [float(v) for v in ln.split()[1:]]
        xs, ys = poly[0::2], poly[1::2]
        merged.append(dict(cls=ci, score=max(x["score"] for x in parts), polys=[poly],
                           box=[min(xs), min(ys), max(xs), max(ys)], area=0.0))
    dropped[f"merged into {names_cache.get(ci, ci)} regions"] += len(parts) - len(merged)
    return [x for x in dets if x["cls"] != ci] + merged


names_cache = {}


def draw_review(d, dets, names, folder):
    from sam3_label import overlay, shrink

    folder.mkdir(exist_ok=True)
    img = shrink(cv2.imread(d["path"]), 1280)
    cv2.imwrite(str(folder / f'{d["id"]}.jpg'), overlay(img, dets, names), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
