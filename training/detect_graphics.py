"""
Find frames with edited-in graphics (title cards, logos, on-screen text, drawn lines) so they can be
left out of the dataset. Uses SAM3 with a few text prompts and scores each frame.

  python detect_graphics.py                     # scores -> graphics_scores.csv + review sheet
  python detect_graphics.py --cut 0.6           # write excluded_frames.txt

A frame is excluded when
  * it comes from an EDITED video folder (--edited, default frames 1,2,3,5,6,8) and its SAM3 graphics score
    is >= --cut (title cards, red alignment lines + minimap, on-screen labels like "Railway Service Station"), or
  * it carries the small "Ch:- 153.9 KM" chainage box in the bottom-left corner (template match; SAM3 scores
    that tiny box low, so it gets its own check).
Raw-footage folders (4, 7, 9, 10, 11) never had overlays; their few high scores were red roofs / tracks.
Pick --cut by looking at graphics_review.jpg (frames sorted by score, highest first).
"""
import argparse, csv, json
from pathlib import Path

import cv2
import numpy as np
import torch

from sam3_label import detect_all, shrink

ROOT = Path(__file__).parent
from paths import BASE_MODELS, CONFIG, DATA, FULL_MODEL, MODELS, OUTPUTS, RESULTS, RUNS, TILE_MODEL
PROMPTS = ["text", "logo", "watermark", "red line"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(CONFIG / "manifest.csv"))
    ap.add_argument("--model", default=str(BASE_MODELS / "sam3.pt"))
    ap.add_argument("--raw", default=str(DATA / "sam3_raw/json"), help="only frames that have SAM3 labels")
    ap.add_argument("--scores", default=str(OUTPUTS / "graphics_scores.csv"))
    ap.add_argument("--cut", type=float, default=None)
    ap.add_argument("--edited", default="1,2,3,5,6,8", help="frame_N folders that come from edited videos")
    a = ap.parse_args()

    if a.cut is None:
        score_frames(a)
    rows = list(csv.DictReader(open(a.scores)))
    rows.sort(key=lambda r: -float(r["score"]))
    make_sheet(rows, OUTPUTS / "graphics_review.jpg")
    if a.cut is not None:
        edited = {f"f{x}" for x in a.edited.split(",")}
        ch = chainage_scores(rows, CONFIG / "ch_box_template.jpg")
        for r in rows:
            if ch[r["id"]] >= 0.4:
                r["what"], r["score"] = "chainage box", f'{ch[r["id"]]:.3f}'
        bad = [r for r in rows if r["what"] == "chainage box"
               or (r["id"].split("_")[0] in edited and float(r["score"]) >= a.cut)]
        Path(CONFIG / "excluded_frames.txt").write_text(
            f"# frames with graphics/text overlays (detect_graphics.py --cut {a.cut})\n"
            + "".join(f'{r["id"]} {float(r["score"]):.2f} {r["what"]}\n' for r in bad))
        print(f"{len(bad)} of {len(rows)} frames excluded -> excluded_frames.txt")


def score_frames(a):
    from ultralytics.models.sam import SAM3SemanticPredictor

    done = {p.stem for p in Path(a.raw).glob("*.json")}
    scored = {r["id"] for r in csv.DictReader(open(a.scores))} if Path(a.scores).exists() else set()
    rows = [r for r in csv.DictReader(open(a.manifest)) if r["id"] in done and r["id"] not in scored]
    print(f"{len(scored)} frames already scored, {len(rows)} to score", flush=True)
    if not rows:
        return
    pred = SAM3SemanticPredictor(overrides=dict(model=a.model, task="segment", mode="predict", conf=0.2,
                                                imgsz=1008, half=True, device=0, verbose=False))
    pred.setup_model(verbose=False)
    pred.model.set_classes(text=PROMPTS)
    pred.model.backbone.language_backbone.to("cpu")
    torch.cuda.empty_cache()
    new_file = not scored
    with open(a.scores, "a", newline="") as f:  # append: already-scored frames are kept
        w = csv.writer(f)
        if new_file:
            w.writerow(["id", "path", "score", "what"])
        for k, r in enumerate(rows):
            img = shrink(cv2.imread(r["path"]), 1280)
            best = {}
            for c, s, b, m in detect_all(pred, img, len(PROMPTS), 0.2, iou=0.6):
                best[PROMPTS[c]] = max(best.get(PROMPTS[c], 0), s)
            top = max(best.items(), key=lambda t: t[1]) if best else ("-", 0.0)
            w.writerow([r["id"], r["path"], f"{top[1]:.3f}", top[0]])
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(rows)}", flush=True)


def _corner(path):
    im = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    h, w = im.shape
    c = cv2.resize(im[int(h * 0.90):, : int(w * 0.22)], (176, 40), interpolation=cv2.INTER_AREA)
    e = cv2.Sobel(c.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3).ravel()
    return (e - e.mean()) / (e.std() + 1e-6)


def chainage_scores(rows, template):
    """Correlation of each frame's bottom-left corner with the 'Ch:- xxx KM' box (1.0 = same)."""
    if not Path(template).exists():  # cut the template from a frame known to carry the box
        src = next(r["path"] for r in rows if r["id"] == "f1_00070")
        cv2.imwrite(str(template), cv2.imread(src))
    t = _corner(template)
    return {r["id"]: float((_corner(r["path"]) * t).mean()) for r in rows}


def make_sheet(rows, out, n=48, cols=8, tw=240):
    th = tw * 9 // 16
    tiles = []
    for r in rows[:n]:
        im = cv2.resize(cv2.imread(r["path"]), (tw, th))
        cv2.rectangle(im, (0, 0), (tw, 18), (0, 0, 0), -1)
        cv2.putText(im, f'{float(r["score"]):.2f} {r["what"]} {r["id"]}', (3, 13), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    tiles += [np.zeros((th, tw, 3), np.uint8)] * (-len(tiles) % cols)
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))


if __name__ == "__main__":
    main()
