"""
Run the trained YOLO26-seg model on images, a folder or a video, with the railway-station rule.

  python infer.py path/to/video.mp4                 # -> infer_out/video.mp4 with masks drawn
  python infer.py path/to/folder --save-txt         # overlays + YOLO-format predictions per image
  python infer.py frame.jpg --imgsz 1024            # bigger input: better buildings/trees/water/poles

Default input size is 896 (use --imgsz 1280 with the tile-trained model): the 640-trained model scores higher at 896 (mask mAP50-95 0.238 vs 0.226) at
almost the same speed on the RTX 3050.

Railway-station rule
--------------------
SAM3 station labels were too messy to learn from (whole rail yards, toll gantries), so the model rarely
finds stations. A platform roof seen from the air is a long, narrow building running alongside the
track, so a predicted BUILDING becomes a RAILWAY STATION when
  * its rotated box is long and thin    (long / short side >= --st-aspect),
  * it is long                           (long side >= --st-len x frame width),
  * a predicted railway track lies within --st-near x frame width of it, and
  * that nearby track runs parallel to it (angle difference <= --st-angle degrees).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
from paths import BASE_MODELS, CONFIG, DATA, FULL_MODEL, MODELS, OUTPUTS, RESULTS, RUNS, TILE_MODEL
COLORS = [(0, 0, 255), (128, 128, 128), (0, 165, 255), (0, 200, 0), (255, 0, 255), (0, 255, 255),
          (255, 255, 0), (255, 0, 0), (147, 20, 255)]
VIDEO = {".mp4", ".avi", ".mov", ".mkv"}


def _angle(vx, vy):
    return np.degrees(np.arctan2(vy, vx)) % 180


def station_rule(polys, classes, shape, track=0, building=2, station=5,
                 aspect=2.5, min_len=0.05, near=0.03, max_angle=15.0, work=640):
    """Return a copy of `classes` with qualifying buildings changed to `station`."""
    classes = list(classes)
    if track not in classes or building not in classes:
        return classes
    H, W = shape
    s = work / W
    h, w = max(1, round(H * s)), work
    tmask = np.zeros((h, w), np.uint8)
    for p, c in zip(polys, classes):
        if c == track and len(p) >= 3:
            cv2.fillPoly(tmask, [(p * s).astype(np.int32)], 1)
    if not tmask.any():
        return classes
    r = max(1, round(near * w))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    for i, (p, c) in enumerate(zip(polys, classes)):
        if c != building or len(p) < 3:
            continue
        q = (p * s).astype(np.int32)
        (_, _), (bw, bh), _ = cv2.minAreaRect(q)
        long, short = max(bw, bh), max(1.0, min(bw, bh))
        if long / short < aspect or long < min_len * w:
            continue
        bm = np.zeros((h, w), np.uint8)
        cv2.fillPoly(bm, [q], 1)
        ys, xs = np.nonzero(cv2.dilate(bm, kernel) & tmask)
        if len(xs) < 20:
            continue
        # direction of the building's long axis and of the track pieces next to it
        vx, vy, _, _ = cv2.fitLine(q.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        tx, ty, _, _ = cv2.fitLine(np.stack([xs, ys], 1).astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        d = abs(_angle(vx, vy) - _angle(tx, ty))
        if min(d, 180 - d) <= max_angle:
            classes[i] = station
    return classes


def draw(img, polys, classes, names, ruled=()):
    out, ov = img.copy(), img.copy()
    for i, (p, c) in enumerate(zip(polys, classes)):
        if len(p) < 3:
            continue
        q = p.astype(np.int32)
        col = COLORS[c % len(COLORS)]
        cv2.fillPoly(ov, [q], col)
        cv2.polylines(out, [q], True, (255, 255, 255) if i in ruled else col, 3 if i in ruled else 2)
    out = cv2.addWeighted(ov, 0.4, out, 0.6, 0)
    for i, n in enumerate(names.values()):
        cv2.rectangle(out, (8, 8 + i * 22), (26, 26 + i * 22), COLORS[i % len(COLORS)], -1)
        cv2.putText(out, n, (32, 23 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def predict(model, img, a):
    r = model.predict(img, imgsz=a.imgsz, conf=a.conf, half=True, verbose=False, retina_masks=False)[0]
    if r.masks is None:
        return [], [], set()
    polys = [p for p in r.masks.xy]
    classes = r.boxes.cls.int().tolist()
    if not a.no_station_rule:
        new = station_rule(polys, classes, img.shape[:2], aspect=a.st_aspect, min_len=a.st_len,
                           near=a.st_near, max_angle=a.st_angle)
        ruled = {i for i, (x, y) in enumerate(zip(classes, new)) if x != y}
        return polys, new, ruled
    return polys, classes, set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="image, folder of images, or video")
    ap.add_argument("--weights", default=str(FULL_MODEL))
    ap.add_argument("--imgsz", type=int, default=896)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default=str(OUTPUTS / "infer"))
    ap.add_argument("--save-txt", action="store_true", help="also write YOLO-seg predictions per image")
    ap.add_argument("--no-station-rule", action="store_true")
    ap.add_argument("--st-aspect", type=float, default=2.5)
    ap.add_argument("--st-len", type=float, default=0.05)
    ap.add_argument("--st-near", type=float, default=0.03)
    ap.add_argument("--st-angle", type=float, default=15.0)
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.weights)
    names = model.names
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(a.source)

    if src.suffix.lower() in VIDEO:
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        wr = None
        while True:
            ok, img = cap.read()
            if not ok:
                break
            polys, classes, ruled = predict(model, img, a)
            frame = draw(img, polys, classes, names, ruled)
            if wr is None:
                wr = cv2.VideoWriter(str(out / f"{src.stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     frame.shape[1::-1])
            wr.write(frame)
        cap.release()
        if wr:
            wr.release()
        print(f"wrote {out / (src.stem + '.mp4')}")
        return

    files = sorted(src.glob("*.jpg")) + sorted(src.glob("*.png")) if src.is_dir() else [src]
    for f in files:
        img = cv2.imread(str(f))
        polys, classes, ruled = predict(model, img, a)
        cv2.imwrite(str(out / f"{f.stem}.jpg"), draw(img, polys, classes, names, ruled),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        if a.save_txt:
            H, W = img.shape[:2]
            (out / f"{f.stem}.txt").write_text("".join(
                f"{c} " + " ".join(f"{v:.5f}" for v in (p / [W, H]).ravel()) + "\n"
                for p, c in zip(polys, classes) if len(p) >= 3))
    print(f"{len(files)} images -> {out}")


if __name__ == "__main__":
    main()
