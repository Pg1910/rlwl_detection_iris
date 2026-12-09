"""Build the login hero (raw + segmented frame) and the style-preview sample from a validation frame."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # app/
import cv2, numpy as np
from engine import KIT, REPO, COLORS, DEFAULT_SETTINGS, FULL_WEIGHTS, draw
sys.path.insert(0, str(KIT))
from ultralytics import YOLO

OUT = Path(__file__).resolve().parent.parent / "static/img"
m = YOLO(str(FULL_WEIGHTS))
for name, fid in [("hero", sys.argv[1]), ("sample", sys.argv[2])]:
    img = cv2.imread(str(REPO / "data/dataset_full/images/val" / f"{fid}.jpg"))
    img = cv2.resize(img, (1600, round(1600 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
    r = m.predict(img, imgsz=1024, conf=0.25, half=True, verbose=False)[0]
    dets = [(c, -1, 1.0, p.astype(np.int32)) for p, c in zip(r.masks.xy, r.boxes.cls.int().tolist()) if len(p) >= 3]
    if name == "hero":
        cv2.imwrite(str(OUT / "hero_raw.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        style = dict(DEFAULT_SETTINGS["style"], labels=False, opacity=0.5, outline=2)
        cv2.imwrite(str(OUT / "hero_seg.jpg"), draw(img, dets, style), [cv2.IMWRITE_JPEG_QUALITY, 80])
    else:
        small = cv2.resize(img, (960, round(960 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / "sample.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 82])
        H, W = img.shape[:2]
        polys = [dict(c=c, p=[round(float(v), 4) for v in (cv2.approxPolyDP(q.reshape(-1, 1, 2), 2, True).reshape(-1, 2) / [W, H]).ravel()])
                 for c, _, _, q in dets]
        (OUT / "sample.json").write_text(json.dumps(polys))
    print(name, fid, len(dets), "objects")
