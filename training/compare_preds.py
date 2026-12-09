"""Side-by-side: SAM3 label (left) vs YOLO prediction (right) on val frames; plus speed/VRAM test.
  python compare_preds.py --weights ../models/akshaa_full.pt
"""
import argparse, time
from pathlib import Path
import cv2, numpy as np, torch
from ultralytics import YOLO

ROOT = Path(__file__).parent
from paths import BASE_MODELS, CONFIG, DATA, FULL_MODEL, MODELS, OUTPUTS, RESULTS, RUNS, TILE_MODEL

def draw_label(img, txt, names):
    h, w = img.shape[:2]; out = img.copy(); ov = img.copy()
    for ln in Path(txt).read_text().splitlines():
        v = ln.split(); c = int(v[0])
        p = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
        col = COLORS[c % len(COLORS)]
        cv2.fillPoly(ov, [p], col); cv2.polylines(out, [p], True, col, 2)
    return cv2.addWeighted(ov, 0.4, out, 0.6, 0)

COLORS = [(0,0,255),(128,128,128),(0,165,255),(0,200,0),(255,0,255),(0,255,255),(255,255,0),(255,0,0),(147,20,255)]

def legend(img, names):
    for i, n in enumerate(names.values()):
        cv2.rectangle(img, (8, 8 + i*22), (26, 26 + i*22), COLORS[i % len(COLORS)], -1)
        cv2.putText(img, n, (32, 23 + i*22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2, cv2.LINE_AA)
    return img

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(FULL_MODEL))
    ap.add_argument("--imgsz", type=int, default=896)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", default=str(OUTPUTS / "compare"))
    a = ap.parse_args()
    m = YOLO(a.weights); names = m.names
    imgs = sorted((DATA / "dataset_full/images/val").glob("*.jpg"))
    out = Path(a.out); out.mkdir(exist_ok=True)
    for p in imgs[:: max(1, len(imgs) // a.n)][: a.n]:
        img = cv2.imread(str(p)); h, w = img.shape[:2]
        left = legend(draw_label(img, DATA / "dataset_full/labels/val" / (p.stem + ".txt"), names), names)
        r = m.predict(img, imgsz=a.imgsz, conf=0.25, half=True, verbose=False)[0]
        right = img.copy(); ov = img.copy()
        if r.masks is not None:
            for poly, c in zip(r.masks.xy, r.boxes.cls.int().tolist()):
                if len(poly) < 3: continue
                q = poly.astype(np.int32); col = COLORS[c % len(COLORS)]
                cv2.fillPoly(ov, [q], col); cv2.polylines(right, [q], True, col, 2)
        right = cv2.addWeighted(ov, 0.4, right, 0.6, 0)
        for im, t in ((left, "SAM3 label"), (right, "YOLO26s-seg")):
            cv2.putText(im, t, (w - 330, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255,255,255), 3, cv2.LINE_AA)
        sheet = cv2.resize(np.hstack([left, right]), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"{p.stem}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])

    # speed / VRAM at batch 1, fp16
    torch.cuda.reset_peak_memory_stats()
    frames = [cv2.imread(str(p)) for p in imgs[:200]]
    for f in frames[:20]: m.predict(f, imgsz=a.imgsz, half=True, verbose=False)
    torch.cuda.synchronize(); t = time.time()
    for f in frames: m.predict(f, imgsz=a.imgsz, half=True, verbose=False)
    torch.cuda.synchronize(); dt = time.time() - t
    print(f"SPEED {len(frames)/dt:.1f} FPS end-to-end (1280px frame -> masks), "
          f"peak VRAM {torch.cuda.max_memory_reserved()/2**20:.0f} MB")

if __name__ == "__main__":
    main()
