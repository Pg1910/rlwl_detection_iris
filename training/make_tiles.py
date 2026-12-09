"""
Cut the dataset into 640x640 tiles at full 1280 px resolution, for training YOLO at twice the detail
without more training VRAM (a 4 GB card cannot train at imgsz 1280, but it can train 640 tiles of a 1280 frame).

Every image is covered by an evenly spaced grid of overlapping tiles (1280x720 -> 2x2 tiles).
Each label polygon is rasterised, cut to the tile and traced back to polygons; pieces smaller than
--min-px are dropped (a sliver of a building at the tile edge teaches nothing).

The trained model runs on the WHOLE frame at imgsz 1280 (it is fully convolutional), so objects are
at the same pixel scale as in the tiles.

  python make_tiles.py                     # dataset_full -> dataset_tiles
"""
import argparse, math, shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
from paths import BASE_MODELS, CONFIG, DATA, FULL_MODEL, MODELS, OUTPUTS, RESULTS, RUNS, TILE_MODEL


def starts(full, tile):
    n = max(1, math.ceil(full / tile))
    if n == 1:
        return [0]
    step = (full - tile) / (n - 1)
    return [round(i * step) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DATA / "dataset_full"))
    ap.add_argument("--out", default=str(DATA / "dataset_tiles"))
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--min-px", type=int, default=48, help="drop polygon pieces smaller than this many pixels")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    T = a.tile
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        imgs = sorted((src / "images" / split).glob("*.jpg"))
        n_tiles = n_lines = 0
        for k, p in enumerate(imgs):
            img = cv2.imread(str(p))
            H, W = img.shape[:2]
            if max(H, W) < T:  # small frame: keep whole
                img = cv2.resize(img, None, fx=T / max(H, W), fy=T / max(H, W))
                H, W = img.shape[:2]
            polys = []
            lf = src / "labels" / split / f"{p.stem}.txt"
            for ln in (lf.read_text().splitlines() if lf.exists() else []):
                v = ln.split()
                if len(v) < 7:
                    continue
                pts = (np.array(v[1:], np.float32).reshape(-1, 2) * [W, H]).astype(np.int32)
                x0, y0 = pts.min(0)
                x1, y1 = pts.max(0)
                polys.append((int(v[0]), pts, (x0, y0, x1, y1)))
            for ty in starts(H, T):
                for tx in starts(W, T):
                    th, tw = min(T, H), min(T, W)
                    lines = []
                    for c, pts, (x0, y0, x1, y1) in polys:
                        if x1 < tx or y1 < ty or x0 >= tx + tw or y0 >= ty + th:
                            continue
                        m = np.zeros((th, tw), np.uint8)
                        cv2.fillPoly(m, [pts - [tx, ty]], 1)
                        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        for cnt in cs:
                            if cv2.contourArea(cnt) < a.min_px:
                                continue
                            cnt = cv2.approxPolyDP(cnt, 1.0, True).reshape(-1, 2)
                            if len(cnt) < 3:
                                continue
                            xy = (cnt / [tw, th]).clip(0, 1).ravel()
                            lines.append(f"{c} " + " ".join(f"{v:.5f}" for v in xy))
                    name = f"{p.stem}_t{tx}_{ty}"
                    cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img[ty:ty + th, tx:tx + tw],
                                [cv2.IMWRITE_JPEG_QUALITY, 93])
                    (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                    n_tiles += 1
                    n_lines += len(lines)
            if (k + 1) % 500 == 0:
                print(f"  {split} {k + 1}/{len(imgs)}", flush=True)
        print(f"{split}: {len(imgs)} images -> {n_tiles} tiles, {n_lines} polygons", flush=True)

    yaml = (src / "data.yaml").read_text().splitlines()
    yaml[0] = f"path: {out.resolve().as_posix()}"
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")
    print(f"wrote {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
