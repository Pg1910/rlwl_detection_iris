"""
Step 0: build a clean frame manifest from video_frames/.

The frame_N folders are NOT one video each: the same frames are copied across folders
(8417 files -> ~6050 unique) and several folders mix clips of different resolutions.
This script:
  1. drops exact duplicates (same bytes) and pixel-identical copies,
  2. groups the unique frames into "clips" (connected near-duplicates of the same resolution),
     so the train/val split can keep a whole clip on one side,
  3. marks a thinned subset (--keep-every N per clip) for labelling.

Output: manifest.csv with columns
  id, path, width, height, clip, order, subset
`id` is unique across folders (e.g. f3_00042b), so label files never collide.

  python prepare_frames.py --frames ../data/video_frames --out config/manifest.csv --keep-every 3
"""
import argparse, csv, hashlib, os, re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from paths import BASE_MODELS, CONFIG, DATA, FULL_MODEL, MODELS, OUTPUTS, RESULTS, RUNS, TILE_MODEL

NAME_RE = re.compile(r"frame_(\d+)(?: \((\d+)\))?$")


def feature(img_gray):
    v = cv2.resize(img_gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=str(DATA / "video_frames"))
    ap.add_argument("--out", default=str(CONFIG / "manifest.csv"))
    ap.add_argument("--keep-every", type=int, default=3)
    ap.add_argument("--link", type=float, default=0.93, help="similarity that links any two frames into one clip")
    ap.add_argument("--link-near", type=float, default=0.6, help="similarity that links frames with nearby numbers")
    ap.add_argument("--gap", type=int, default=15, help="max frame-number gap for --link-near")
    a = ap.parse_args()

    files = sorted(Path(a.frames).rglob("*.jpg"))
    print(f"{len(files)} files")

    # 1. read once: hash, size, tiny feature
    seen_hash, recs = {}, []
    for i, p in enumerate(files):
        b = p.read_bytes()
        h = hashlib.md5(b).hexdigest()
        if h in seen_hash:
            continue
        seen_hash[h] = p
        im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        h_, w_ = _jpeg_size(p)
        m = NAME_RE.match(p.stem)
        folder = p.parent.name.replace("frame_", "f")
        num, copy = int(m.group(1)), int(m.group(2) or 1)
        rid = f"{folder}_{num:05d}" + ("" if copy == 1 else chr(ord("a") + copy - 1))
        recs.append(dict(id=rid, path=p, num=num, folder=folder, feat=feature(im), size=(w_, h_)))
        if (i + 1) % 1000 == 0:
            print(f"  read {i + 1}/{len(files)}")
    print(f"{len(recs)} unique by bytes")

    F = np.stack([r["feat"] for r in recs])
    sizes = [r["size"] for r in recs]

    # 2. drop pixel-identical copies (re-encoded duplicates)
    S = F @ F.T
    alive = np.ones(len(recs), bool)
    for i in range(len(recs)):
        if not alive[i]:
            continue
        dup = np.where((S[i] > 0.998) & alive)[0]
        dup = [j for j in dup if j != i and sizes[j] == sizes[i]]
        alive[dup] = False
    keep = np.where(alive)[0]
    recs = [recs[i] for i in keep]
    S = S[np.ix_(keep, keep)]
    sizes = [r["size"] for r in recs]
    print(f"{len(recs)} unique after removing pixel-identical copies")

    # 3. clips = connected components of (same size AND similarity > link)
    n = len(recs)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Frame numbers are shared across folders (same number = same source frame), so two frames
    # of the same resolution with nearby numbers and moderately similar content are one clip.
    nums = np.array([r["num"] for r in recs])
    for i in range(n):
        near = np.abs(nums[i + 1:] - nums[i]) <= a.gap
        link = (S[i, i + 1:] > a.link) | (near & (S[i, i + 1:] > a.link_near))
        for j in np.where(link)[0] + i + 1:
            if sizes[i] == sizes[j]:
                parent[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    order = {r: k for k, (r, _) in enumerate(Counter(roots).most_common())}
    for r, root in zip(recs, roots):
        r["clip"] = order[root]

    # 4. order inside a clip by frame number, thin out
    by_clip = defaultdict(list)
    for r in recs:
        by_clip[r["clip"]].append(r)
    rows = []
    for c, rs in sorted(by_clip.items()):
        rs.sort(key=lambda r: (r["num"], r["id"]))
        for k, r in enumerate(rs):
            rows.append([r["id"], r["path"].as_posix(), r["size"][0], r["size"][1], c, k, int(k % a.keep_every == 0)])

    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "path", "width", "height", "clip", "order", "subset"])
        w.writerows(rows)

    sizes_c = Counter(len(v) for v in by_clip.values())
    big = sorted(((len(v), c, v[0]["size"]) for c, v in by_clip.items()), reverse=True)[:15]
    print(f"{len(by_clip)} clips | singletons: {sizes_c.get(1, 0)} | largest: {[(n, s) for n, c, s in big]}")
    print(f"subset (1 in {a.keep_every} per clip): {sum(r[6] for r in rows)} frames -> {a.out}")


def _jpeg_size(path):
    """Read width/height from the JPEG SOF marker without decoding the image."""
    with open(path, "rb") as f:
        data = f.read(1 << 20)
    i = 2
    while i < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            return int.from_bytes(data[i + 5:i + 7], "big"), int.from_bytes(data[i + 7:i + 9], "big")
        i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    return cv2.imread(str(path)).shape[:2]  # fallback: decode


if __name__ == "__main__":
    main()
