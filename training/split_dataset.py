"""
Step 3: build the YOLO-seg dataset with an honest train/val split.

Frames from one video look almost identical, so a random split leaks near-duplicates into
validation and inflates the scores. Here:
  1. frames are grouped into clips (same resolution, nearby frame numbers, similar content),
  2. whole clips go to val, chosen so every class has a fair share of val instances,
  3. safety net: any train frame that still looks near-identical to a val frame is dropped.
Images are written resized to --max-side (training never uses more), labels are copied as-is.

  python split_dataset.py                       # -> data/dataset_full/{images,labels}/{train,val} + data.yaml
"""
import argparse, csv, json, random, re, shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
from paths import BASE_MODELS, CONFIG, DATA, FULL_MODEL, MODELS, OUTPUTS, RESULTS, RUNS, TILE_MODEL


def feature(img):
    g = cv2.cvtColor(cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    v = g.astype(np.float32).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(CONFIG / "manifest.csv"))
    ap.add_argument("--labels", default=str(DATA / "labels"))
    ap.add_argument("--classes", default=str(CONFIG / "classes.json"))
    ap.add_argument("--out", default=str(DATA / "dataset_full"))
    ap.add_argument("--val", type=float, default=0.18, help="target fraction of frames in val")
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--gap", type=int, default=45, help="max frame-number gap inside one clip")
    ap.add_argument("--link", type=float, default=0.7, help="similarity linking nearby frames into a clip")
    ap.add_argument("--purge", type=float, default=0.80, help="drop train frames this similar to any val frame")
    ap.add_argument("--tries", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-val", default="",
                    help="file of frame ids: use exactly this val set (scores stay comparable with an earlier run)")
    ap.add_argument("--prev-train", default="",
                    help="with --keep-val: file of the earlier train ids; other earlier frames (purged) stay out")
    a = ap.parse_args()

    names = [c["class_name"] for c in json.load(open(a.classes))["classes"]]
    labels = Path(a.labels)
    rows = [r for r in csv.DictReader(open(a.manifest)) if (labels / f'{r["id"]}.txt').exists()]
    print(f"{len(rows)} labelled frames")

    # per-frame class instance counts
    inst = []
    for r in rows:
        c = Counter(int(ln.split()[0]) for ln in (labels / f'{r["id"]}.txt').read_text().splitlines() if ln.strip())
        inst.append(c)

    # read images once: feature for grouping/purge, resized copy cached in memory is too big -> re-read later
    feats = []
    for k, r in enumerate(rows):
        feats.append(feature(cv2.imread(r["path"], cv2.IMREAD_REDUCED_COLOR_4)))
        if (k + 1) % 500 == 0:
            print(f"  features {k + 1}/{len(rows)}")
    F = np.stack(feats)
    S = F @ F.T

    # 1. clips: union nearby frame numbers of the same resolution with similar content
    n = len(rows)
    num = np.array([int(re.match(r"f\d+_(\d+)", r["id"]).group(1)) for r in rows])
    size = [(r["width"], r["height"]) for r in rows]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in np.where((np.abs(num[i + 1:] - num[i]) <= a.gap) & (S[i, i + 1:] > a.link))[0] + i + 1:
            if size[i] == size[j]:
                parent[find(i)] = find(j)
    clips = defaultdict(list)
    for i in range(n):
        clips[find(i)].append(i)
    clips = list(clips.values())
    sizes = sorted((len(c) for c in clips), reverse=True)
    print(f"{len(clips)} clips | largest {sizes[:10]} | singletons {sizes.count(1)}")

    # 2. choose val clips: many random tries, keep the one whose per-class val share is closest to target
    total = Counter()
    for c in inst:
        total.update(c)
    big = max(1, int(n * a.val * 0.5))  # never put a clip bigger than half the val budget into val
    rng = random.Random(a.seed)
    best, best_cost = None, 1e9
    dropped = set()
    if a.keep_val:
        # fixed val set; new frames that share a clip with a val frame are left out of train entirely
        keep = set(Path(a.keep_val).read_text().split())
        prev = set(Path(a.prev_train).read_text().split()) if a.prev_train else set()
        ids = [r["id"] for r in rows]
        best = {i for i in range(n) if ids[i] in keep}
        val_roots = {find(i) for i in best}
        for i in range(n):
            if i in best or ids[i] in prev:
                continue
            old = rows[i].get("subset") == "1"  # frame was in the earlier labelled subset
            if (old and prev) or find(i) in val_roots:
                dropped.add(i)
        print(f"fixed val {len(best)} of {len(keep)} listed | left out (val clip or earlier purged) {len(dropped)}")
        a.tries = 0
    for _ in range(a.tries):
        order = [c for c in clips if len(c) <= big]
        rng.shuffle(order)
        val, nv = [], 0
        for c in order:
            if nv >= a.val * n:
                break
            val.append(c)
            nv += len(c)
        vi = [i for c in val for i in c]
        vc = Counter()
        for i in vi:
            vc.update(inst[i])
        share = [vc[k] / total[k] if total[k] else a.val for k in range(len(names))]
        cost = sum((s - a.val) ** 2 + (0.5 if s == 0 and total[k] else 0) for k, s in enumerate(share))
        if cost < best_cost:
            best, best_cost = set(vi), cost

    # 3. purge train frames that are near-duplicates of a val frame
    val_idx = np.array(sorted(best))
    train_idx = np.array([i for i in range(n) if i not in best and i not in dropped])
    near = S[np.ix_(train_idx, val_idx)].max(1) > a.purge
    purged = train_idx[near]
    train_idx = train_idx[~near]
    print(f"val {len(val_idx)} | train {len(train_idx)} | purged from train (near-duplicate of val) {len(purged)}")

    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    for split, idx in (("train", train_idx), ("val", val_idx)):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        for i in idx:
            r = rows[i]
            img = cv2.imread(r["path"])
            s = a.max_side / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / "images" / split / f'{r["id"]}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
            shutil.copy2(labels / f'{r["id"]}.txt', out / "labels" / split / f'{r["id"]}.txt')

    yaml = [f"path: {out.resolve().as_posix()}", "train: images/train", "val: images/val", "names:"]
    yaml += [f"  {i}: {nm}" for i, nm in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")

    vc, tc = Counter(), Counter()
    for i in val_idx:
        vc.update(inst[i])
    for i in train_idx:
        tc.update(inst[i])
    print(f"{'class':20s} {'train':>8s} {'val':>7s} {'val %':>6s}")
    for k, nm in enumerate(names):
        print(f"{nm:20s} {tc[k]:8d} {vc[k]:7d} {100 * vc[k] / max(1, tc[k] + vc[k]):5.1f}%")
    print(f"wrote {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
