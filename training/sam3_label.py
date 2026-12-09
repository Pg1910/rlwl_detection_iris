"""
Step 1: auto-label frames with SAM3 text prompts (one prompt per class in classes.json).

Writes RAW detections, not final labels: one JSON per frame with every mask SAM3 found above
a low confidence floor (class id, score, polygons normalised 0..1). Per-class thresholds and
the overlap rules are applied later by build_labels.py, so they can be tuned without
re-running SAM3.

  python sam3_label.py --limit 30 --overlays 30          # smoke test: speed, VRAM, quality
  python sam3_label.py                                  # whole subset in manifest.csv (resumable)

Memory (RTX 3050 4 GB): SAM3 runs in fp16 at 1008 px; frames are shrunk to --max-side first,
because SAM3's masks are low-res anyway and 4K masks would not fit in VRAM.
"""
import argparse, csv, json, time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics.models.sam import SAM3SemanticPredictor
from ultralytics.utils import ops

from mask_to_yolo import mask_to_yolo_lines

ROOT = Path(__file__).parent
from paths import BASE_MODELS, CONFIG, DATA, FULL_MODEL, MODELS, OUTPUTS, RESULTS, RUNS, TILE_MODEL
PALETTE = [
    (0, 0, 230), (0, 140, 255), (60, 60, 200), (34, 139, 34), (128, 0, 128), (0, 215, 255),
    (180, 105, 255), (0, 255, 255), (255, 0, 0), (255, 191, 0), (230, 216, 173), (147, 20, 255),
    (0, 100, 0), (19, 69, 139), (128, 128, 0), (203, 192, 255),
]


@torch.inference_mode()
def detect_all(pred, img, n_cls, conf, iou, max_mb=128):
    """Encode the image once, then decode ONE class prompt at a time.

    Ultralytics decodes all prompts and concatenates their raw outputs (16 x 200 queries x 288^2 masks)
    before filtering, which overflows 4 GB and spills into shared RAM (~20 s/img). Here each prompt's
    output is filtered by score right away, so only the few kept masks stay on the GPU.
    Returns a list of (cls, score, box_xyxy_norm, bool mask HxW on CPU).
    """
    import torchvision

    H, W = img.shape[:2]
    pred.set_image(img)
    feats, model = pred.features, pred.model
    out = []
    for c in range(n_cls):
        o = model.forward_grounding(backbone_out=feats, text_ids=torch.tensor([c], device=pred.device),
                                    geometric_prompt=pred._get_dummy_prompt(1))
        s = (o["pred_logits"].sigmoid() * o["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)[0]
        keep = s > conf
        if keep.any():
            boxes = ops.xywh2xyxy(o["pred_boxes"][0][keep].float())
            s_k, m_k = s[keep].float(), o["pred_masks"][0][keep]
            k2 = torchvision.ops.nms(boxes, s_k, iou)
            boxes, s_k, m_k = boxes[k2], s_k[k2], m_k[k2]
            chunk = max(1, max_mb * 2**20 // (4 * H * W))
            for i in range(0, len(k2), chunk):
                up = F.interpolate(m_k[i:i + chunk].float()[None], (H, W), mode="bilinear")[0] > model.mask_threshold
                up = up.cpu().numpy()
                for j in range(up.shape[0]):
                    out.append((c, float(s_k[i + j]), boxes[i + j].clamp(0, 1).tolist(), up[j]))
        del o
    pred.features = None
    return out


def shrink(img, max_side):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return img if s >= 1 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def overlay(img, dets, names):
    out = img.copy()
    for d in sorted(dets, key=lambda d: -d["area"]):
        col = PALETTE[d["cls"] % len(PALETTE)]
        for poly in d["polys"]:
            pts = (np.array(poly).reshape(-1, 2) * [img.shape[1], img.shape[0]]).astype(np.int32)
            cv2.fillPoly(out, [pts], col)
    out = cv2.addWeighted(out, 0.45, img, 0.55, 0)
    for d in dets:
        col = PALETTE[d["cls"] % len(PALETTE)]
        for poly in d["polys"]:
            pts = (np.array(poly).reshape(-1, 2) * [img.shape[1], img.shape[0]]).astype(np.int32)
            cv2.polylines(out, [pts], True, col, 2)
        x, y = int(d["box"][0] * img.shape[1]), max(int(d["box"][1] * img.shape[0]), 14)
        cv2.putText(out, f'{names[d["cls"]]} {d["score"]:.2f}', (x + 2, y + 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(CONFIG / "manifest.csv"))
    ap.add_argument("--classes", default=str(CONFIG / "sam3_prompts.json"), help="SAM3 prompt list (raw class ids)")
    ap.add_argument("--model", default=str(BASE_MODELS / "sam3.pt"))
    ap.add_argument("--out", default=str(DATA / "sam3_raw"))
    ap.add_argument("--all", action="store_true", help="label every unique frame, not only the thinned subset")
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames (spread over the subset)")
    ap.add_argument("--overlays", type=int, default=40, help="save an overlay jpg for the first N frames")
    ap.add_argument("--conf", type=float, default=0.10, help="raw floor; real per-class thresholds come later")
    ap.add_argument("--imgsz", type=int, default=1008)
    ap.add_argument("--max-side", type=int, default=1280)
    a = ap.parse_args()

    classes = json.load(open(a.classes))["classes"]
    names = [c["class_name"] for c in classes]
    prompts = names  # SAM3 works best with short noun phrases

    rows = list(csv.DictReader(open(a.manifest)))
    if not a.all:
        rows = [r for r in rows if r["subset"] == "1"]
    if a.limit:
        step = max(1, len(rows) // a.limit)
        rows = rows[::step][: a.limit]
    out = Path(a.out)
    (out / "json").mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (out / "json" / f'{r["id"]}.json').exists()]
    print(f"{len(rows)} frames selected, {len(rows) - len(todo)} already done, {len(todo)} to label")

    pred = SAM3SemanticPredictor(overrides=dict(
        model=a.model, task="segment", mode="predict", conf=a.conf, iou=0.6, imgsz=a.imgsz,
        half=True, device=0, verbose=False, save=False))
    pred.setup_model(verbose=False)
    pred.model.set_classes(text=prompts)  # text embeddings computed once, reused for every frame
    # The 354M-param text encoder is not needed after that: moving it off the GPU frees ~0.7 GB,
    # which keeps decoding inside the 4 GB card instead of spilling into shared RAM (4x slower).
    pred.model.backbone.language_backbone.to("cpu")
    torch.cuda.empty_cache()

    t0 = time.time()
    ovl_every = max(1, len(todo) // max(a.overlays, 1))  # spread review overlays over the whole run
    for k, r in enumerate(todo):
        img = shrink(cv2.imread(r["path"]), a.max_side)
        H, W = img.shape[:2]
        dets = []
        for c, s, b, m in detect_all(pred, img, len(prompts), a.conf, iou=0.6):
            lines = mask_to_yolo_lines(m, c, min_area=12, epsilon=0.002)
            if not lines:
                continue
            polys = [[float(v) for v in ln.split()[1:]] for ln in lines]
            dets.append(dict(cls=c, score=round(s, 4), area=round(float(m.sum()) / (H * W), 6),
                             box=[round(v, 5) for v in b], polys=polys))
        (out / "json" / f'{r["id"]}.json').write_text(json.dumps(
            dict(id=r["id"], path=r["path"], width=int(r["width"]), height=int(r["height"]), dets=dets)))
        if a.overlays and k % ovl_every == 0:
            cv2.imwrite(str(out / "overlays" / f'{r["id"]}.jpg'), overlay(img, dets, names),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        if (k + 1) % 10 == 0 or k == len(todo) - 1:
            el = time.time() - t0
            vram = torch.cuda.max_memory_allocated() / 2**30
            print(f"  {k + 1}/{len(todo)}  {el / (k + 1):.2f}s/img  eta {el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min"
                  f"  peak VRAM {vram:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
