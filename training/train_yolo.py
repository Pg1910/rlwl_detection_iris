"""
Train YOLO26 segmentation on the Akshaa Infra classes (dataset built by split_dataset.py).

Laptop (RTX 3050, 4 GB):   python train_yolo.py --imgsz <from bench_vram.py> --batch <from bench_vram.py>
Short test run:            python train_yolo.py --epochs 5 --name akshaa_test
Resume after a crash:      python train_yolo.py --resume runs/segment/<run>/weights/last.pt

Pick imgsz/batch with bench_vram.py: peaks above ~3.6 GB spill into shared memory on Windows.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO
from paths import BASE_MODELS, CONFIG, DATA, FULL_MODEL, MODELS, OUTPUTS, RESULTS, RUNS, TILE_MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA / "dataset_full" / "data.yaml"))
    ap.add_argument("--model", default=str(BASE_MODELS / "yolo26n-seg.pt"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="akshaa_yolo")
    ap.add_argument("--device", default="0")
    ap.add_argument("--resume", default="", help="path to last.pt to resume")
    ap.add_argument("--close-mosaic", type=int, default=10, help="turn mosaic off for the last N epochs")
    ap.add_argument("--patience", type=int, default=20, help="stop after N epochs without improvement")
    ap.add_argument("--vram-frac", type=float, default=0.0,
                    help="cap PyTorch at this fraction of VRAM (e.g. 0.85). On Windows the allocator otherwise grows "
                         "into shared system RAM and training slows down several times; with a cap it frees its "
                         "cache and retries instead. Needed for 768x4 on the 4 GB 3050 (see bench_vram.py).")
    a = ap.parse_args()

    if a.vram_frac:
        import torch

        torch.cuda.set_per_process_memory_fraction(a.vram_frac, int(a.device.split(",")[0]))

    if a.resume:
        YOLO(a.resume).train(resume=True)
        return

    model = YOLO(a.model)
    model.train(
        data=a.data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        workers=a.workers,
        device=a.device,
        amp=True,            # mixed precision: less VRAM, faster
        cache=False,         # 2k images at 1280 px do not fit in 16 GB RAM as decoded arrays
        patience=a.patience, # stop early if val stops improving
        cos_lr=True,
        close_mosaic=a.close_mosaic,
        # aerial imagery has no "up": flips and rotations are free extra data
        fliplr=0.5,
        flipud=0.5,
        degrees=30,
        scale=0.5,
        mosaic=1.0,
        project=str(RUNS),  # else Ultralytics uses its global runs dir
        name=a.name,
        exist_ok=True,
        plots=True,
    )

    # Per-class scores on the validation set: find the weak classes here
    metrics = model.val(data=a.data, imgsz=a.imgsz, batch=a.batch, split="val",
                        project=str(RUNS), name=f"{a.name}_val", exist_ok=True)
    names = model.names
    print("\nPer-class mask mAP50-95:")
    for i, c in enumerate(metrics.seg.ap_class_index):
        print(f"  {names[int(c)]:<26} {metrics.seg.maps[int(c)]:.3f}")


if __name__ == "__main__":
    main()
