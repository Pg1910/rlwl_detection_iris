# Akshaa-infra training kit

Pipeline from raw drone frames to the models the app uses. Run from this folder with `.venv\Scripts\python`.
Each script's header lists its options.

| Step | Script | Output |
|---|---|---|
| 1. Pick frames to label | `prepare_frames.py` | `manifest.csv` |
| 2. Auto-label with SAM3 text prompts | `sam3_label.py` (prompts in `sam3_prompts.json`) | `sam3_raw/` |
| 3. Drop title cards and graphics frames | `detect_graphics.py --cut 0.6` | `excluded_frames.txt` |
| 4. Merge prompts into training classes | `build_labels.py` (`classes.json`) | `labels/` |
| 5. Split by video (fixed val set: `split_v1_val.txt`) | `split_dataset.py` | `dataset_full/` |
| 6. Cut 1280-px frames into 640 tiles | `make_tiles.py` | `dataset_tiles/` |
| 7. Train | `train_yolo.py` | `runs/segment/<name>/` |
| 8. Score on full val frames | `eval_tiles.py`, `eval_full_sizes.py`, `compare_preds.py` | `eval_tiles.json` |

`review_labels.py` draws labels on frames for spot checks. `mask_to_yolo.py` and `infer.py` are shared
helpers; the app imports `infer.py` for the railway-station rule.

## Current models

| Run | Mask mAP50-95 (full val frames) |
|---|---|
| `runs/segment/akshaa_yolo26s_full` | 0.226 at 640, 0.238 at 896 |
| `runs/segment/akshaa_yolo26s_tiles` | 0.247 at 1152 |
| Both combined (app's Detail mode: each class from the better model) | 0.275 |

On the 4 GB RTX 3050 train with `--batch 4` or less at 640; out-of-memory errors crash the run rather than
shrinking the batch. Resume with `--resume runs/segment/<name>/weights/last.pt`.
