# Akshaa-infra

Aerial video segmentation for railway corridors, by Iris Aerial Innovations Pvt. Ltd.
YOLO26-seg models trained on SAM3 auto-labels of drone survey frames, with a local web app
that turns survey videos into overlay videos, charts and tables.

```
akshaa_infra/
├── start_akshaa.bat   start the app (opens http://127.0.0.1:8600)
├── akshaa_app/        web app: server.py, engine.py (analysis + render), worker.py, static/, tools/
├── models/            akshaa_full.pt, akshaa_tiles.pt: the trained models the app uses
├── training/          labelling and training pipeline (see training/README.md)
│   ├── config/        classes, SAM3 prompts, frame manifest, fixed train/val split
│   ├── results/       evaluation scores
│   └── runs/          metrics and plots of each training run
└── data/              frames, SAM3 masks, labels, datasets, base models (not in git)
```

Classes: railway track, road, building, tree, complex, railway station, electrical pole, water body, overhead bridge.

## Setup on a new computer
```bash
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132   # CUDA build that matches the driver
.venv\Scripts\python -m pip install ultralytics opencv-python numpy imageio-ffmpeg fastapi uvicorn python-multipart psutil
.venv\Scripts\python akshaa_app\auth.py add <email> [name]     # create a login (asks for the password)
start_akshaa.bat
```

Not in git (see `.gitignore`): the Python environment, `data/`, and `akshaa_app/data/` (uploaded videos,
results, the login account and the session key).
