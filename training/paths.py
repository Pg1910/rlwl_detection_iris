"""Where everything lives. Every training script imports its default paths from here."""
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TRAINING = REPO / "training"
CONFIG = TRAINING / "config"        # class lists, SAM3 prompts, frame manifest, fixed train/val split
RESULTS = TRAINING / "results"      # evaluation scores
RUNS = TRAINING / "runs"            # one folder per training run (metrics and plots; weights not in git)
OUTPUTS = TRAINING / "outputs"      # review sheets and other throwaway pictures (not in git)
MODELS = REPO / "models"            # trained models the app uses
DATA = REPO / "data"                # large, regenerable data (not in git)
BASE_MODELS = DATA / "base_models"  # sam3.pt and the stock YOLO26 weights
FULL_MODEL = MODELS / "akshaa_full.pt"
TILE_MODEL = MODELS / "akshaa_tiles.pt"
