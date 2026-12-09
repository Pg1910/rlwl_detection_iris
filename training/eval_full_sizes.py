import json
from ultralytics import YOLO
from paths import BASE_MODELS, CONFIG, DATA, FULL_MODEL, MODELS, OUTPUTS, RESULTS, RUNS, TILE_MODEL
def main():
    out = json.load(open(RESULTS / "eval_tiles.json"))
    for s in [640, 896, 1152]:
        for name, w in [("full", str(FULL_MODEL)), ("tiles", str(TILE_MODEL))]:
            k = f"{name}_{s}"
            if k in out: continue
            r = YOLO(w).val(data=str(DATA / "dataset_full/data.yaml"), split="val", imgsz=s, batch=1, half=True, plots=False,
                            verbose=False, workers=2, project=str(RUNS / "eval"), name=k, exist_ok=True)
            out[k] = {"mAP50": float(r.seg.map50), "mAP50_95": float(r.seg.map),
                      "per_class": {r.names[i]: float(v) for i, v in zip(r.ap_class_index, r.seg.maps[r.ap_class_index])},
                      "ms_inf": r.speed.get("inference")}
            print(k, round(out[k]["mAP50_95"], 4), flush=True)
            json.dump(out, open(RESULTS / "eval_tiles.json", "w"), indent=1)
if __name__ == "__main__":
    main()
