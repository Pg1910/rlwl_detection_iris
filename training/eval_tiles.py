import sys, json
from ultralytics import YOLO
from paths import BASE_MODELS, CONFIG, DATA, FULL_MODEL, MODELS, OUTPUTS, RESULTS, RUNS, TILE_MODEL

def main():
    out = {}
    for name, w, sizes in [("tiles", str(TILE_MODEL), [896, 1024, 1280]),
                           ("full", str(FULL_MODEL), [1024])]:
        for s in sizes:
            m = YOLO(w)
            r = m.val(data=str(DATA / "dataset_full/data.yaml"), split="val", imgsz=s, batch=1, half=True,
                      plots=False, verbose=False, workers=2, project=str(RUNS / "eval"), name=f"{name}_{s}", exist_ok=True)
            seg = r.seg
            out[f"{name}_{s}"] = {"mAP50": float(seg.map50), "mAP50_95": float(seg.map),
                                  "per_class": {r.names[i]: float(v) for i, v in zip(r.ap_class_index, seg.maps[r.ap_class_index])},
                                  "ms_inf": r.speed.get("inference")}
            print(f"{name}_{s}", json.dumps(out[f"{name}_{s}"]), flush=True)
    json.dump(out, open(RESULTS / "eval_tiles.json", "w"), indent=1)

if __name__ == "__main__":
    main()
