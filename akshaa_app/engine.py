"""
Akshaa Infra processing engine.

One GPU worker thread takes jobs from a queue (a 4 GB card runs one video at a time).
A job runs in two passes:
  analyse  - decode -> YOLO26-seg + ByteTrack (fp16) -> detections + per-frame statistics, saved to disk
  render   - decode -> draw overlays from the saved detections -> NVENC H.264 (falls back to libx264)
Style changes (colours, opacity, labels) only repeat the render pass, which never touches the model.

Decoding, inference and encoding run in separate threads joined by small queues, so the GPU is never
waiting on disk or the encoder.
"""
from __future__ import annotations

import json, pickle, queue, shutil, subprocess, sys, threading, time, traceback, uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).parent
REPO = APP.parent
KIT = REPO / "training"  # infer.py (station rule)
DATA = APP / "data"
JOBS = DATA / "jobs"
sys.path.insert(0, str(KIT))

CLASSES = ["railway track", "road", "building", "tree", "complex", "railway station",
           "electrical pole", "water body", "overhead bridge"]
# validated categorical palette (dataviz validator: dark + light surfaces, display order below)
COLORS = {0: "#e5484d", 1: "#8e7cf0", 2: "#d9820a", 3: "#2a9d47", 4: "#c85fd0", 5: "#b99504",
          6: "#129fb8", 7: "#4b6fe0", 8: "#c0602e"}
DISPLAY_ORDER = [3, 1, 2, 7, 5, 6, 0, 4, 8]
# Continuous features: they run through the frame rather than appearing as separate things, so a count of
# them is meaningless (one track broken into pieces). Only their presence in each frame is reported.
CONTINUOUS = (0, 1)

FULL_WEIGHTS = REPO / "models/akshaa_full.pt"
TILE_WEIGHTS = REPO / "models/akshaa_tiles.pt"
ALL = tuple(range(9))
# quality preset -> passes of (weights, imgsz, classes that pass reports). Detail combines both models,
# each kept to the classes it scores best on (full val set, mask mAP50-95): full@640 for track, complex,
# station, bridge; tiles@1152 for road, building, tree, pole, water -> 0.275 vs 0.238 for balanced.
MODELS = {
    "fast": [(FULL_WEIGHTS, 640, ALL)],
    "balanced": [(FULL_WEIGHTS, 896, ALL)],
    "detail": [(FULL_WEIGHTS, 640, (0, 4, 5, 8)), (TILE_WEIGHTS, 1152, (1, 2, 3, 6, 7))]
    if TILE_WEIGHTS.exists() else [(FULL_WEIGHTS, 1024, ALL)],
}

DEFAULT_SETTINGS = {
    "quality": "detail",
    "conf": 0.25,
    "stride": 1,                       # legacy: analyse every Nth frame (used only when rate is missing)
    "rate": 10,                        # analysed frames per second of video, 0 = every frame; overlays
                                       # follow the camera motion in between
    "classes": list(range(len(CLASSES))),
    "station_rule": True,
    "out_height": 1080,                # 0 = keep original
    "audio": True,
    "style": {"opacity": 0.42, "outline": 2, "labels": True, "ids": False, "colors": COLORS},
}


def mask_parts(r, min_px=6.0):
    """Outline(s) of each predicted mask in original-image pixels. Ultralytics' masks.xy joins the separate
    pieces of one mask with straight connecting lines; here every piece stays its own polygon."""
    from ultralytics.utils import ops

    shape = r.masks.shape[1:]
    out = []
    for box, m in r.masks.numpy().crops():
        m = np.ascontiguousarray(m, dtype=np.uint8)
        cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if m.size else ()
        parts = []
        for c in cs:
            if len(c) < 3 or cv2.contourArea(c) < min_px:
                continue
            q = c.reshape(-1, 2).astype(np.float32) + np.float32(box[:2])
            parts.append(ops.scale_coords(shape, q, r.orig_shape, normalize=False))
        out.append(parts)
    return out


def as_parts(q):
    return q if isinstance(q, list) else [q]


def hex_bgr(h: str):
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def merge(base: dict, over: dict | None) -> dict:
    out = json.loads(json.dumps(base))
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


# ----------------------------------------------------------------------------------------- ffmpeg
def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


_ENCODER = None
RENDER_FPS = 90.0  # overlay-pass speed of one render process, for the time-left figure (RTX 3050 laptop)
ANALYSE_PROCS = 3  # most analysis processes one long video gets (each holds the models: ~0.6 GB of GPU memory)
SLOT_VRAM_MB = 600   # GPU memory one analysis process really uses (models, activations, CUDA context)
SLOT_RAM_GB = 2.5    # system memory per analysis process, with headroom for the render


def gpu_slots() -> int:
    """How many analysis processes this computer runs at once, from its GPU memory and RAM.
    RTX 3050 Laptop (4 GB) with 16 GB RAM -> 4."""
    vram = 4096
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        vram = int(out.strip().splitlines()[0])
    except Exception:
        pass
    try:
        import psutil
        ram = psutil.virtual_memory().total / 2**30
    except Exception:
        ram = 16
    by_vram = (vram - 900) // SLOT_VRAM_MB   # keep ~0.9 GB for the desktop, NVDEC/NVENC and the source encode
    by_ram = (ram - 5) // SLOT_RAM_GB        # keep ~5 GB for Windows, the browser and the render
    return int(max(1, min(6, by_vram, by_ram)))
RENDER_PROCS = 3   # render processes side by side on long videos (CPU-bound drawing; NVENC encodes)


def encoder() -> list[str]:
    """NVENC if the card offers it (frees the CPU), else x264."""
    global _ENCODER
    if _ENCODER is None:
        try:
            r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-f", "lavfi", "-i", "color=s=256x144:d=0.2",
                                "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True, timeout=20)
            ok = r.returncode == 0
        except Exception:
            ok = False
        _ENCODER = (["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "24", "-b:v", "0"] if ok
                    else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"])
    return _ENCODER


def out_size(job) -> tuple[int, int]:
    W, H = job.meta["video"]["width"], job.meta["video"]["height"]
    oh = int(job.meta["settings"].get("out_height") or 0)
    if oh and oh < H:
        return int(round(W * oh / H / 2) * 2), oh
    return W - W % 2, H - H % 2


def source_cmd(src: Path, dst: Path, w: int, h: int, gpu: bool) -> list[str]:
    """ffmpeg command for the plain side-by-side video. gpu: decode, scale and encode all on the card, so it
    runs alongside the overlay render without taking CPU from it."""
    base = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y"]
    tail = ["-movflags", "+faststart", str(dst)]
    if gpu and "h264_nvenc" in encoder():
        return base + ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-i", str(src), "-an",
                       "-vf", f"scale_cuda={w}:{h}", *encoder()] + tail
    return base + ["-i", str(src), "-an", "-vf", f"scale={w}:{h}", *encoder(), "-pix_fmt", "yuv420p"] + tail


class VideoWriter:
    """Raw BGR frames -> browser-playable H.264 MP4 (yuv420p, faststart), optional audio from the source."""

    def __init__(self, path: Path, w: int, h: int, fps: float, audio_from: Path | None = None):
        cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-"]
        if audio_from:
            cmd += ["-i", str(audio_from), "-map", "0:v", "-map", "1:a?", "-c:a", "aac", "-b:a", "128k", "-shortest"]
        cmd += encoder() + ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.q: queue.Queue = queue.Queue(maxsize=16)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while (f := self.q.get()) is not None:
            try:
                self.p.stdin.write(f.tobytes())
            except (BrokenPipeError, OSError):
                break

    def write(self, frame):
        self.q.put(frame)

    def close(self):
        self.q.put(None)
        self.t.join()
        try:
            self.p.stdin.close()
        except OSError:
            pass
        err = self.p.stderr.read().decode(errors="replace")
        if self.p.wait() != 0:
            raise RuntimeError(f"video encoder failed: {err.strip()[-300:]}")


def open_video(path: Path):
    """cv2 reads nearly every container; anything it cannot open is first converted with ffmpeg."""
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0:
        return cap, path
    cap.release()
    conv = path.with_name("converted.mp4")
    if not conv.exists():
        subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac", str(conv)],
                       check=True, timeout=3600)
    return cv2.VideoCapture(str(conv)), conv


def _put(q: queue.Queue, x, stop) -> bool:
    """Hand x to the consumer; give up once `stop` is set, so a decode thread never waits forever on a full
    queue after the consumer has left (it would keep the video file open)."""
    while True:
        try:
            q.put(x, timeout=0.5)
            return True
        except queue.Full:
            if stop.is_set():
                return False


def frames(cap, out_size, stop):
    """Decode in a thread, resize to the output size, hand frames over through a short queue."""
    q: queue.Queue = queue.Queue(maxsize=12)

    def run():
        while not stop.is_set():
            ok, f = cap.read()
            if not ok:
                break
            if (f.shape[1], f.shape[0]) != out_size:
                f = cv2.resize(f, out_size, interpolation=cv2.INTER_AREA)
            if not _put(q, f, stop):
                return
        _put(q, None, stop)

    threading.Thread(target=run, daemon=True).start()
    while (f := q.get()) is not None:
        yield f


def gpu_frames(src: Path, start: int, fps: float, size, stop):
    """Frames from `start` on, decoded and scaled to `size` on the GPU by ffmpeg (NVDEC + scale_cuda), so the
    CPU is left for drawing. Yields nothing if the card or the file doesn't allow it (caller falls back)."""
    w, h = size
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
    if start:
        cmd += ["-ss", f"{(start - 0.5) / fps:.6f}"]  # accurate seek; half a frame early keeps frame `start`
    cmd += ["-i", str(src), "-an", "-vf", f"scale_cuda={w}:{h},hwdownload,format=nv12", "-pix_fmt", "bgr24",
            "-f", "rawvideo", "-"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                         creationflags=flags)
    q: queue.Queue = queue.Queue(maxsize=12)
    nb = w * h * 3

    def run():
        while not stop.is_set():
            b = p.stdout.read(nb)
            if len(b) < nb:
                break
            if not _put(q, np.frombuffer(b, np.uint8).reshape(h, w, 3), stop):
                return
        _put(q, None, stop)

    threading.Thread(target=run, daemon=True).start()
    try:
        while (f := q.get()) is not None:
            yield f
    finally:
        p.kill()
        p.wait()


def analysis_frames(cap, stride, stop, size=480, start=0, end=None):
    """Decode in a thread and yield only every stride-th frame, as (i, frame, M). Frames in between are
    skipped without being converted. M is the camera motion from the previous analysed frame to this one, a
    2x3 similarity in full-resolution pixels (None if it could not be measured); the render interpolates it
    so held overlays follow the ground between analysed frames."""
    q: queue.Queue = queue.Queue(maxsize=8)

    def run():
        i, prev, p0 = start, None, None
        while not stop.is_set() and (end is None or i < end):
            if i % stride:
                if not cap.grab():
                    break
                i += 1
                continue
            ok, f = cap.read()
            if not ok:
                break
            M = None
            if stride > 1:
                k = f.shape[1] / size
                g = cv2.cvtColor(cv2.resize(f, (size, round(f.shape[0] / k)), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2GRAY)
                try:
                    if p0 is not None and len(p0) >= 12:
                        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, p0, None, winSize=(21, 21), maxLevel=3)
                        ok = st.ravel() == 1
                        if ok.sum() >= 12:
                            A, inl = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC,
                                                                 ransacReprojThreshold=1.0)
                            if A is not None and inl.sum() >= max(12, 0.3 * ok.sum()):
                                A[:, 2] *= k
                                M = A.astype(np.float32)
                except cv2.error:
                    M = None
                prev, p0 = g, cv2.goodFeaturesToTrack(g, 250, 0.01, 8)
            q.put((i, f, M))
            i += 1
        q.put(None)

    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not None:
        yield x


def held_motion(motion, i, stride):
    """Camera motion from the last analysed frame to frame i, interpolated from the analysed-to-analysed
    motion stored at the next analysed frame. None where it is unknown."""
    if motion is None:
        return None
    a = i - i % stride
    b = a + stride
    if b >= len(motion) or np.isnan(motion[b, 0]):
        return None
    t = (i - a) / stride
    return (np.float32([[1, 0, 0], [0, 1, 0]]) * (1 - t) + motion[b].reshape(2, 3) * t).astype(np.float32)


def warp_dets(dets, M):
    """Move a frame's polygons by camera motion M (2x3, full-res pixels)."""
    if M is None or not dets:
        return dets
    A, t = M[:, :2].T, M[:, 2]
    return [(c, tid, cf, [(q.astype(np.float32) @ A + t) for q in as_parts(qs)]) for c, tid, cf, qs in dets]




# ------------------------------------------------------------------------------------------ detections on disk
# One analysed frame = a few dozen polygons. Kept as six flat arrays per frame (not thousands of small arrays),
# and saved in 5-minute segment files, so a render worker loads only its own stretch of a long video.
SEG = 15000  # frames per segment file


def pack(fd):
    """[(cls, track id, conf, [polygons])] -> six arrays."""
    if not fd:
        return None
    parts = [as_parts(d[3]) for d in fd]
    flat = [q for ps in parts for q in ps]
    return (np.array([d[0] for d in fd], np.int8), np.array([d[1] for d in fd], np.int32),
            np.array([d[2] for d in fd], np.float16), np.array([len(ps) for ps in parts], np.int16),
            np.array([len(q) for q in flat], np.int32),
            np.concatenate(flat).astype(np.int16) if flat else np.zeros((0, 2), np.int16))


def unpack(pk):
    if pk is None:
        return []
    if isinstance(pk, list):  # older jobs
        return pk
    c, t, cf, npart, lens, pts = pk
    qs = np.split(pts, np.cumsum(lens)[:-1]) if len(lens) else []
    out, k = [], 0
    for j in range(len(c)):
        out.append((int(c[j]), int(t[j]), float(cf[j]), qs[k:k + int(npart[j])]))
        k += int(npart[j])
    return out


class DetsWriter:
    """Write (frame, packed) in frame order into job_dir/dets/seg_NNNNN.pkl."""

    def __init__(self, job_dir: Path):
        self.d = job_dir / "dets"
        if self.d.exists():
            shutil.rmtree(self.d)
        self.d.mkdir()
        self.seg, self.buf = None, []

    def add(self, i, pk):
        k = i // SEG
        if k != self.seg:
            self.flush()
            self.seg = k
        self.buf.append((i, pk))

    def flush(self):
        if self.buf:
            with open(self.d / f"seg_{self.seg:05d}.pkl", "wb") as fh:
                pickle.dump(self.buf, fh, protocol=5)
        self.buf = []

    def close(self, info: dict, motion):
        self.flush()
        np.save(self.d / "motion.npy", motion)
        (self.d / "index.json").write_text(json.dumps(info))


def has_dets(job_dir: Path) -> bool:
    return (job_dir / "dets/index.json").exists() or (job_dir / "dets.pkl").exists()


def dets_info(job_dir: Path) -> dict:
    return json.loads((job_dir / "dets/index.json").read_text())


def load_dets(job_dir: Path, start: int = 0, end: int | None = None) -> dict:
    """Detections for frames [start - stride, end) (one analysed frame before start, for the held overlay)."""
    D = dets_info(job_dir)
    lo = max(0, start - D["stride"])
    hi = D["frames"] if end is None else end
    dets = []
    for k in range(lo // SEG, hi // SEG + 1):
        f = job_dir / "dets" / f"seg_{k:05d}.pkl"
        if f.exists():
            with open(f, "rb") as fh:
                dets += [(i, pk) for i, pk in pickle.load(fh) if lo <= i < hi]
    D["dets"] = dets
    D["motion"] = np.load(job_dir / "dets/motion.npy", mmap_mode="r")
    return D


def convert_legacy(job_dir: Path):
    """Old single dets.pkl -> segmented store (run in a worker process: the old file is large in memory)."""
    with open(job_dir / "dets.pkl", "rb") as fh:
        D = pickle.load(fh)
    w = DetsWriter(job_dir)
    for i, fd in D["dets"]:
        w.add(i, pack(fd) if isinstance(fd, list) else fd)
    motion = D.get("motion")
    frames = max([i for i, _ in D["dets"]] + [len(motion) if motion is not None else 0]) + 1
    w.close(dict(width=D["width"], height=D["height"], fps=D["fps"], stride=D["stride"], frames=frames),
            motion if motion is not None else np.full((0, 6), np.nan, np.float32))
    (job_dir / "dets.pkl").unlink()


# ------------------------------------------------------------------------------------------ ranges
# A long video is cut into a few time ranges that run side by side in separate processes (worker.py): the
# per-frame Python work (mask outlines, tracking, drawing) then uses several CPU cores instead of one, and
# the GPU stays busy. Short videos run as a single range inside the server process.

def stride_for(settings: dict, fps: float) -> int:
    rate = settings.get("rate")
    if rate is None:
        return max(1, int(settings.get("stride", 1)))
    return 1 if not rate else max(1, round(fps / float(rate)))


def load_passes(quality: str, cls_filter: list[int], cache: dict | None = None):
    """[(model, imgsz, classes)] for this preset. A fresh tracker per pass; weights cached in `cache`."""
    import torch
    from ultralytics import YOLO

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.3, 0)  # leave room for training on a 4 GB card
    cache = {} if cache is None else cache
    plan = MODELS.get(quality, MODELS["balanced"])
    keep = {str(w) for w, _, _ in plan}
    for k in list(cache):
        if k not in keep:
            del cache[k]
    out = []
    for w, imgsz, classes in plan:
        cls = sorted(set(classes) & set(cls_filter))
        if not cls:
            continue
        if str(w) not in cache:
            cache[str(w)] = YOLO(str(w))
        m = cache[str(w)]
        if out and out[-1][0] is m:  # same weights twice in one plan: give the pass its own tracker
            m = YOLO(str(w))
        m.predictor = None  # fresh tracker state
        out.append((m, imgsz, cls))
    return out


def analyse_range(src: Path, s: dict, start: int, end: int | None, stride: int, stop, on_tick=None,
                  thumb: Path | None = None, cache: dict | None = None) -> dict:
    """Run the models on frames [start, end) of src. Track ids are local to this range (1, 2, ...)."""
    from infer import station_rule

    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    cls_filter = sorted(set(int(c) for c in s["classes"]))
    passes = load_passes(s["quality"], cls_filter, cache)
    conf = float(s["conf"])
    aw = 320  # coverage raster width
    ah = max(1, round(aw * H / W))
    nC = len(CLASSES)
    cov, cnt, times, dets, motion = [], [], [], [], []
    tracks: dict[int, dict] = {}
    id_map: dict[tuple[int, int], int] = {}
    last = start - 1
    for i, f, M in analysis_frames(cap, stride, stop, start=start, end=end):
        last = i
        if M is not None:
            motion.append((i, M))
        polys, cl, ids, confs = [], [], [], []
        for k, (model, imgsz, pcls) in enumerate(passes):
            r = model.track(f, imgsz=imgsz, conf=conf, half=True, persist=True, verbose=False,
                            classes=pcls, tracker="bytetrack.yaml", retina_masks=False)[0]
            if r.masks is None or not len(r.masks):
                continue
            pc = r.boxes.cls.int().tolist()
            polys += mask_parts(r)
            cl += pc
            confs += r.boxes.conf.float().tolist()
            # each pass has its own tracker: map (pass, id) to one compact id sequence
            ids += ([id_map.setdefault((k, t), len(id_map) + 1) for t in r.boxes.id.int().tolist()]
                    if r.boxes.id is not None else [-1] * len(pc))
        if polys and s.get("station_rule", True) and 5 in cls_filter:
            main = [max(ps, key=lambda q: cv2.contourArea(q.astype(np.float32))) if ps else np.zeros((0, 2))
                    for ps in polys]
            cl = station_rule(main, cl, (H, W))
        frame_dets, c_cnt = [], np.zeros(nC, int)
        layers = np.zeros((nC, ah, aw), np.uint8)
        for ps, c, tid, cf in zip(polys, cl, ids, confs):
            parts = []
            for p in ps:
                q = cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), 1.2, True).reshape(-1, 2)
                if len(q) >= 3:
                    parts.append(q.astype(np.int16))
            if not parts:
                continue
            frame_dets.append((c, tid, round(cf, 3), parts))
            cv2.fillPoly(layers[c], [(q * [aw / W, ah / H]).astype(np.int32) for q in parts], 1)
            c_cnt[c] += 1
            area = sum(cv2.contourArea(q.astype(np.float32)) for q in parts) / (W * H)
            if tid >= 0:
                tr = tracks.setdefault(tid, dict(id=tid, cls=c, first=i, last=i, hits=0, peak=0.0, votes={}))
                tr["last"], tr["hits"] = i, tr["hits"] + 1
                tr["peak"] = max(tr["peak"], area)
                tr["votes"][c] = tr["votes"].get(c, 0) + 1
        cov.append(layers.reshape(nC, -1).mean(1).astype(np.float32))
        cnt.append(c_cnt)
        times.append(i / fps)
        dets.append((i, pack(frame_dets)))
        if thumb is not None and not thumb.exists():
            cv2.imwrite(str(thumb), cv2.resize(f, (480, round(480 * H / W))), [cv2.IMWRITE_JPEG_QUALITY, 82])
        if on_tick:
            on_tick(i, f, frame_dets)
    cap.release()
    nxt = (last // stride + 1) * stride if last >= start else start
    return dict(width=W, height=H, fps=fps, start=start, end=nxt, dets=dets, cov=cov, cnt=cnt, times=times,
                tracks=tracks, motion=motion, ids=len(id_map))


def preview_jpg(f, frame_dets, style) -> bytes:
    H, W = f.shape[:2]
    small = cv2.resize(f, (960, round(960 * H / W)))
    sc = 960 / W
    view = draw(small, [(c, t, cf, [(q * sc).astype(np.int32) for q in qs]) for c, t, cf, qs in frame_dets],
                style, scale=sc)
    return cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes()


def render_range(src: Path, D: dict, style: dict, ow: int, oh: int, start: int, end: int | None, out_path: Path,
                 stop, on_tick=None):
    """Draw the overlays on frames [start, end) of src into a video-only file at ow x oh."""
    W = D["width"]
    sc = ow / W
    fps = D["fps"]
    out = VideoWriter(out_path, ow, oh, fps)
    lookup = dict(D["dets"])
    stride = D["stride"]
    motion = D.get("motion")
    # the overlay held from the last analysed frame before this range
    a = start - start % stride
    base_dets = unpack(lookup.get(a))
    cur = [(c, t, cf, [(q * sc).astype(np.int32) for q in as_parts(qs)]) for c, t, cf, qs in base_dets]
    i = start
    local = threading.Event()  # ends the decode thread when we leave early
    cap = None

    def source():
        nonlocal cap
        got = 0
        if "h264_nvenc" in encoder():  # NVIDIA card present
            for f in gpu_frames(src, start, fps, (ow, oh), local):
                got += 1
                yield f
        if got == 0:  # no GPU decode for this file: OpenCV on the CPU
            cap = cv2.VideoCapture(str(src))
            if start:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            yield from frames(cap, (ow, oh), local)

    try:
        for f in source():
            if stop.is_set() or (end is not None and i >= end):
                break
            if i in lookup:
                base_dets = unpack(lookup[i])
                cur = [(c, t, cf, [(q * sc).astype(np.int32) for q in as_parts(qs)]) for c, t, cf, qs in base_dets]
            elif i % stride == 0:
                base_dets, cur = [], []
            elif base_dets and (M := held_motion(motion, i, stride)) is not None:
                cur = [(c, t, cf, [(q * sc).astype(np.int32) for q in qs])
                       for c, t, cf, qs in warp_dets(base_dets, M)]
            v = draw(f, cur, style, scale=sc)
            out.write(v)
            i += 1
            if on_tick:
                on_tick(i, v)
    finally:
        local.set()
        if cap is not None:
            cap.release()
        out.close()
    return i - start


def spawn(args: list[str]) -> subprocess.Popen:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen([sys.executable, str(APP / "worker.py"), *args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, bufsize=1,
                            creationflags=flags, cwd=str(APP))


def run_workers(job, cmds: list[list[str]], on_progress) -> None:
    """Run worker processes side by side. Each prints 'P <frames done>' lines; on_progress gets the total.
    Killed if the job is cancelled; raises if any worker fails."""
    procs = [spawn(c) for c in cmds]
    done = [0] * len(procs)
    errs = [""] * len(procs)

    def read_out(k, pr):
        for line in pr.stdout:
            if line.startswith("P "):
                done[k] = int(line.split()[1])

    def read_err(k, pr):
        errs[k] = pr.stderr.read()

    ths = [threading.Thread(target=fn, args=(k, pr), daemon=True)
           for k, pr in enumerate(procs) for fn in (read_out, read_err)]
    for t in ths:
        t.start()
    try:
        while any(pr.poll() is None for pr in procs):
            if job.stop.is_set():
                for pr in procs:
                    pr.kill()
                break
            if any(pr.poll() not in (None, 0) for pr in procs):
                break
            on_progress(sum(done))
            time.sleep(0.3)
    finally:
        for pr in procs:
            if pr.poll() is None:
                pr.kill()
            pr.wait()
        for t in ths:
            t.join(timeout=5)
    if job.stop.is_set():
        return
    for k, pr in enumerate(procs):
        if pr.returncode != 0:
            raise RuntimeError(f"worker {k} failed (exit {pr.returncode}): {errs[k].strip()[-400:]}")


def split(n: int, parts: int, align: int) -> list[tuple[int, int | None]]:
    """Cut [0, n) into `parts` ranges whose starts fall on multiples of align; the last range runs to the end."""
    cuts = [0] + [round(n * k / parts / align) * align for k in range(1, parts)]
    return [(cuts[k], cuts[k + 1] if k + 1 < parts else None) for k in range(parts)]


# ------------------------------------------------------------------------------------------ jobs
@dataclass
class Job:
    id: str
    dir: Path
    meta: dict
    stop: threading.Event = field(default_factory=threading.Event)
    preview: bytes = b""
    deleted: bool = False

    def save(self):
        if self.deleted or not self.dir.exists():  # a deleted job must not reappear after a restart
            return
        tmp = self.dir / "meta.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=1))
        tmp.replace(self.dir / "meta.json")


class Engine:
    def __init__(self):
        JOBS.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self.pending: list[tuple[str, str]] = []  # (job id, task) waiting to start, in order
        self.cv = threading.Condition()
        self.slots = gpu_slots()                    # analysis processes the GPU can hold at once
        self.free = self.slots
        self.render_busy = False                    # one render at a time: renders share the CPU and NVENC
        self.running: dict[str, int] = {}           # job id -> analysis processes it holds
        self.lock = threading.Lock()
        for d in sorted(JOBS.iterdir()):
            if (d / "meta.json").exists():
                try:
                    m = json.loads((d / "meta.json").read_text())
                except (OSError, ValueError):  # damaged by a power cut mid-write: skip it rather than not start
                    print(f"skipping unreadable job {d.name}", file=sys.stderr)
                    continue
                if m.get("status") == "uploading":  # the upload never finished: nothing to keep
                    shutil.rmtree(d, ignore_errors=True)
                    continue
                resume = None
                if m.get("status") in ("queued", "analysing", "rendering"):
                    # interrupted (app closed, laptop restarted): start it again once, then leave it to the user
                    if m.get("resumed", 0) < 1 and (d / m.get("input", "input.mp4")).exists():
                        m["resumed"] = m.get("resumed", 0) + 1
                        resume = "render" if m["status"] == "rendering" and has_dets(d) else "analyse"
                    else:
                        m["status"], m["error"] = "failed", "The app stopped while this video was processing. Run it again."
                job = self.jobs[d.name] = Job(d.name, d, m)
                if resume:
                    self.enqueue(job, resume)
        threading.Thread(target=self._dispatch, daemon=True).start()

    # ---- public
    def create(self, filename: str, owner: str, settings: dict) -> Job:
        jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        d = JOBS / jid
        d.mkdir(parents=True)
        meta = dict(id=jid, owner=owner, name=Path(filename).name, created=time.time(), status="uploading",
                    progress=0.0, stage="Uploading", settings=merge(DEFAULT_SETTINGS, settings))
        job = Job(jid, d, meta)
        job.save()
        with self.lock:
            self.jobs[jid] = job
        return job

    def enqueue(self, job: Job, task="analyse"):
        job.meta.update(status="queued", stage="Waiting for the GPU", progress=0.0, error=None)
        job.stop.clear()
        job.save()
        with self.cv:
            self.pending.append((job.id, task))
            self.cv.notify_all()

    def rerender(self, job: Job, style: dict, out_height: int | None = None):
        job.meta["settings"]["style"] = merge(job.meta["settings"]["style"], style)
        if out_height is not None:
            job.meta["settings"]["out_height"] = int(out_height)
        self.enqueue(job, "render")

    def cancel(self, job: Job):
        job.stop.set()
        self._kill_source(job)

    def delete(self, job: Job):
        job.deleted = True
        job.stop.set()
        self._kill_source(job)
        with self.lock:
            self.jobs.pop(job.id, None)
        shutil.rmtree(job.dir, ignore_errors=True)
        if job.dir.exists():
            # files still open in a worker or ffmpeg that is being stopped (Windows locks them): finish the
            # removal once they have let go
            def later():
                for _ in range(30):
                    time.sleep(1)
                    shutil.rmtree(job.dir, ignore_errors=True)
                    if not job.dir.exists():
                        return
            threading.Thread(target=later, daemon=True).start()

    @staticmethod
    def _kill_source(job: Job):
        """Stop the side-by-side encode (it would keep the GPU busy and hold files open); a retry starts a fresh one."""
        pr = getattr(job, "src_proc", None)
        if pr is not None and pr.poll() is None:
            pr.kill()
            try:
                pr.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            job.src_proc = None

    def queue_position(self, jid: str) -> int:
        with self.cv:
            return next((i + 1 for i, (j, _) in enumerate(self.pending) if j == jid), 0)

    def load(self) -> dict:
        with self.cv:
            return dict(slots=self.slots, used=self.slots - self.free, analysing=len(self.running),
                        rendering=self.render_busy, waiting=len(self.pending))

    # ---- worker
    def _wants(self, job: Job) -> int:
        """Analysis processes this video would use: long videos are cut into ranges, short ones run whole."""
        try:
            cap = cv2.VideoCapture(str(job.dir / job.meta["input"]))
            n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 25.0
            cap.release()
            return ANALYSE_PROCS if not n or n / fps > 120 else 1
        except Exception:
            return 1

    def _dispatch(self):
        """Start waiting jobs as soon as their resources are free: analysis needs GPU slots, a render needs the
        render turn. A job that can't start yet doesn't hold up the ones behind it that can."""
        while True:
            with self.cv:
                start = None
                for k, (jid, task) in enumerate(self.pending):
                    job = self.jobs.get(jid)
                    if not job or job.stop.is_set():
                        self.pending.pop(k)
                        if job:
                            job.meta.update(status="cancelled", stage="Cancelled")
                            job.save()
                        start = "skip"
                        break
                    if task == "analyse" and self.free > 0:
                        # first job takes what it can use; leave a slot for a waiting video if there is one
                        others = sum(1 for j, t in self.pending[k + 1:] if t == "analyse")
                        want = self._wants(job)
                        if want > 1 and self.free < 2 and self.running:
                            continue  # a long video waits for 2+ slots (it keeps them for hours); shorts go ahead
                        give = min(want, self.free - (1 if others and self.free > 1 else 0))
                        self.free -= give
                        self.running[jid] = give
                        self.pending.pop(k)
                        start = (job, task, give)
                        break
                    if task == "render" and not self.render_busy:
                        self.render_busy = True
                        self.pending.pop(k)
                        start = (job, task, 0)
                        break
                if start is None:
                    self.cv.wait(timeout=2)
                    continue
            if start != "skip":
                threading.Thread(target=self._run, args=start, daemon=True).start()

    def _release(self, jid: str, render=False):
        with self.cv:
            self.free += self.running.pop(jid, 0)
            if render:
                self.render_busy = False
            self.cv.notify_all()

    def _render_turn(self, job: Job) -> bool:
        """Wait for the render turn (another video may be drawing its overlays). False if cancelled."""
        with self.cv:
            if self.render_busy:
                job.meta.update(status="rendering", stage="Waiting to draw overlays (another video is being drawn)")
            while self.render_busy and not job.stop.is_set():
                self.cv.wait(timeout=1)
            if job.stop.is_set():
                return False
            self.render_busy = True
            return True

    def _run(self, job: Job, task: str, slots: int):
        has_render = task == "render"
        try:
            if task == "analyse":
                try:
                    self._analyse(job, slots)
                finally:
                    self._release(job.id)  # free the GPU slots before the (CPU-heavy) render
                if not job.stop.is_set():
                    has_render = self._render_turn(job)
            if has_render and not job.stop.is_set():
                self._render(job)
            if job.stop.is_set():
                job.meta.update(status="cancelled", stage="Cancelled")
            else:
                job.meta.update(status="done", stage="Done", progress=1.0, finished=time.time())
        except Exception as e:  # report the failure on the job
            traceback.print_exc()
            job.meta.update(status="failed", error=f"{type(e).__name__}: {e}"[:400])
        finally:
            if has_render:
                self._release(job.id, render=True)
        job.save()

    def _analyse(self, job: Job, slots: int = ANALYSE_PROCS):
        s = job.meta["settings"]
        src = job.dir / job.meta["input"]
        cap, src = open_video(src)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        job.meta["video"] = dict(width=W, height=H, fps=fps, frames=n, duration=n / fps, source=src.name)
        stride = stride_for(s, fps)
        # worker processes keep each video's models, trackers and Python work apart from the others
        chunks = max(1, min(slots, ANALYSE_PROCS)) if n / fps > 120 else 1
        job.meta.update(status="analysing", stage="Finding objects", progress=0.0, analyse_rate=round(fps / stride, 1),
                        workers=chunks)
        job.save()
        self._start_source(job, src)
        t0 = time.time()
        thumb = job.dir / "thumb.jpg"

        def progress(done):
            el = time.time() - t0
            left = (n - done) / max(1e-6, done / el) if done else n / fps  # rough until the first frames are in
            rend = n / RENDER_FPS / RENDER_PROCS
            job.meta.update(progress=min(0.97, el / (el + left + rend)), fps_proc=done / max(el, 1e-6),
                            eta=left + rend)

        if True:
            ranges = split(n, chunks, stride)
            outs = [job.dir / f"part{k}.pkl" for k in range(chunks)]
            prev = [job.dir / f"preview{k}.jpg" for k in range(chunks)]
            cmds = [["analyse", str(job.dir), str(src), str(a), str(-1 if b is None else b), str(stride), str(outs[k]),
                     str(prev[k])] for k, (a, b) in enumerate(ranges)]
            last = [0.0]

            def on_progress(done):
                progress(done)
                if time.time() - last[0] > 0.45:
                    last[0] = time.time()
                    try:  # the first range's preview: it starts at the beginning of the video
                        job.preview = prev[0].read_bytes() or job.preview
                    except OSError:
                        pass

            run_workers(job, cmds, on_progress)
            if job.stop.is_set():
                return
            for pv in prev:
                pv.unlink(missing_ok=True)

            def load_parts():  # one range in memory at a time
                for o in outs:
                    with open(o, "rb") as fh:
                        P = pickle.load(fh)
                    yield P
                    del P
                    o.unlink(missing_ok=True)

            parts = load_parts()
        if job.stop.is_set():
            return
        # merge ranges: track ids continue from one range to the next
        writer = DetsWriter(job.dir)
        cov, cnt, times, tracks = [], [], [], {}
        motion = np.full((n + 64, 6), np.nan, np.float32)
        off, end = 0, 0
        for P in parts:
            for i, pk in P["dets"]:
                if pk is not None and off:
                    pk = (pk[0], np.where(pk[1] >= 0, pk[1] + off, pk[1]).astype(np.int32), *pk[2:])
                writer.add(i, pk)
            cov += P["cov"]
            cnt += P["cnt"]
            times += P["times"]
            for tid, tr in P["tracks"].items():
                tracks[tid + off] = dict(tr, id=tid + off)
            for i, M in P["motion"]:
                if i < len(motion):
                    motion[i] = M.ravel()
            off += P["ids"]
            end = max(end, P["end"])
        i = min(n, end) if n > 1 else end
        writer.close(dict(width=W, height=H, fps=fps, stride=stride, frames=i), motion[:i])
        (job.dir / "dets.pkl").unlink(missing_ok=True)
        job.meta["video"]["frames"] = i
        job.meta["video"]["duration"] = i / fps
        job.meta["analyse_seconds"] = time.time() - t0
        self._stats(job, np.array(cov), np.array(cnt), np.array(times), tracks, fps, stride)

    def _start_source(self, job: Job, src: Path):
        """The plain side-by-side video, encoded on the GPU while the analysis runs."""
        if (job.dir / "source.mp4").exists() or getattr(job, "src_proc", None):
            return
        ow, oh = out_size(job)
        job.src_proc = subprocess.Popen(source_cmd(src, job.dir / "source.tmp.mp4", ow, oh, gpu=True),
                                        stdin=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def _finish_source(self, job: Job):
        pr = getattr(job, "src_proc", None)
        if (job.dir / "source.mp4").exists() and pr is None:
            return
        src = job.dir / job.meta["video"]["source"]
        if pr is None:
            self._start_source(job, src)
            pr = job.src_proc
        if job.stop.is_set():
            pr.kill()
        err = pr.stderr.read().decode(errors="replace")
        code = pr.wait()
        job.src_proc = None
        if job.stop.is_set():
            return
        if code != 0:  # e.g. a 10-bit source NVENC can't take: use the CPU
            print("GPU source encode failed, using the CPU:", err[-200:], file=sys.stderr)
            ow, oh = out_size(job)
            code = subprocess.run(source_cmd(src, job.dir / "source.tmp.mp4", ow, oh, gpu=False),
                                  capture_output=True).returncode
        if code == 0:
            (job.dir / "source.tmp.mp4").replace(job.dir / "source.mp4")

    def _stats(self, job, cov, cnt, times, tracks, fps, stride):
        nC = len(CLASSES)
        if len(times) == 0:
            cov, cnt, times = np.zeros((1, nC)), np.zeros((1, nC), int), np.zeros(1)
        min_hits = max(3, round(0.25 * fps / stride))  # a real object stays in view for a quarter second
        objects = []
        for tr in tracks.values():
            if tr["hits"] < min_hits:
                continue
            c = max(tr["votes"], key=tr["votes"].get)
            objects.append(dict(id=tr["id"], cls=c, first=round(tr["first"] / fps, 2), last=round(tr["last"] / fps, 2),
                                seen=round((tr["last"] - tr["first"]) / fps, 2), peak=round(100 * tr["peak"], 2)))
        objects.sort(key=lambda o: o["first"])
        per = []
        for c in range(nC):
            col = cov[:, c]
            pk = int(col.argmax())
            per.append(dict(cls=c, objects=sum(o["cls"] == c for o in objects), mean=round(100 * float(col.mean()), 2),
                            peak=round(100 * float(col.max()), 2), peak_t=round(float(times[pk]), 2),
                            presence=round(100 * float((cnt[:, c] > 0).mean()), 1),
                            first=(round(float(times[np.argmax(cnt[:, c] > 0)]), 2) if (cnt[:, c] > 0).any() else None),
                            per_frame=round(float(cnt[:, c].mean()), 2)))
        # timeline: at most 600 points (one per pixel column of the chart is plenty)
        k = max(1, int(np.ceil(len(times) / 600)))
        m = len(times) // k * k or len(times)
        tl_t = times[:m].reshape(-1, k).mean(1) if m >= k else times
        tl_cov = cov[:m].reshape(-1, k, nC).mean(1) if m >= k else cov
        tl_cnt = cnt[:m].reshape(-1, k, nC).mean(1) if m >= k else cnt
        stats = dict(classes=[dict(id=c, name=CLASSES[c], color=COLORS[c]) for c in range(nC)], order=DISPLAY_ORDER,
                     continuous=list(CONTINUOUS),
                     duration=float(job.meta["video"]["duration"]), analysed=int(len(times)),
                     per_class=per, objects=objects,
                     timeline=dict(t=[round(float(x), 3) for x in tl_t],
                                   coverage=[[round(100 * float(v), 2) for v in tl_cov[:, c]] for c in range(nC)],
                                   count=[[round(float(v), 2) for v in tl_cnt[:, c]] for c in range(nC)]))
        (job.dir / "stats.json").write_text(json.dumps(stats))

    def _render(self, job: Job):
        s = job.meta["settings"]
        if not (job.dir / "dets/index.json").exists():  # job analysed by an older version
            job.meta.update(status="rendering", stage="Preparing detections")
            job.save()
            run_workers(job, [["convert", str(job.dir)]], lambda done: None)
            if job.stop.is_set():
                return
        fps = dets_info(job.dir)["fps"]
        ow, oh = out_size(job)
        src = job.dir / job.meta["video"]["source"]
        n = job.meta["video"]["frames"]
        first_render = not (job.dir / "source.mp4").exists()
        job.meta.update(status="rendering", stage="Drawing overlays", progress=max(job.meta.get("progress", 0), 0.0))
        job.save()
        if first_render and not getattr(job, "src_proc", None):
            self._start_source(job, src)
        chunks = RENDER_PROCS if n > 3000 else 1
        base = min(0.95, float(job.meta.get("progress") or 0)) if first_render and job.meta.get("analyse_seconds") else 0.0
        t0 = time.time()

        def progress(done):
            el = time.time() - t0
            job.meta.update(progress=base + (1 - base) * done / max(1, n), fps_proc=done / max(el, 1e-6),
                            eta=(n - done) / max(1e-6, done / max(el, 1e-6)) if done else n / RENDER_FPS / chunks)

        parts = [job.dir / f"overlay.part{k}.mp4" for k in range(chunks)]
        try:
            if chunks == 1:
                last = [0.0]

                def tick(i, v):
                    if time.time() - last[0] > 0.45:
                        last[0] = time.time()
                        job.preview = cv2.imencode(".jpg", cv2.resize(v, (960, round(960 * oh / ow))),
                                                   [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes()
                        progress(i)

                render_range(src, load_dets(job.dir), s["style"], ow, oh, 0, None, parts[0], job.stop, tick)
                if job.stop.is_set():
                    return
            else:
                ranges = split(n, chunks, 1)
                prev = [job.dir / f"preview{k}.jpg" for k in range(chunks)]
                (job.dir / "style.json").write_text(json.dumps(dict(style=s["style"], size=[ow, oh])))
                cmds = [["render", str(job.dir), str(src), str(a), str(-1 if b is None else b), str(parts[k]),
                         str(prev[k])] for k, (a, b) in enumerate(ranges)]
                last = [0.0]

                def on_progress(done):
                    progress(done)
                    if time.time() - last[0] > 0.45:
                        last[0] = time.time()
                        try:
                            job.preview = prev[0].read_bytes() or job.preview
                        except OSError:
                            pass

                run_workers(job, cmds, on_progress)
                for pv in prev:
                    pv.unlink(missing_ok=True)
                if job.stop.is_set():
                    return
            # join the parts (no re-encode) and add the source's audio
            lst = job.dir / "parts.txt"
            lst.write_text("".join(f"file '{pp.name}'\n" for pp in parts))
            cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst)]
            if s.get("audio", True):
                cmd += ["-i", str(src), "-map", "0:v", "-map", "1:a?", "-c:a", "aac", "-b:a", "128k", "-shortest"]
            cmd += ["-c:v", "copy", "-movflags", "+faststart", str(job.dir / "overlay.tmp.mp4")]
            r = subprocess.run(cmd, capture_output=True, cwd=str(job.dir))
            if r.returncode != 0:
                raise RuntimeError(f"joining the video failed: {r.stderr.decode(errors='replace').strip()[-300:]}")
            lst.unlink(missing_ok=True)
        finally:
            for pp in parts:
                pp.unlink(missing_ok=True)
            if first_render:
                self._finish_source(job)
        if not job.stop.is_set():
            (job.dir / "overlay.tmp.mp4").replace(job.dir / "overlay.mp4")
            job.meta["render_seconds"] = time.time() - t0
            job.meta["out_size"] = [ow, oh]
            job.meta["version"] = job.meta.get("version", 0) + 1


def draw(img, dets, style, scale=1.0):
    """Filled masks + outlines (+ optional labels) in one blend; dets polygons already in img pixels."""
    if not dets:
        return img
    colors = {int(k): hex_bgr(v) for k, v in style.get("colors", COLORS).items()}
    hidden = set(int(c) for c in style.get("hidden", []))
    a = float(style.get("opacity", 0.42))
    lw = max(1, round(int(style.get("outline", 2)) * max(scale, 0.6) * img.shape[0] / 1080 * 1.5)) \
        if style.get("outline", 2) else 0
    ov = img.copy()
    for c, _, _, qs in dets:
        if c not in hidden:
            cv2.fillPoly(ov, as_parts(qs), colors.get(c, (255, 255, 255)))
    out = cv2.addWeighted(ov, a, img, 1 - a, 0) if a > 0 else img.copy()
    if lw:
        for c, _, _, qs in dets:
            if c not in hidden:
                cv2.polylines(out, as_parts(qs), True, colors.get(c, (255, 255, 255)), lw, cv2.LINE_AA)
    if style.get("labels", True) or style.get("ids"):
        fs = max(0.4, img.shape[0] / 1500)
        th = max(1, round(fs * 2))
        for c, tid, _, qs in dets:
            q = max(as_parts(qs), key=lambda p: cv2.contourArea(p.astype(np.float32)))
            if c in hidden or cv2.contourArea(q.astype(np.float32)) < 0.004 * img.shape[0] * img.shape[1]:
                continue
            m = q.mean(0).astype(int)
            text = (CLASSES[c] if style.get("labels", True) else "") + (f" #{tid}" if style.get("ids") and tid >= 0 else "")
            (tw, tht), _ = cv2.getTextSize(text.strip(), cv2.FONT_HERSHEY_SIMPLEX, fs, th)
            x, y = int(m[0] - tw / 2), int(m[1])
            cv2.rectangle(out, (x - 4, y - tht - 5), (x + tw + 4, y + 5), colors.get(c, (0, 0, 0)), -1)
            cv2.putText(out, text.strip(), (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
    return out
