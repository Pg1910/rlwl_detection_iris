"""One time range of a long video, run in its own process so several ranges use several CPU cores.

  python worker.py analyse <job_dir> <src> <start> <end|-1> <stride> <out.pkl> <preview.jpg>
  python worker.py render  <job_dir> <src> <start> <end|-1> <out.mp4> <preview.jpg>
  python worker.py convert <job_dir>          (old dets.pkl -> segmented store)

Prints 'P <frames done>' lines for the parent's progress bar; exits non-zero with the error on stderr.
"""
import json, pickle, sys, threading, time
from pathlib import Path

import cv2

import engine


def main():
    if sys.argv[1] == "convert":
        engine.convert_legacy(Path(sys.argv[2]))
        return
    mode, job_dir, src = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    start, end = int(sys.argv[4]), int(sys.argv[5])
    end = None if end < 0 else end
    stop = threading.Event()
    last = [0.0]

    def report(done, jpg=None):
        if time.time() - last[0] > 0.4:
            last[0] = time.time()
            print("P", done, flush=True)
            if jpg is not None:
                try:  # the server may be reading the previous preview; skipping one is fine
                    tmp = preview.with_suffix(".tmp")
                    tmp.write_bytes(jpg())
                    tmp.replace(preview)
                except OSError:
                    pass

    if mode == "analyse":
        stride, out, preview = int(sys.argv[6]), Path(sys.argv[7]), Path(sys.argv[8])
        s = json.loads((job_dir / "meta.json").read_text())["settings"]
        thumb = job_dir / "thumb.jpg" if start == 0 else None
        R = engine.analyse_range(src, s, start, end, stride, stop,
                                 lambda i, f, fd: report(i + 1 - start, lambda: engine.preview_jpg(f, fd, s["style"])),
                                 thumb)
        tmp = out.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(R, fh, protocol=5)
        tmp.replace(out)
        print("P", (R["end"] - start), flush=True)
    elif mode == "render":
        out, preview = Path(sys.argv[6]), Path(sys.argv[7])
        cfg = json.loads((job_dir / "style.json").read_text())
        D = engine.load_dets(job_dir, start, end)
        ow, oh = cfg["size"]
        done = engine.render_range(src, D, cfg["style"], ow, oh, start, end, out, stop,
                                   lambda i, v: report(i - start, lambda: cv2.imencode(
                                       ".jpg", cv2.resize(v, (960, round(960 * oh / ow))),
                                       [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes()))
        print("P", done, flush=True)
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
