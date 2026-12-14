"""
Akshaa-infra web app (local): python server.py  ->  http://127.0.0.1:8600
"""
from __future__ import annotations

import asyncio, csv, io, json, shutil, subprocess, time
from pathlib import Path
from urllib.parse import quote

import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

import auth
from engine import CLASSES, COLORS, DEFAULT_SETTINGS, DISPLAY_ORDER, TILE_WEIGHTS, Engine, has_dets, merge

APP = Path(__file__).parent
STATIC = APP / "static"
COOKIE = "akshaa_session"
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".flv", ".webm", ".mts", ".m2ts", ".ts", ".3gp",
             ".mpg", ".mpeg", ".dav", ".h264", ".hevc"}

app = FastAPI(title="Akshaa-infra", docs_url=None, redoc_url=None)
engine = Engine()
throttle = auth.Throttle()


def current(request: Request) -> str:
    email = auth.read_token(request.cookies.get(COOKIE))
    if not email:
        raise HTTPException(401, "Sign in to continue.")
    return email


def job_of(jid: str, email: str):
    job = engine.jobs.get(jid)
    if not job or job.meta.get("owner") != email:
        raise HTTPException(404, "This analysis no longer exists.")
    return job


def public(job) -> dict:
    # dict() copies in one step under the GIL; iterating job.meta directly can fail while a worker thread
    # adds a key to it ("dictionary changed size during iteration")
    m = dict(job.meta)
    m.pop("owner", None)
    m["queue"] = engine.queue_position(job.id) if m.get("status") == "queued" else 0
    return m


@app.middleware("http")
async def headers(request: Request, call_next):
    r = await call_next(request)
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["Referrer-Policy"] = "same-origin"
    if request.url.path.startswith(("/static/fonts", "/static/img")):
        r.headers["Cache-Control"] = "public, max-age=604800"
    elif request.url.path.startswith(("/static/css", "/static/js")):
        r.headers["Cache-Control"] = "no-cache"  # always check for a newer version (cheap 304 otherwise)
    return r


# ------------------------------------------------------------------------------------------ pages
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    if not auth.read_token(request.cookies.get(COOKIE)):
        return RedirectResponse("/login")
    return FileResponse(STATIC / "app.html", headers={"Cache-Control": "no-cache"})


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    if auth.read_token(request.cookies.get(COOKIE)):
        return RedirectResponse("/")
    return FileResponse(STATIC / "login.html", headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")


# ------------------------------------------------------------------------------------------- auth
@app.post("/api/login")
async def login(request: Request):
    ip = request.client.host if request.client else "?"
    wait = throttle.blocked(ip)
    if wait:
        return JSONResponse({"error": f"Too many attempts. Try again in {wait} seconds."}, 429)
    try:
        body = await request.json()
        email, pw = str(body.get("email", "")), str(body.get("password", ""))
    except Exception:
        return JSONResponse({"error": "The sign-in request couldn't be read. Reload the page and try again."}, 400)
    if not auth.check(email, pw):
        throttle.fail(ip)
        return JSONResponse({"error": "That email and password don't match. Check both and try again."}, 401)
    throttle.ok(ip)
    r = JSONResponse({"ok": True})
    r.set_cookie(COOKIE, auth.make_token(email.strip().lower()), httponly=True, samesite="strict",
                 max_age=auth.SESSION_HOURS * 3600)
    return r


@app.post("/api/logout")
def logout():
    r = JSONResponse({"ok": True})
    r.delete_cookie(COOKIE)
    return r


@app.get("/api/me")
def me(email: str = Depends(current)):
    u = auth.user(email)
    u["prefs"] = merge({"settings": DEFAULT_SETTINGS, "theme": "dark"}, u.get("prefs"))
    u["classes"] = [dict(id=i, name=n, color=COLORS[i]) for i, n in enumerate(CLASSES)]
    u["order"] = DISPLAY_ORDER
    u["detail_model"] = "tiles" if TILE_WEIGHTS.exists() else "full"
    return u


@app.put("/api/prefs")
async def prefs(request: Request, email: str = Depends(current)):
    p = await request.json()
    if not isinstance(p, dict):
        raise HTTPException(400, "Settings couldn't be read.")
    auth.save_prefs(email, {"settings": merge(DEFAULT_SETTINGS, p.get("settings")), "theme": p.get("theme", "dark")})
    return {"ok": True}


# ------------------------------------------------------------------------------------------- jobs
@app.post("/api/jobs")
async def upload(file: UploadFile = File(...), settings: str = Form("{}"), email: str = Depends(current)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(415, f"“{ext or 'this file'}” isn't a video format Akshaa-infra reads. "
                                 "Use MP4, MOV, AVI, MKV, MTS or another common video file.")
    try:
        opts = json.loads(settings or "{}")
        assert isinstance(opts, dict)
    except Exception:
        raise HTTPException(400, "The analysis settings couldn't be read. Reload the page and try again.")
    job = engine.create(file.filename or f"video{ext}", email, opts)
    dst = job.dir / f"input{ext}"
    try:
        # copy in a worker thread: a multi-GB video must not stall the server (progress, other pages) meanwhile
        def save():
            with open(dst, "wb") as fh:
                shutil.copyfileobj(file.file, fh, 16 << 20)
        await run_in_threadpool(save)
        if dst.stat().st_size == 0:
            raise HTTPException(400, "This file is empty. Choose the video again.")
    except BaseException:
        engine.delete(job)  # never leave a half-uploaded job behind in the library
        raise
    job.meta["input"] = dst.name
    job.meta["size_mb"] = round(dst.stat().st_size / 2**20, 1)
    engine.enqueue(job)
    return public(job)


@app.get("/api/jobs")
def jobs(email: str = Depends(current)):
    out = [public(j) for j in engine.jobs.values() if j.meta.get("owner") == email]
    return sorted(out, key=lambda m: -m["created"])


@app.get("/api/jobs/{jid}")
def job(jid: str, email: str = Depends(current)):
    return public(job_of(jid, email))


@app.delete("/api/jobs/{jid}")
def delete(jid: str, email: str = Depends(current)):
    engine.delete(job_of(jid, email))
    return {"ok": True}


@app.post("/api/jobs/{jid}/cancel")
def cancel(jid: str, email: str = Depends(current)):
    engine.cancel(job_of(jid, email))
    return {"ok": True}


BUSY = ("uploading", "queued", "analysing", "rendering")


@app.post("/api/jobs/{jid}/retry")
def retry(jid: str, email: str = Depends(current)):
    j = job_of(jid, email)
    if j.meta.get("status") in BUSY:
        raise HTTPException(409, "This video is already being processed.")
    if not (j.dir / j.meta.get("input", "")).is_file():
        raise HTTPException(409, "The original video is missing. Upload it again as a new analysis.")
    engine.enqueue(j, "analyse")
    return public(j)


@app.post("/api/jobs/{jid}/render")
async def rerender(jid: str, request: Request, email: str = Depends(current)):
    j = job_of(jid, email)
    if not has_dets(j.dir):
        raise HTTPException(409, "Finish the analysis before changing the overlay style.")
    if j.meta.get("status") in BUSY:
        raise HTTPException(409, "This video is already being updated. Wait for it to finish.")
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "The request couldn't be read.")
    engine.rerender(j, body.get("style", {}), body.get("out_height"))
    return public(j)


@app.get("/api/jobs/{jid}/events")
async def events(jid: str, request: Request, email: str = Depends(current)):
    j = job_of(jid, email)

    async def stream():
        last = None
        while not await request.is_disconnected():
            m = json.dumps(public(j))
            if m != last:
                last = m
                yield f"data: {m}\n\n"
            if j.meta.get("status") in ("done", "failed", "cancelled"):
                break
            await asyncio.sleep(0.4)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{jid}/preview.jpg")
def preview(jid: str, email: str = Depends(current)):
    j = job_of(jid, email)
    if j.preview:
        return Response(j.preview, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    t = j.dir / "thumb.jpg"
    if t.exists():
        return FileResponse(t)
    raise HTTPException(404)


@app.get("/api/jobs/{jid}/thumb.jpg")
def thumb(jid: str, email: str = Depends(current)):
    t = job_of(jid, email).dir / "thumb.jpg"
    if not t.exists():
        raise HTTPException(404)
    return FileResponse(t, headers={"Cache-Control": "private, max-age=86400"})


@app.get("/api/jobs/{jid}/stats")
def stats(jid: str, email: str = Depends(current)):
    p = job_of(jid, email).dir / "stats.json"
    if not p.exists():
        raise HTTPException(404, "Statistics appear when the analysis finishes.")
    return FileResponse(p, media_type="application/json")


@app.get("/api/jobs/{jid}/video/{kind}")
def video(jid: str, kind: str, request: Request, download: int = 0, email: str = Depends(current)):
    j = job_of(jid, email)
    if kind not in ("overlay", "source"):
        raise HTTPException(404)
    p = j.dir / f"{kind}.mp4"
    if not p.exists():
        raise HTTPException(404, "The video is still being prepared.")
    name = f"{Path(j.meta['name']).stem}_{'akshaa' if kind == 'overlay' else 'original'}.mp4"
    return FileResponse(p, media_type="video/mp4", filename=name if download else None,
                        content_disposition_type="attachment" if download else "inline")


@app.get("/api/jobs/{jid}/export/{fmt}")
def export(jid: str, fmt: str, email: str = Depends(current)):
    j = job_of(jid, email)
    p = j.dir / "stats.json"
    if not p.exists():
        raise HTTPException(404)
    s = json.loads(p.read_text())
    stem = Path(j.meta["name"]).stem
    if fmt == "json":
        return Response(json.dumps(dict(video=j.meta.get("video"), settings=j.meta["settings"], **s), indent=1),
                        media_type="application/json", headers=attachment(f"{stem}_akshaa_report.json"))
    buf = io.StringIO()
    w = csv.writer(buf)
    if fmt == "classes":
        w.writerow(["class", "objects", "mean_coverage_pct", "peak_coverage_pct", "peak_time_s", "presence_pct",
                    "first_seen_s", "avg_per_frame"])
        for r in s["per_class"]:
            w.writerow([CLASSES[r["cls"]], r["objects"], r["mean"], r["peak"], r["peak_t"], r["presence"], r["first"],
                        r["per_frame"]])
    elif fmt == "objects":
        w.writerow(["object_id", "class", "first_seen_s", "last_seen_s", "seconds_in_view", "peak_frame_area_pct"])
        for o in s["objects"]:
            w.writerow([o["id"], CLASSES[o["cls"]], o["first"], o["last"], o["seen"], o["peak"]])
    elif fmt == "timeline":
        w.writerow(["time_s"] + [f"{c}_coverage_pct" for c in CLASSES])
        for k, t in enumerate(s["timeline"]["t"]):
            w.writerow([t] + [s["timeline"]["coverage"][c][k] for c in range(len(CLASSES))])
    else:
        raise HTTPException(404)
    # utf-8-sig: Excel then shows non-English text correctly
    return Response(buf.getvalue().encode("utf-8-sig"), media_type="text/csv; charset=utf-8",
                    headers=attachment(f"{stem}_akshaa_{fmt}.csv"))


def attachment(name: str) -> dict:
    """Download header that works for any file name: an ASCII fallback plus the real name (RFC 6266), so names
    with Hindi text, quotes or emoji never break the response."""
    ascii_name = "".join(ch if 32 <= ord(ch) < 127 and ch not in '"\\' else "_" for ch in name)
    return {"Content-Disposition": f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(name)}"}


# ----------------------------------------------------------------------------------------- system
_gpu_cache = {"t": 0, "v": None}


@app.get("/api/system")
def system(email: str = Depends(current)):
    if time.time() - _gpu_cache["t"] > 3:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
            n, used, total, util, temp = [x.strip() for x in out.strip().split(",")]
            _gpu_cache["v"] = dict(name=n.replace("NVIDIA GeForce ", ""), used=int(used), total=int(total),
                                   util=int(util), temp=int(temp))
        except Exception:
            _gpu_cache["v"] = None
        _gpu_cache["t"] = time.time()
    busy = sum(j.meta.get("status") in ("queued", "analysing", "rendering") for j in engine.jobs.values())
    return {"gpu": _gpu_cache["v"], "busy": busy, "load": engine.load()}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8600, log_level="warning")
