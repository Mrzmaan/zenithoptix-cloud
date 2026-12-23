import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "300"))
MAX_CONCURRENT_JOBS = int(os.getenv("MAX_CONCURRENT_JOBS", "2"))
FFMPEG_TIMEOUT_SEC = int(os.getenv("FFMPEG_TIMEOUT_SEC", "900"))
JOB_TTL_SEC = int(os.getenv("JOB_TTL_SEC", "1200"))
DOWNLOADED_TTL_SEC = int(os.getenv("DOWNLOADED_TTL_SEC", "180"))

ALLOWED_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
job_semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)
JOBS: dict[str, dict[str, Any]] = {}

app = FastAPI(title="ZenithOptix Turbo Cloud API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "Content-Length"],
)


def cleanup_dir(path: str | None) -> None:
    if path:
        shutil.rmtree(path, ignore_errors=True)


def prune_expired_jobs() -> None:
    now = time.time()
    to_delete = []
    for jid, job in list(JOBS.items()):
        status = job.get("status")
        if status in {"queued", "processing"}:
            continue
        downloaded_at = job.get("downloaded_at")
        finished_at = job.get("finished_at") or job.get("created_at", now)
        if downloaded_at and (now - downloaded_at) > DOWNLOADED_TTL_SEC:
            to_delete.append(jid)
        elif (now - finished_at) > JOB_TTL_SEC:
            to_delete.append(jid)

    for jid in to_delete:
        job = JOBS.pop(jid, None)
        if job:
            cleanup_dir(job.get("work_dir"))


def probe_duration(input_path: str) -> float:
    try:
        cmd = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            input_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if res.returncode == 0:
            data = json.loads(res.stdout or "{}")
            dur = float(data.get("format", {}).get("duration", 0))
            if dur > 0:
                return dur
    except Exception:
        pass
    return 0.0


def parse_ffmpeg_time_sec(value: str) -> float | None:
    try:
        parts = value.strip().split(":")
        if len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
    except Exception:
        pass
    return None


def build_ffmpeg_args(
    input_path: str,
    output_path: str,
    preset: str,
    resolution: str,
    aspect: str,
    fps: str,
    target_mb: int,
    clarity: bool,
    audio_clean: bool,
    duration_sec: float | None = None,
    with_progress: bool = False,
) -> list[str]:
    base_prefix = ["ffmpeg", "-y"]
    if with_progress:
        base_prefix.extend(["-progress", "pipe:1", "-nostats"])

    if preset == "remux":
        return base_prefix + [
            "-i", input_path,
            "-map_metadata", "-1",
            "-c", "copy",
            "-movflags", "+faststart",
            output_path,
        ]

    if resolution == "2160p":
        w, h = 2160, 3840
    elif resolution == "1440p":
        w, h = 1440, 2560
    else:
        w, h = 1080, 1920

    # Faster high-quality scaler for heavy 2K/4K or 120FPS workloads on CPU
    is_heavy = (resolution in {"2160p", "1440p"} or fps == "120" or preset == "ultra4k")
    scale_flag = "bicubic" if is_heavy else "lanczos"

    filters = []
    if aspect == "crop":
        filters.append(
            f"scale={w}:{h}:force_original_aspect_ratio=increase:flags={scale_flag},"
            f"crop={w}:{h},setsar=1"
        )
    elif aspect == "pad":
        filters.append(
            f"scale={w}:{h}:force_original_aspect_ratio=decrease:flags={scale_flag},"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
        )
    else:
        filters.append(
            f"scale='min({h},iw)':'min({h},ih)':force_original_aspect_ratio=decrease:flags={scale_flag},"
            f"scale=trunc(iw/2)*2:trunc(ih/2)*2"
        )

    if clarity:
        filters.append("unsharp=5:5:0.55:5:5:0.0,eq=contrast=1.04:saturation=1.05")

    args = base_prefix + ["-i", input_path, "-map_metadata", "-1"]

    if filters:
        args.extend(["-vf", ",".join(filters)])

    if fps in {"30", "60", "120"}:
        args.extend(["-r", fps])

    # Dynamic H.264 Level for 1080p / 2K / 4K 120FPS compatibility
    h264_level = "4.2"
    if resolution == "2160p" and fps == "120":
        h264_level = "6.0"
    elif resolution == "2160p" or fps == "120":
        h264_level = "5.2"
    elif resolution == "1440p":
        h264_level = "5.1"

    args.extend([
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-profile:v", "high",
        "-level", h264_level,
        "-threads", "0",
    ])

    if preset == "ultra4k" or resolution == "2160p":
        args.extend(["-preset", "ultrafast", "-crf", "18", "-maxrate", "45M", "-bufsize", "90M"])
    elif preset == "crisp":
        enc_preset = "superfast" if (fps == "120" or resolution == "1440p") else "veryfast"
        mr = "25M" if resolution == "1440p" else "15M"
        bs = "50M" if resolution == "1440p" else "30M"
        args.extend(["-preset", enc_preset, "-crf", "19", "-maxrate", mr, "-bufsize", bs])
    elif preset == "lite":
        args.extend(["-preset", "ultrafast", "-crf", "23", "-maxrate", "8M", "-bufsize", "16M"])
    elif preset == "target":
        safe_mb = max(5, min(250, target_mb))
        dur = duration_sec if (duration_sec and duration_sec > 0) else probe_duration(input_path)
        dur = max(1.0, dur or 30.0)
        total_kbps = (safe_mb * 8192 * 0.92) / dur
        audio_kbps = 128
        video_kbps = max(600, min(35000, int(total_kbps - audio_kbps)))
        enc_preset = "superfast" if is_heavy else "veryfast"
        args.extend([
            "-preset", enc_preset,
            "-b:v", f"{video_kbps}k",
            "-maxrate", f"{int(video_kbps * 1.25)}k",
            "-bufsize", f"{video_kbps * 2}k",
        ])
    else:
        enc_preset = "superfast" if is_heavy else "veryfast"
        args.extend(["-preset", enc_preset, "-crf", "19", "-maxrate", "15M", "-bufsize", "30M"])

    if audio_clean:
        ab = "128k" if preset == "target" else "192k"
        args.extend(["-c:a", "aac", "-b:a", ab, "-ar", "48000", "-ac", "2"])
    else:
        args.extend(["-c:a", "copy"])

    args.extend(["-movflags", "+faststart", output_path])
    return args


def run_ffmpeg_sync(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=FFMPEG_TIMEOUT_SEC,
    )
    return proc.returncode, proc.stderr[-800:] if proc.stderr else ""


def run_ffmpeg_with_progress(cmd: list[str], job: dict[str, Any], total_duration: float) -> tuple[int, str]:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        universal_newlines=True,
    )

    err_lines: deque[str] = deque(maxlen=40)

    def drain_stderr() -> None:
        assert proc.stderr is not None
        try:
            for line in proc.stderr:
                stripped = line.strip()
                if stripped:
                    err_lines.append(stripped)
        except Exception:
            pass

    stderr_thread = threading.Thread(target=drain_stderr, daemon=True)
    stderr_thread.start()

    start_ts = time.monotonic()
    last_fps = ""
    last_speed = ""
    timed_out = False

    assert proc.stdout is not None
    try:
        for raw_line in proc.stdout:
            if (time.monotonic() - start_ts) > FFMPEG_TIMEOUT_SEC:
                timed_out = True
                proc.kill()
                break

            line = raw_line.strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)

            if key == "fps" and val and val != "N/A":
                last_fps = val.strip()
            elif key == "speed" and val and val != "N/A":
                last_speed = val.strip()
            elif key == "out_time_us" and total_duration > 0:
                try:
                    us = int(val)
                    if us > 0:
                        sec = us / 1_000_000.0
                        pct = int(min(99, max(1, (sec / total_duration) * 100)))
                        job["progress"] = max(job.get("progress", 0), pct)
                except ValueError:
                    pass
            elif key == "out_time" and total_duration > 0:
                sec = parse_ffmpeg_time_sec(val)
                if sec is not None and sec > 0:
                    pct = int(min(99, max(1, (sec / total_duration) * 100)))
                    job["progress"] = max(job.get("progress", 0), pct)
            elif key == "progress":
                parts = []
                if last_fps:
                    parts.append(f"fps {last_fps}")
                if last_speed:
                    parts.append(f"speed {last_speed}")
                if parts:
                    job["detail"] = " • ".join(parts)
                if val.strip() == "end":
                    job["progress"] = 99
    finally:
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        stderr_thread.join(timeout=2)

    if timed_out:
        return -1, f"Video encoding timed out after {FFMPEG_TIMEOUT_SEC}s."

    return proc.returncode, "\n".join(err_lines)[-800:]


async def save_upload_to_disk(file: UploadFile, input_path: str) -> int:
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    with open(input_path, "wb") as out_f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds {MAX_UPLOAD_MB} MB server limit.",
                )
            out_f.write(chunk)
    if written == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return written


async def execute_background_job(job_id: str) -> None:
    job = JOBS.get(job_id)
    if not job:
        return

    try:
        async with job_semaphore:
            job["status"] = "processing"
            job["stage"] = "encoding"
            job["progress"] = 1
            job["detail"] = "Starting FFmpeg..."

            duration = await asyncio.to_thread(probe_duration, job["input_path"])
            cmd = build_ffmpeg_args(
                input_path=job["input_path"],
                output_path=job["output_path"],
                preset=job["preset"],
                resolution=job["resolution"],
                aspect=job["aspect"],
                fps=job["fps"],
                target_mb=job["target_mb"],
                clarity=job["clarity"],
                audio_clean=job["audio_clean"],
                duration_sec=duration,
                with_progress=True,
            )

            code, err_tail = await asyncio.to_thread(run_ffmpeg_with_progress, cmd, job, duration)

            if code != 0 or not os.path.exists(job["output_path"]) or os.path.getsize(job["output_path"]) < 100:
                job["status"] = "error"
                job["stage"] = "error"
                job["error"] = f"FFmpeg encoding failed: {err_tail}" if err_tail else "FFmpeg encoding failed."
                job["finished_at"] = time.time()
                cleanup_dir(job.get("work_dir"))
                job["work_dir"] = None
                return

            # Remove source input immediately to save container disk space
            try:
                if os.path.exists(job["input_path"]):
                    os.remove(job["input_path"])
            except Exception:
                pass

            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["output_size"] = os.path.getsize(job["output_path"])
            job["finished_at"] = time.time()
    except Exception as exc:
        job["status"] = "error"
        job["stage"] = "error"
        job["error"] = str(exc)
        job["finished_at"] = time.time()
        cleanup_dir(job.get("work_dir"))
        job["work_dir"] = None


@app.get("/")
async def root():
    return {"service": "ZenithOptix Turbo Cloud", "version": "2.0.0", "status": "running", "health": "/health"}


@app.get("/health")
async def health():
    prune_expired_jobs()
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    return JSONResponse(
        status_code=200 if ffmpeg_ok else 503,
        content={
            "status": "ok" if ffmpeg_ok else "error",
            "engine": "ZenithOptix Turbo Cloud",
            "version": "2.0.0",
            "ffmpeg": ffmpeg_ok,
            "async_jobs": True,
            "max_upload_mb": MAX_UPLOAD_MB,
        },
    )


@app.post("/jobs/start")
async def start_job(
    file: UploadFile = File(...),
    preset: str = Form("crisp"),
    resolution: str = Form("1080p"),
    aspect: str = Form("crop"),
    fps: str = Form("original"),
    target_mb: int = Form(35),
    clarity: str = Form("0"),
    audio_clean: str = Form("1"),
):
    prune_expired_jobs()

    ext = Path(file.filename or "video.mp4").suffix.lower()
    if ext not in ALLOWED_EXTS:
        ext = ".mp4"

    job_id = uuid.uuid4().hex[:12]
    work_dir = tempfile.mkdtemp(prefix=f"zenith_{job_id}_")
    input_path = os.path.join(work_dir, f"input{ext}")
    output_path = os.path.join(work_dir, "output.mp4")

    try:
        await save_upload_to_disk(file, input_path)
    except Exception:
        cleanup_dir(work_dir)
        raise

    base_stem = Path(file.filename or "video").stem[:60]
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "progress": 0,
        "detail": "Queued on Turbo Cloud...",
        "error": None,
        "work_dir": work_dir,
        "input_path": input_path,
        "output_path": output_path,
        "filename": f"ZenithOptix_{base_stem}.mp4",
        "output_size": 0,
        "preset": preset,
        "resolution": resolution,
        "aspect": aspect,
        "fps": fps,
        "target_mb": target_mb,
        "clarity": (clarity == "1"),
        "audio_clean": (audio_clean == "1"),
        "created_at": time.time(),
        "finished_at": None,
        "downloaded_at": None,
    }

    asyncio.create_task(execute_background_job(job_id))
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    prune_expired_jobs()
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or expired.")

    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "stage": job["stage"],
        "progress": job["progress"],
        "detail": job.get("detail", ""),
        "output_size": job.get("output_size", 0),
        "filename": job.get("filename", "ZenithOptix_output.mp4"),
        "error": job.get("error"),
    }


@app.get("/jobs/{job_id}/download")
async def download_job_result(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or expired.")
    if job["status"] != "done":
        raise HTTPException(status_code=409, detail=f"Job is not ready yet (status: {job['status']}).")

    output_path = job.get("output_path")
    if not output_path or not os.path.exists(output_path):
        raise HTTPException(status_code=410, detail="Output file already cleaned up.")

    job["downloaded_at"] = time.time()
    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename=job["filename"],
    )


@app.post("/optimize")
async def optimize_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    preset: str = Form("crisp"),
    resolution: str = Form("1080p"),
    aspect: str = Form("crop"),
    fps: str = Form("original"),
    target_mb: int = Form(35),
    clarity: str = Form("0"),
    audio_clean: str = Form("1"),
):
    ext = Path(file.filename or "video.mp4").suffix.lower()
    if ext not in ALLOWED_EXTS:
        ext = ".mp4"

    work_dir = tempfile.mkdtemp(prefix=f"zenith_{uuid.uuid4().hex[:8]}_")
    input_path = os.path.join(work_dir, f"input{ext}")
    output_path = os.path.join(work_dir, "output.mp4")

    try:
        await save_upload_to_disk(file, input_path)

        cmd = build_ffmpeg_args(
            input_path=input_path,
            output_path=output_path,
            preset=preset,
            resolution=resolution,
            aspect=aspect,
            fps=fps,
            target_mb=target_mb,
            clarity=(clarity == "1"),
            audio_clean=(audio_clean == "1"),
        )

        async with job_semaphore:
            code, err_tail = await asyncio.to_thread(run_ffmpeg_sync, cmd)

        if code != 0 or not os.path.exists(output_path) or os.path.getsize(output_path) < 100:
            raise HTTPException(status_code=500, detail=f"FFmpeg encoding failed: {err_tail}")

        background_tasks.add_task(cleanup_dir, work_dir)
        base_stem = Path(file.filename or "video").stem[:60]
        return FileResponse(
            path=output_path,
            media_type="video/mp4",
            filename=f"ZenithOptix_{base_stem}.mp4",
        )
    except HTTPException:
        cleanup_dir(work_dir)
        raise
    except subprocess.TimeoutExpired:
        cleanup_dir(work_dir)
        raise HTTPException(status_code=504, detail="Video encoding timed out.")
    except Exception as exc:
        cleanup_dir(work_dir)
        raise HTTPException(status_code=500, detail=str(exc))
