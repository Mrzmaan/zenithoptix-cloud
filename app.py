import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "300"))
MAX_CONCURRENT_JOBS = int(os.getenv("MAX_CONCURRENT_JOBS", "2"))
FFMPEG_TIMEOUT_SEC = int(os.getenv("FFMPEG_TIMEOUT_SEC", "600"))

ALLOWED_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
job_semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)

app = FastAPI(title="ZenithOptix Turbo Cloud API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def cleanup_dir(path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)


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
    return 30.0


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
) -> list[str]:
    if preset == "remux":
        return [
            "ffmpeg", "-y",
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

    filters = []
    if aspect == "crop":
        filters.append(
            f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={w}:{h},setsar=1"
        )
    elif aspect == "pad":
        filters.append(
            f"scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
        )
    else:
        filters.append(
            f"scale='min({h},iw)':'min({h},ih)':force_original_aspect_ratio=decrease:flags=lanczos,"
            f"scale=trunc(iw/2)*2:trunc(ih/2)*2"
        )

    if clarity:
        filters.append("unsharp=5:5:0.55:5:5:0.0,eq=contrast=1.04:saturation=1.05")

    args = ["ffmpeg", "-y", "-i", input_path, "-map_metadata", "-1"]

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
        args.extend(["-preset", "veryfast", "-crf", "18", "-maxrate", "45M", "-bufsize", "90M"])
    elif preset == "crisp":
        mr = "25M" if resolution == "1440p" else "15M"
        bs = "50M" if resolution == "1440p" else "30M"
        args.extend(["-preset", "veryfast", "-crf", "19", "-maxrate", mr, "-bufsize", bs])
    elif preset == "lite":
        args.extend(["-preset", "ultrafast", "-crf", "23", "-maxrate", "8M", "-bufsize", "16M"])
    elif preset == "target":
        safe_mb = max(5, min(250, target_mb))
        dur = max(1.0, probe_duration(input_path))
        total_kbps = (safe_mb * 8192 * 0.92) / dur
        audio_kbps = 128
        video_kbps = max(600, min(35000, int(total_kbps - audio_kbps)))
        args.extend([
            "-preset", "veryfast",
            "-b:v", f"{video_kbps}k",
            "-maxrate", f"{int(video_kbps * 1.25)}k",
            "-bufsize", f"{video_kbps * 2}k",
        ])
    else:
        args.extend(["-preset", "veryfast", "-crf", "19", "-maxrate", "15M", "-bufsize", "30M"])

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


@app.get("/")
async def root():
    return {"service": "ZenithOptix Turbo Cloud", "status": "running", "health": "/health"}


@app.get("/health")
async def health():
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    return JSONResponse(
        status_code=200 if ffmpeg_ok else 503,
        content={
            "status": "ok" if ffmpeg_ok else "error",
            "engine": "ZenithOptix Turbo Cloud",
            "ffmpeg": ffmpeg_ok,
            "max_upload_mb": MAX_UPLOAD_MB,
        },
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

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    written = 0

    try:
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
