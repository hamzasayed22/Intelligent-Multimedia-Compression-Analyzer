"""Small ffmpeg-backed audio/video preview helpers for the desktop GUI.

The helpers intentionally keep media playback outside the application process:
video frames and audio waveforms are rendered inside the result panel, while a
Play button launches ffplay (or the operating system's default media player).
"""
from __future__ import annotations

from array import array
from io import BytesIO
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from algorithms.ffmpeg_utils import find_ffmpeg


def _run_ffmpeg(args: list[str], timeout: int = 30) -> subprocess.CompletedProcess:
    command = [find_ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", *map(str, args)]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    return subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=timeout,
        creationflags=flags,
    )


def extract_video_frame(path: str | Path, size: tuple[int, int] = (520, 300)) -> Image.Image:
    """Extract a representative frame, retrying from time zero for short clips."""
    path = Path(path)
    vf = (
        f"scale={size[0]}:{size[1]}:force_original_aspect_ratio=decrease:"
        f"force_divisible_by=2,pad={size[0]}:{size[1]}:(ow-iw)/2:(oh-ih)/2:color=0x121212"
    )
    last_error = "No video frame was found."
    for seek in ("1", "0"):
        process = _run_ffmpeg([
            "-ss", seek, "-i", path, "-map", "0:v:0", "-frames:v", "1",
            "-vf", vf, "-f", "image2pipe", "-vcodec", "png", "pipe:1",
        ])
        if process.returncode == 0 and process.stdout:
            try:
                image = Image.open(BytesIO(process.stdout))
                image.load()
                return image.convert("RGB")
            except Exception as exc:  # pragma: no cover - malformed decoder output
                last_error = str(exc)
        else:
            last_error = process.stderr.decode("utf-8", errors="replace")[-300:]
    raise RuntimeError(last_error or "Could not extract a video frame.")


def create_audio_waveform(
    path: str | Path,
    size: tuple[int, int] = (520, 180),
    color: str = "#6366F1",
    background: str = "#121212",
) -> Image.Image:
    """Render a compact waveform from the first 30 seconds of an audio file."""
    width, height = size
    process = _run_ffmpeg([
        "-i", path, "-vn", "-t", "30", "-ac", "1", "-ar", "4000",
        "-f", "s16le", "pipe:1",
    ], timeout=45)
    if process.returncode != 0 or len(process.stdout) < 2:
        reason = process.stderr.decode("utf-8", errors="replace")[-300:]
        raise RuntimeError(reason or "Could not decode audio for waveform preview.")

    raw = process.stdout[: len(process.stdout) - (len(process.stdout) % 2)]
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        raise RuntimeError("The audio file contains no decodable samples.")

    image = Image.new("RGB", size, background)
    draw = ImageDraw.Draw(image)
    mid = height // 2
    draw.line((14, mid, width - 14, mid), fill="#3A3A3A", width=1)
    plot_width = width - 28
    count = len(samples)
    step = max(1, count // plot_width)
    for x in range(plot_width):
        start = x * step
        if start >= count:
            break
        segment = samples[start:min(count, start + step)]
        if not segment:
            continue
        peak = max(abs(value) for value in segment) / 32768.0
        amplitude = max(1, int(peak * (height * 0.43)))
        px = x + 14
        draw.line((px, mid - amplitude, px, mid + amplitude), fill=color, width=2)
    return image


def get_media_summary(path: str | Path, media_kind: str) -> str:
    """Return duration and stream summary text when ffmpeg can inspect a file."""
    path = Path(path)
    command = [find_ffmpeg(), "-nostdin", "-hide_banner", "-i", str(path)]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    process = subprocess.run(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        check=False, timeout=15, creationflags=flags,
    )
    output = process.stderr.decode("utf-8", errors="replace")
    duration_match = re.search(r"Duration:\s*(\d{2}:\d{2}:\d{2}(?:\.\d+)?)", output)
    duration = duration_match.group(1) if duration_match else "duration unavailable"

    if media_kind == "video":
        stream_match = re.search(r"Video:\s*([^,]+).*?(\d{2,5}x\d{2,5})", output, re.S)
    else:
        stream_match = re.search(r"Audio:\s*([^,]+)", output)
    codec = stream_match.group(1).strip() if stream_match else f"{media_kind.title()} stream"
    dimensions = ""
    if media_kind == "video" and stream_match and stream_match.lastindex and stream_match.lastindex >= 2:
        dimensions = f" · {stream_match.group(2)}"
    return f"{codec}{dimensions} · {duration}"


def find_ffplay() -> str | None:
    """Find ffplay on PATH or beside the ffmpeg executable."""
    player = shutil.which("ffplay")
    if player:
        return player
    try:
        ffmpeg = Path(find_ffmpeg())
        candidate = ffmpeg.with_name("ffplay.exe" if os.name == "nt" else "ffplay")
        if candidate.is_file():
            return str(candidate)
    except Exception:
        pass
    return None
