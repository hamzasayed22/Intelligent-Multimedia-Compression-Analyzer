"""Locate and run ffmpeg (used by the audio and video algorithms)."""

import os
import re
import shutil
import subprocess


def find_ffmpeg():
    """Use the ffmpeg bundled with `imageio-ffmpeg`, otherwise one found on PATH."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    raise RuntimeError("ffmpeg was not found. Install it with:  pip install imageio-ffmpeg")


def _run(command):
    # CREATE_NO_WINDOW stops a console window from flashing on Windows.
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    return subprocess.run(command, capture_output=True, text=True, errors="replace", creationflags=flags)


def run_ffmpeg(args):
    """Run ffmpeg with an argument list. Raises RuntimeError if it fails."""
    command = [find_ffmpeg(), "-nostdin", "-y", "-hide_banner", "-loglevel", "error"]
    command += [str(arg) for arg in args]
    process = _run(command)
    if process.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + process.stderr.strip()[-800:])


def average_bitrate_kbps(path):
    """Average bitrate of a media file (file size / duration), or None if unknown."""
    process = _run([find_ffmpeg(), "-nostdin", "-hide_banner", "-i", str(path)])
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", process.stderr)
    if not match:
        return None
    seconds = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
    if seconds <= 0:
        return None
    return os.path.getsize(path) * 8 / seconds / 1000
