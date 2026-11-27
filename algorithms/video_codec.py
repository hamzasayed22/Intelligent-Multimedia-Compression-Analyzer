"""
Video compression with H.264 (x264 through ffmpeg) + AAC audio. Lossy.

compress   : any video file -> MP4 bytes
decompress : MP4 bytes      -> MP4 file bytes (playable video)
             H.264 is lossy, so the exact bits of the original file cannot come
             back; the restored file is the compressed-quality video.

`quality` (1..100) selects the x264 CRF (45..18, lower CRF = better quality).
If the result is not smaller than the original, the encoder retries with a
higher CRF and finally with a reduced resolution.
"""

import tempfile
from pathlib import Path

from algorithms.ffmpeg_utils import run_ffmpeg


def quality_to_crf(quality):
    """Map quality 1..100 to x264 CRF 45..18."""
    quality = max(1, min(100, int(quality)))
    return round(45 - (quality - 1) * 27 / 99)


def _encode(path, crf, scale):
    # x264 with yuv420p needs even width/height, so dimensions are forced to even.
    video_filter = f"scale=trunc(iw*{scale}/2)*2:trunc(ih*{scale}/2)*2"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "video.mp4"
        run_ffmpeg([
            "-i", path, "-map", "0:v:0", "-map", "0:a:0?",
            "-c:v", "libx264", "-preset", "medium", "-crf", crf,
            "-pix_fmt", "yuv420p", "-vf", video_filter,
            "-c:a", "aac", "-b:a", "96k",
            "-movflags", "+faststart", out,
        ])
        return out.read_bytes()


def compress(path, quality=50, size_limit=None):
    """
    Returns (mp4_bytes, metadata).
    size_limit: the result should be smaller than this many bytes; otherwise
    stronger settings are tried, and the smallest result is returned.
    """
    crf = quality_to_crf(quality)
    # (crf, scale) settings to try in order, from the requested one to the strongest.
    steps = [(c, 1.0) for c in sorted({min(51, c) for c in (crf, crf + 5, crf + 10, 51)})]
    steps += [(51, 0.75), (51, 0.5)]

    best, attempts = None, 0
    for crf_value, scale in steps:
        data = _encode(path, crf_value, scale)
        attempts += 1
        if best is None or len(data) < len(best[0]):
            best = (data, crf_value, scale)
        if size_limit is None or len(data) < size_limit:
            break

    data, crf_value, scale = best
    metadata = {
        "codec": "h264+aac",
        "crf": crf_value,
        "scale": scale,
        "quality": int(quality),
        "attempts": attempts,
    }
    return data, metadata


def decompress(payload):
    """The stored stream is already a playable MP4, so it is returned as is."""
    return bytes(payload)
