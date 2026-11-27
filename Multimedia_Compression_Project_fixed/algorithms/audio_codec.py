"""
Audio compression with the Opus codec (libopus, through ffmpeg). Lossy.

compress   : any audio file -> Opus stream (Ogg) bytes
decompress : Opus stream    -> WAV file bytes (16-bit PCM; retained for older archives)

Why Opus: at the same quality it produces smaller files than MP3/AAC.

The bitrate comes from `quality` (1..100 -> 12..128 kbps). If the source is
already compressed (e.g. a 128 kbps MP3), the bitrate is also capped at 75% of
the source bitrate, and the encoder retries at lower bitrates until the result
is actually smaller than the original file.
"""

import tempfile
from pathlib import Path

from algorithms.ffmpeg_utils import run_ffmpeg, average_bitrate_kbps

MIN_KBPS = 8


def quality_to_bitrate(quality):
    """Map quality 1..100 to an Opus bitrate between 12 and 128 kbps."""
    quality = max(1, min(100, int(quality)))
    return 12 + (quality - 1) * (128 - 12) / 99


def _encode(path, kbps):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "audio.ogg"
        run_ffmpeg([
            "-i", path, "-vn", "-map", "0:a:0",
            "-c:a", "libopus", "-b:a", f"{kbps}k", "-vbr", "on", "-application", "audio", out,
        ])
        return out.read_bytes()


def compress(path, quality=50, size_limit=None):
    """
    Returns (opus_bytes, metadata).
    size_limit: the result should be smaller than this many bytes; the encoder
    lowers the bitrate (down to 8 kbps) until it is, or returns the smallest result.
    """
    source_kbps = average_bitrate_kbps(path)
    target = quality_to_bitrate(quality)
    if source_kbps:
        target = min(target, source_kbps * 0.75)
    kbps = max(MIN_KBPS, round(target))

    best, attempts = None, 0
    while True:
        data = _encode(path, kbps)
        attempts += 1
        if best is None or len(data) < len(best[0]):
            best = (data, kbps)
        if size_limit is None or len(data) < size_limit or kbps <= MIN_KBPS:
            break
        kbps = max(MIN_KBPS, int(kbps * 0.7))

    data, kbps = best
    metadata = {
        "codec": "opus",
        "bitrate_kbps": kbps,
        "source_kbps": round(source_kbps) if source_kbps else None,
        "quality": int(quality),
        "attempts": attempts,
    }
    return data, metadata


def decompress(payload):
    """Decode the Opus stream into WAV file bytes."""
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "audio.ogg"
        out = Path(tmp) / "audio.wav"
        source.write_bytes(payload)
        run_ffmpeg(["-i", source, "-c:a", "pcm_s16le", out])
        return out.read_bytes()
