# Multimedia Compression Project

A dark-mode desktop application for compressing image, audio, and video files.

## Image compression

The image algorithm selector contains exactly the three requested lossless algorithms:

| Algorithm | Classification | Compressed output |
|---|---|---|
| Huffman Coding | Lossless | `.huff` |
| Shannon-Fano Coding | Lossless | `.sf` |
| Run-Length Encoding (RLE) | Lossless | `.rle` |

For images, the application decodes the source into RGBA pixels instead of applying a second byte codec to the already-compressed PNG/JPEG container. Images with up to 256 distinct colors use an exact RGBA palette representation; more complex images retain full RGBA pixels. A reversible left-pixel predictor exposes repeated values. Huffman and Shannon-Fano may use a PackBits/RLE pre-pass when it reduces the filtered pixel stream, then apply the selected entropy coder. RLE uses the PackBits-style run/literal representation directly.

When the selected codec makes an image smaller, the compression manager returns a `.huff`, `.sf`, or `.rle` algorithm stream and the metadata needed to rebuild a normal PNG preview. If that stream would be larger than the source, it instead uses an optimized lossless PNG when it is smaller, or keeps the original image bytes otherwise. The selected algorithm remains unchanged and is identified in the result metadata; the GUI reports when a fallback was used. The GUI's **Save Image** action writes the reconstructed image in its real image format and extension (usually `.png`); algorithm streams are not ordinary image files.

Compression is lossless, so no algorithm can guarantee a smaller file for every input. This fallback prevents image results from being larger than the source, but an incompressible image may remain the same size. Flat-color graphics, indexed images, and images with repeated pixel patterns are much better candidates for the selected custom codecs.

## Audio and video compression

- Audio: Opus in a playable Ogg container (`.ogg`).
- Video: H.264 in a playable MP4 container (`.mp4`).
- Audio result previews show before/after waveforms and Play/Stop controls.
- Video result previews show before/after representative frames and Play/Stop controls.
- Playback uses `ffplay` when available, otherwise the operating system's default media player.

The audio and video codec implementations are unchanged by the image-compression updates.

## Install and run

```bash
pip install -r requirements.txt
python main.py
```

FFmpeg is required for audio/video compression and media previews. `imageio-ffmpeg` is installed from `requirements.txt`; for media playback, install a full FFmpeg build that includes `ffplay`, or use your operating system's default player fallback.

## Tests

```bash
python -m unittest discover -s tests -v
```
