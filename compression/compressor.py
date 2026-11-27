"""File-level multimedia compression manager.

Images use the project's actual Huffman, Shannon-Fano, and RLE lossless
encoders. Their outputs are compact algorithm-specific streams (.huff, .sf,
.rle); the GUI decodes those streams for the after-compression preview.
Audio remains Ogg/Opus and video remains MP4/H.264. New outputs are written
directly without an MCMP wrapper. Legacy MCMP and PNG-embedded files remain
readable for backwards compatibility.
"""
from __future__ import annotations

import base64
import io
import json
import struct
import zlib
from pathlib import Path

from PIL import Image, ImageOps

from algorithms import audio_codec, dct, huffman, rle, shannon_fano, video_codec
from image_processing.image_utils import bytes_to_image, image_to_bytes, load_grayscale

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".m4v", ".webm", ".wmv", ".flv"}

# Legacy format support only. New files never use the MCMP magic.
MAGIC = b"MCMP"
LEGACY_HEADER_ALLOWANCE = 512

# Algorithm-specific direct output formats. These are encoded media streams,
# not standard image files; the GUI displays a decoded image preview.
DIRECT_FORMATS = {
    "huffman": (b"HUF1", ".huff"),
    "rle": (b"RLE1", ".rle"),
    "shannon-fano": (b"SFN1", ".sf"),
}
DIRECT_MAGIC_TO_ALGORITHM = {magic: algorithm for algorithm, (magic, _) in DIRECT_FORMATS.items()}


class CompressionManager:
    """Compress images with Huffman/Shannon-Fano/RLE, audio with Opus,
    and video with H.264. New outputs are written without an MCMP wrapper.
    """

    @staticmethod
    def media_kind(extension):
        extension = extension.lower()
        if extension in IMAGE_EXTENSIONS:
            return "image"
        if extension in AUDIO_EXTENSIONS:
            return "audio"
        if extension in VIDEO_EXTENSIONS:
            return "video"
        return "other"

    def compress_file(self, file_path, algorithm, quality=50, lossless=False):
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(path)

        algorithm = algorithm.lower().replace(" ", "")
        if algorithm == "shannonfano":
            algorithm = "shannon-fano"

        extension = path.suffix.lower()
        kind = self.media_kind(extension)

        # Preserve the project's automatic media-codec routing for callers that
        # pass the generic byte algorithms for audio/video.
        if kind in ("audio", "video") and not lossless and algorithm in ("huffman", "rle", "auto"):
            algorithm = "opus" if kind == "audio" else "h264"

        if algorithm == "shannon-fano" and kind != "image":
            raise ValueError("Shannon-Fano is available for images only.")
        if algorithm == "opus" and kind != "audio":
            raise ValueError("The Opus algorithm is available for audio files only.")
        if algorithm == "h264" and kind != "video":
            raise ValueError("The H.264 algorithm is available for video files only.")
        if algorithm == "dct" and kind != "image":
            raise ValueError("DCT + Quantization is available for images only.")
        if algorithm in ("png", "jpeg") and kind != "image":
            raise ValueError("PNG and JPEG image optimization are available for images only.")

        original = path.read_bytes()
        restored_extension = extension
        compressed_extension = None
        payload = b""
        algo_meta = {}

        if algorithm == "png":
            payload, algo_meta = self._encode_image(original, "PNG", quality)
            restored = payload
            restored_extension = compressed_extension = ".png"
            algo_meta["compression_type"] = "Lossless"
        elif algorithm == "jpeg":
            payload, algo_meta = self._encode_image(original, "JPEG", quality)
            restored = payload
            restored_extension = compressed_extension = ".jpg"
            algo_meta["compression_type"] = "Lossy"
        elif algorithm in ("huffman", "rle", "shannon-fano"):
            if kind == "image":
                # Compress decoded image pixels, not the already-compressed
                # PNG/JPEG file container. Palette indexing and a Sub predictor
                # make flat-color images much more suitable for these codecs.
                pixel_stream, image_meta = self._prepare_image_pixels(original)
                codec_meta = {}
                preprocessor = "none"
                preprocessor_meta = None

                if algorithm in ("huffman", "shannon-fano"):
                    # A compact PackBits pass is used only when it materially
                    # reduces filtered pixels. Huffman/Shannon-Fano remain the
                    # final entropy coder selected by the user.
                    candidate, candidate_meta = rle.encode(pixel_stream)
                    if len(candidate) + 16 < len(pixel_stream):
                        coding_input = candidate
                        preprocessor = "packbits-rle-v2"
                        preprocessor_meta = candidate_meta
                    else:
                        coding_input = pixel_stream
                    if algorithm == "huffman":
                        payload, codec_meta = huffman.encode(coding_input)
                    else:
                        payload, codec_meta = shannon_fano.encode(coding_input)
                else:
                    payload, codec_meta = rle.encode(pixel_stream)

                algo_meta = {
                    "codec_metadata": codec_meta,
                    "image_codec": image_meta,
                    "preprocessor": preprocessor,
                    "preprocessor_metadata": preprocessor_meta,
                    "compression_type": "Lossless",
                }
                restored = self._decode_image_stream(algorithm, payload, algo_meta)
                restored_extension = ".png"
            else:
                # Generic byte-stream compatibility for non-image callers.
                if algorithm == "huffman":
                    payload, algo_meta = huffman.encode(original)
                    restored = huffman.decode(payload, algo_meta)
                elif algorithm == "rle":
                    payload, algo_meta = rle.encode(original)
                    restored = rle.decode(payload, algo_meta)
                else:
                    payload, algo_meta = shannon_fano.encode(original)
                    restored = shannon_fano.decode(payload, algo_meta)
                algo_meta["compression_type"] = "Lossless"
            compressed_extension = DIRECT_FORMATS[algorithm][1]
        elif algorithm == "opus":
            # Opus output is a playable Ogg stream, so save it directly.
            payload, algo_meta = audio_codec.compress(path, quality, len(original) - LEGACY_HEADER_ALLOWANCE)
            restored = payload
            algo_meta["restore_mode"] = "keep_opus_stream"
            restored_extension = ".ogg"
            compressed_extension = ".ogg"
        elif algorithm == "h264":
            # H.264 output is already a playable MP4 stream, so save it directly.
            payload, algo_meta = video_codec.compress(path, quality, len(original) - LEGACY_HEADER_ALLOWANCE)
            restored = video_codec.decompress(payload)
            restored_extension = ".mp4"
            compressed_extension = ".mp4"
        elif algorithm == "dct":
            # Kept for API/backward compatibility; it is not offered in the GUI.
            image = load_grayscale(path)
            pixels, width, height = image_to_bytes(image)
            payload, algo_meta = dct.compress_pixels(pixels, width, height, quality)
            restored_pixels = dct.decompress_pixels(payload, algo_meta)
            restored_image = bytes_to_image(restored_pixels, width, height)
            buffer = io.BytesIO()
            restored_image.save(buffer, format="PNG")
            restored = buffer.getvalue()
            algo_meta["output_format"] = "PNG"
            restored_extension = ".png"
            compressed_extension = ".dct"
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        metadata = {
            "version": 1,
            "algorithm": algorithm,
            "source_name": path.name,
            "source_extension": extension,
            "source_size": len(original),
            "restored_extension": restored_extension,
            "compressed_extension": compressed_extension,
            "algorithm_metadata": algo_meta,
        }

        # Save the actual algorithm stream only. Do not embed it in a second
        # PNG copy: that duplicates the image and inflates the saved output.
        if algorithm in DIRECT_FORMATS:
            compressed_file_bytes = self._pack_direct_file(algorithm, metadata, payload)
            if kind == "image" and len(compressed_file_bytes) > len(original):
                optimized_png, _ = self._encode_image(original, "PNG")
                if len(optimized_png) < len(original):
                    payload = compressed_file_bytes = restored = optimized_png
                    restored_extension = compressed_extension = ".png"
                    algo_meta["storage_fallback"] = "optimized_png"
                else:
                    payload = compressed_file_bytes = restored = original
                    restored_extension = compressed_extension = extension
                    algo_meta["storage_fallback"] = "original"
                metadata["restored_extension"] = restored_extension
                metadata["compressed_extension"] = compressed_extension
        else:
            compressed_file_bytes = payload

        compressed_size = len(compressed_file_bytes)
        return {
            "compressed_file_bytes": compressed_file_bytes,
            "metadata": metadata,
            "compressed_extension": compressed_extension,
            "metrics": {
                "original_bytes": len(original),
                "compressed_bytes": compressed_size,
                "payload_bytes": len(payload),
                "saving_percent": (1 - compressed_size / len(original)) * 100 if original else 0,
            },
            "restored_bytes": restored,
        }

    def decompress_file(self, compressed_path):
        """Decode a direct compressed output or a legacy MCMP archive."""
        path = Path(compressed_path)
        data = path.read_bytes()

        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            embedded = self._extract_png_chunk(data)
            if embedded is None:
                return data, ".png", {"algorithm": "png", "restored_extension": ".png"}
            header, payload = self._unpack_direct_file(embedded)
        elif data.startswith(b"\xff\xd8\xff"):
            return data, ".jpg", {"algorithm": "jpeg", "restored_extension": ".jpg"}
        elif path.suffix.lower() in IMAGE_EXTENSIONS:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            extension = path.suffix.lower()
            return data, extension, {"algorithm": "image", "restored_extension": extension}
        elif data[:4] == MAGIC:
            header, payload = self._unpack_legacy_container(data)
        elif data[:4] in DIRECT_MAGIC_TO_ALGORITHM:
            header, payload = self._unpack_direct_file(data)
        elif data.startswith(b"OggS"):
            return data, ".ogg", {"algorithm": "opus", "restored_extension": ".ogg"}
        elif path.suffix.lower() == ".mp4" and len(data) >= 8 and data[4:8] == b"ftyp":
            return data, ".mp4", {"algorithm": "h264", "restored_extension": ".mp4"}
        else:
            # Backward compatibility for legacy JSON/Base64 .mcmp files.
            header, payload = self._unpack_legacy_container(data)

        algorithm = header["algorithm"]
        algo_meta = header.get("algorithm_metadata", {})
        restored = self._decode_payload(algorithm, payload, algo_meta)
        restored_extension = header.get(
            "restored_extension", header.get("source_extension", ".bin")
        )
        if algorithm == "opus" and restored_extension.lower() == ".wav":
            restored_extension = ".ogg"
        return restored, restored_extension, header

    @staticmethod
    def _decode_payload(algorithm, payload, metadata):
        # New image streams carry a pixel representation descriptor. Older
        # project files have no image_codec field and are decoded byte-for-byte.
        if algorithm in ("huffman", "rle", "shannon-fano") and metadata.get("image_codec"):
            return CompressionManager._decode_image_stream(algorithm, payload, metadata)
        if algorithm == "huffman":
            return huffman.decode(payload, metadata)
        if algorithm == "rle":
            return rle.decode(payload, metadata)
        if algorithm == "opus":
            # The Opus payload is already a compact, playable Ogg stream.
            return bytes(payload)
        if algorithm == "h264":
            return video_codec.decompress(payload)
        if algorithm == "webp":  # legacy MCMP compatibility
            return bytes(payload)
        if algorithm == "shannon-fano":
            return shannon_fano.decode(payload, metadata)
        if algorithm == "dct":
            pixels = dct.decompress_pixels(payload, metadata)
            image = bytes_to_image(pixels, int(metadata["width"]), int(metadata["height"]))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            return buffer.getvalue()
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    def save_compressed(self, result, path):
        """Write the actual compressed output bytes directly to disk."""
        return self._write_bytes(result["compressed_file_bytes"], path)

    def save_restored_image(self, result, path):
        """Write the reconstructed image using its matching file extension."""
        path = Path(path)
        extension = result["metadata"]["restored_extension"]
        if path.suffix.lower() != extension.lower():
            raise ValueError(f"Restored image must be saved with a {extension} extension.")
        return self._write_bytes(result["restored_bytes"], path)

    @staticmethod
    def _write_bytes(data, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    @staticmethod
    def _sub_filter(data: bytes, width: int, height: int, bytes_per_pixel: int) -> bytes:
        """Apply a PNG-style left-pixel predictor to a raw pixel stream."""
        stride = width * bytes_per_pixel
        if len(data) != stride * height:
            raise ValueError("Image pixel buffer does not match its dimensions.")
        filtered = bytearray(len(data))
        for y in range(height):
            row_start = y * stride
            for offset in range(stride):
                left = data[row_start + offset - bytes_per_pixel] if offset >= bytes_per_pixel else 0
                filtered[row_start + offset] = (data[row_start + offset] - left) & 0xFF
        return bytes(filtered)

    @staticmethod
    def _undo_sub_filter(data: bytes, width: int, height: int, bytes_per_pixel: int) -> bytes:
        """Reverse the left-pixel predictor used before the selected codec."""
        stride = width * bytes_per_pixel
        if len(data) != stride * height:
            raise ValueError("Decoded image pixel buffer has an invalid length.")
        pixels = bytearray(len(data))
        for y in range(height):
            row_start = y * stride
            for offset in range(stride):
                left = pixels[row_start + offset - bytes_per_pixel] if offset >= bytes_per_pixel else 0
                pixels[row_start + offset] = (data[row_start + offset] + left) & 0xFF
        return bytes(pixels)

    @classmethod
    def _prepare_image_pixels(cls, image_bytes: bytes):
        """Turn an image into lossless, codec-friendly pixel data.

        Images with <=256 distinct RGBA colors use a compact byte-per-pixel
        palette representation. More complex images retain full RGBA pixels.
        A left-pixel predictor exposes repeated/near-repeated runs to Huffman,
        Shannon-Fano, and RLE without changing the decoded image.
        """
        try:
            with Image.open(io.BytesIO(image_bytes)) as source:
                source.load()
                image = ImageOps.exif_transpose(source).convert("RGBA")
                width, height = image.size
                colors = image.getcolors(maxcolors=256)

                if colors is not None:
                    # Stable order makes the stream deterministic.
                    colors.sort(key=lambda item: (-item[0], item[1]))
                    palette = [list(color) for _, color in colors]
                    palette_index = {bytes(color): index for index, color in enumerate(palette)}
                    rgba_bytes = image.tobytes()
                    raw_pixels = bytes(
                        palette_index[rgba_bytes[offset:offset + 4]]
                        for offset in range(0, len(rgba_bytes), 4)
                    )
                    pixel_format = "indexed-rgba-v1"
                    bytes_per_pixel = 1
                else:
                    palette = None
                    raw_pixels = image.tobytes()
                    pixel_format = "rgba-v1"
                    bytes_per_pixel = 4

                filtered = cls._sub_filter(raw_pixels, width, height, bytes_per_pixel)
                metadata = {
                    "version": 1,
                    "pixel_format": pixel_format,
                    "width": width,
                    "height": height,
                    "bytes_per_pixel": bytes_per_pixel,
                    "palette": palette,
                    "predictor": "sub-left-v1",
                }
                return filtered, metadata
        except Exception as exc:
            raise ValueError(f"Could not prepare image pixels for compression: {exc}") from exc

    @staticmethod
    def _restore_image_png(filtered_pixels: bytes, image_meta: dict) -> bytes:
        """Rebuild a normal PNG preview from decoded custom-codec pixels."""
        width = int(image_meta["width"])
        height = int(image_meta["height"])
        bytes_per_pixel = int(image_meta["bytes_per_pixel"])
        raw_pixels = CompressionManager._undo_sub_filter(
            filtered_pixels, width, height, bytes_per_pixel
        )

        pixel_format = image_meta.get("pixel_format")
        if pixel_format == "indexed-rgba-v1":
            palette = [tuple(int(channel) for channel in color) for color in image_meta["palette"]]
            rgba = bytearray(width * height * 4)
            for index, palette_index in enumerate(raw_pixels):
                if palette_index >= len(palette):
                    raise ValueError("Decoded image refers to an invalid palette entry.")
                start = index * 4
                rgba[start:start + 4] = bytes(palette[palette_index])
            image = Image.frombytes("RGBA", (width, height), bytes(rgba))
        elif pixel_format == "rgba-v1":
            image = Image.frombytes("RGBA", (width, height), raw_pixels)
        else:
            raise ValueError("Unsupported compressed image pixel format.")

        output = io.BytesIO()
        image.save(output, format="PNG", optimize=True, compress_level=9)
        return output.getvalue()

    @staticmethod
    def _decode_image_stream(algorithm: str, payload: bytes, metadata: dict) -> bytes:
        """Decode a custom image stream into a normal PNG byte sequence."""
        codec_meta = metadata.get("codec_metadata", metadata)
        if algorithm == "huffman":
            decoded = huffman.decode(payload, codec_meta)
        elif algorithm == "shannon-fano":
            decoded = shannon_fano.decode(payload, codec_meta)
        elif algorithm == "rle":
            decoded = rle.decode(payload, codec_meta)
        else:
            raise ValueError(f"Unsupported image algorithm: {algorithm}")

        if metadata.get("preprocessor") == "packbits-rle-v2":
            decoded = rle.decode(decoded, metadata.get("preprocessor_metadata") or {})

        return CompressionManager._restore_image_png(decoded, metadata["image_codec"])

    @staticmethod
    def _encode_image(image_bytes, output_format, quality=75):
        """Encode a real standard image file, without a hidden duplicate payload.

        PNG uses lossless optimization. JPEG uses the requested lossy quality.
        Alpha is preserved in PNG; JPEG transparency is composited over white.
        """
        output_format = output_format.upper()
        if output_format not in {"PNG", "JPEG"}:
            raise ValueError(f"Unsupported image output format: {output_format}")

        try:
            with Image.open(io.BytesIO(image_bytes)) as source:
                source.load()
                image = ImageOps.exif_transpose(source)
                width, height = image.size
                has_alpha = (
                    "A" in image.getbands()
                    or "transparency" in getattr(image, "info", {})
                )

                output = io.BytesIO()
                if output_format == "PNG":
                    if image.mode not in ("1", "L", "LA", "P", "RGB", "RGBA", "I", "I;16"):
                        image = image.convert("RGBA" if has_alpha else "RGB")
                    save_options = {"format": "PNG", "optimize": True, "compress_level": 9}
                    icc_profile = source.info.get("icc_profile")
                    if icc_profile:
                        save_options["icc_profile"] = icc_profile
                    image.save(output, **save_options)
                    extension = ".png"
                    actual_quality = None
                else:
                    if has_alpha:
                        rgba = image.convert("RGBA")
                        background = Image.new("RGB", rgba.size, (255, 255, 255))
                        background.paste(rgba, mask=rgba.getchannel("A"))
                        image = background
                    elif image.mode != "RGB":
                        image = image.convert("RGB")
                    actual_quality = max(1, min(100, int(quality)))
                    save_options = {
                        "format": "JPEG",
                        "quality": actual_quality,
                        "optimize": True,
                        "progressive": True,
                        "subsampling": 2,
                    }
                    icc_profile = source.info.get("icc_profile")
                    if icc_profile:
                        save_options["icc_profile"] = icc_profile
                    image.save(output, **save_options)
                    extension = ".jpg"

                encoded = output.getvalue()
                if not encoded:
                    raise ValueError("The image encoder returned an empty file.")
                return encoded, {
                    "output_format": output_format,
                    "width": width,
                    "height": height,
                    "quality": actual_quality,
                    "source_format": source.format,
                    "has_alpha": has_alpha,
                    "output_extension": extension,
                    "compression_type": "Lossless" if output_format == "PNG" else "Lossy",
                }
        except Exception as exc:
            raise ValueError(f"Could not optimize image as {output_format}: {exc}") from exc

    @staticmethod
    def _extract_png_chunk(png_bytes):
        """Return the embedded algorithm stream, validating its PNG CRC."""
        signature = b"\x89PNG\r\n\x1a\n"
        if not png_bytes.startswith(signature):
            return None
        pos = len(signature)
        found = None
        while pos + 12 <= len(png_bytes):
            length = struct.unpack(">I", png_bytes[pos:pos + 4])[0]
            chunk_type = png_bytes[pos + 4:pos + 8]
            data_start = pos + 8
            data_end = data_start + length
            chunk_end = data_end + 4
            if chunk_end > len(png_bytes):
                raise ValueError("PNG contains an incomplete chunk.")
            chunk_data = png_bytes[data_start:data_end]
            stored_crc = struct.unpack(">I", png_bytes[data_end:chunk_end])[0]
            actual_crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
            if stored_crc != actual_crc:
                raise ValueError("PNG chunk checksum is invalid.")
            if chunk_type == b"mMCp":
                if found is not None:
                    raise ValueError("PNG contains multiple embedded compression streams.")
                found = chunk_data
            if chunk_type == b"IEND":
                break
            pos = chunk_end
        return found

    @staticmethod
    def _pack_file(magic, header, payload):
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        return magic + struct.pack(">I", len(header_bytes)) + header_bytes + payload

    @staticmethod
    def _pack_direct_file(algorithm, header, payload):
        magic = DIRECT_FORMATS[algorithm][0]
        return CompressionManager._pack_file(magic, header, payload)

    @staticmethod
    def _unpack_direct_file(data):
        algorithm = DIRECT_MAGIC_TO_ALGORITHM.get(data[:4])
        if algorithm is None or len(data) < 8:
            raise ValueError("Unsupported direct compressed file.")
        (header_length,) = struct.unpack(">I", data[4:8])
        header_end = 8 + header_length
        if header_end > len(data):
            raise ValueError("Compressed file header is incomplete.")
        try:
            header = json.loads(data[8:header_end].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Compressed file metadata is invalid.") from exc
        if header.get("algorithm") != algorithm:
            raise ValueError("Compressed file algorithm does not match its signature.")
        return header, data[header_end:]

    # Legacy .mcmp support: no new compression operation writes this format.
    @staticmethod
    def _pack_container(header, payload):
        return CompressionManager._pack_file(MAGIC, header, payload)

    @staticmethod
    def _unpack_legacy_container(data):
        if data[:4] == MAGIC:
            if len(data) < 8:
                raise ValueError("Invalid or incomplete MCMP file.")
            (header_length,) = struct.unpack(">I", data[4:8])
            header_end = 8 + header_length
            if header_end > len(data):
                raise ValueError("Invalid or incomplete MCMP file header.")
            header = json.loads(data[8:header_end].decode("utf-8"))
            return header, data[header_end:]
        try:
            header = json.loads(data.decode("utf-8"))
            if header.get("version") != 1:
                raise ValueError
            payload = base64.b64decode(header.pop("payload_base64"), validate=True)
        except Exception:
            raise ValueError("Unsupported or invalid compressed file.") from None
        return header, payload

    # Kept for compatibility with the original image-only code and tests.
    def compress_image(self, image, algorithm, quality=50):
        pixels, width, height = image_to_bytes(image)
        if algorithm == "huffman":
            payload, meta = huffman.encode(pixels)
            restored = huffman.decode(payload, meta)
        elif algorithm == "rle":
            payload, meta = rle.encode(pixels)
            restored = rle.decode(payload, meta)
        elif algorithm == "dct":
            payload, meta = dct.compress_pixels(pixels, width, height, quality)
            restored = dct.decompress_pixels(payload, meta)
        elif algorithm == "shannon-fano":
            payload, meta = shannon_fano.encode(pixels)
            restored = shannon_fano.decode(payload, meta)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        return {
            "payload": payload,
            "metadata": meta,
            "reconstructed_image": bytes_to_image(restored, width, height),
        }
