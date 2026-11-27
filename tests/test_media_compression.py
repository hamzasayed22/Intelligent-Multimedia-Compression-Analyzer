import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from algorithms.ffmpeg_utils import find_ffmpeg
from compression.compressor import CompressionManager


def _ffmpeg_available():
    try:
        find_ffmpeg()
        return True
    except RuntimeError:
        return False


def _make(directory, name, *args):
    path = Path(directory) / name
    subprocess.run([find_ffmpeg(), "-y", "-loglevel", "error", *args, str(path)], check=True)
    return path


@unittest.skipUnless(_ffmpeg_available(), "ffmpeg is not available")
class MediaCompressionTests(unittest.TestCase):
    def setUp(self):
        self.manager = CompressionManager()
        self.directory = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.directory, ignore_errors=True)

    def _round_trip(self, source, algorithm="huffman"):
        result = self.manager.compress_file(source, algorithm)
        output = Path(self.directory) / ("result" + result["compressed_extension"])
        self.manager.save_compressed(result, output)
        restored, extension, metadata = self.manager.decompress_file(output)
        return result, restored, extension, metadata

    def test_audio_gets_smaller_and_restores_as_compact_playable_ogg(self):
        source = _make(self.directory, "tone.wav", "-f", "lavfi", "-i", "anoisesrc=d=3:c=pink")
        for algorithm in ("huffman", "rle"):          # audio selection routes to Opus
            result, restored, extension, metadata = self._round_trip(source, algorithm)
            self.assertEqual(metadata["algorithm"], "opus")
            self.assertEqual(result["compressed_extension"], ".ogg")
            self.assertEqual(result["compressed_file_bytes"][:4], b"OggS")
            self.assertLess(result["metrics"]["compressed_bytes"], source.stat().st_size)
            self.assertEqual(extension, ".ogg")
            self.assertEqual(restored[:4], b"OggS")
            self.assertLessEqual(len(restored), source.stat().st_size)

    def test_png_optimizer_outputs_a_real_lossless_png_without_embedded_payload(self):
        from PIL import Image

        source = Path(self.directory) / "source.bmp"
        image = Image.new("RGB", (320, 240), "navy")
        pixels = image.load()
        for y in range(image.height):
            for x in range(image.width):
                pixels[x, y] = ((x * 3) % 256, (y * 5) % 256, ((x + y) * 7) % 256)
        image.save(source, format="BMP")

        result = self.manager.compress_file(source, "png")
        self.assertEqual(result["compressed_extension"], ".png")
        self.assertEqual(result["metrics"]["compressed_bytes"], len(result["compressed_file_bytes"]))
        self.assertLess(result["metrics"]["compressed_bytes"], source.stat().st_size)
        self.assertNotIn(b"mMCp", result["compressed_file_bytes"])
        with Image.open(io.BytesIO(result["compressed_file_bytes"])) as output:
            output.load()
            self.assertEqual(output.format, "PNG")
            self.assertEqual(output.size, image.size)
            self.assertEqual(output.convert("RGB").tobytes(), image.tobytes())

        output_path = Path(self.directory) / "optimized.png"
        self.manager.save_compressed(result, output_path)
        restored, extension, metadata = self.manager.decompress_file(output_path)
        self.assertEqual(extension, ".png")
        self.assertEqual(restored, output_path.read_bytes())
        self.assertEqual(metadata["algorithm"], "png")

    def test_jpeg_encoder_outputs_a_standard_jpeg_and_respects_quality(self):
        from PIL import Image
        import random

        random.seed(11)
        image = Image.new("RGB", (512, 512))
        image.putdata([(random.randrange(256), random.randrange(256), random.randrange(256))
                       for _ in range(512 * 512)])
        source = Path(self.directory) / "noise.png"
        image.save(source, format="PNG", optimize=True)

        result = self.manager.compress_file(source, "jpeg", quality=70)
        self.assertEqual(result["compressed_extension"], ".jpg")
        self.assertEqual(result["metadata"]["algorithm_metadata"]["quality"], 70)
        self.assertEqual(result["metrics"]["compressed_bytes"], len(result["compressed_file_bytes"]))
        self.assertLess(result["metrics"]["compressed_bytes"], source.stat().st_size)
        self.assertTrue(result["compressed_file_bytes"].startswith(b"\xff\xd8\xff"))
        with Image.open(io.BytesIO(result["compressed_file_bytes"])) as output:
            output.load()
            self.assertEqual(output.format, "JPEG")
            self.assertEqual(output.size, image.size)

        output_path = Path(self.directory) / "optimized.jpg"
        self.manager.save_compressed(result, output_path)
        restored, extension, metadata = self.manager.decompress_file(output_path)
        self.assertEqual(extension, ".jpg")
        self.assertEqual(restored, output_path.read_bytes())
        self.assertEqual(metadata["algorithm"], "jpeg")

    def test_png_preserves_alpha_and_jpeg_flattens_alpha_safely(self):
        from PIL import Image

        source = Path(self.directory) / "transparent.png"
        image = Image.new("RGBA", (48, 32), (0, 0, 0, 0))
        image.putpixel((0, 0), (20, 80, 220, 255))
        image.save(source)

        png_result = self.manager.compress_file(source, "png")
        with Image.open(io.BytesIO(png_result["compressed_file_bytes"])) as png:
            png.load()
            self.assertIn("A", png.getbands())
            self.assertEqual(png.getpixel((0, 0)), (20, 80, 220, 255))

        jpeg_result = self.manager.compress_file(source, "jpeg", quality=80)
        with Image.open(io.BytesIO(jpeg_result["compressed_file_bytes"])) as jpeg:
            jpeg.load()
            self.assertEqual(jpeg.format, "JPEG")
            self.assertNotIn("A", jpeg.getbands())

    def test_image_huffman_rle_and_shannon_fano_save_direct_lossless_files(self):
        from PIL import Image
        from compression.compressor import DIRECT_FORMATS

        source = Path(self.directory) / "pattern.bmp"
        image = Image.new("RGB", (300, 200), "navy")
        pixels = image.load()
        for y in range(image.height):
            for x in range(image.width):
                if x < 80:
                    pixels[x, y] = (255, 0, 0)
                elif x < 160:
                    pixels[x, y] = (0, 255, 0)
        image.save(source, format="BMP")

        expected_extensions = {"huffman": ".huff", "shannon-fano": ".sf", "rle": ".rle"}
        with Image.open(source) as original_image:
            expected_pixels = original_image.convert("RGBA").tobytes()
        for algorithm in ("huffman", "shannon-fano", "rle"):
            result, restored, restored_extension, metadata = self._round_trip(source, algorithm)
            self.assertEqual(metadata["algorithm"], algorithm)
            self.assertEqual(result["compressed_extension"], expected_extensions[algorithm])
            self.assertEqual(restored_extension, ".png")
            self.assertEqual(result["metrics"]["compressed_bytes"], len(result["compressed_file_bytes"]))
            self.assertEqual(result["restored_bytes"], restored)
            with Image.open(io.BytesIO(restored)) as restored_image:
                self.assertEqual(restored_image.format, "PNG")
                self.assertEqual(restored_image.size, original_image.size)
                self.assertEqual(restored_image.convert("RGBA").tobytes(), expected_pixels)
            expected_magic = DIRECT_FORMATS[algorithm][0]
            self.assertEqual(result["compressed_file_bytes"][:4], expected_magic)
            # The output is only the algorithm-specific compressed stream and
            # metadata; no duplicate preview PNG is embedded in the file.
            self.assertNotIn(b"mMCp", result["compressed_file_bytes"])
            self.assertFalse(result["compressed_file_bytes"].startswith(b"\x89PNG\r\n\x1a\n"))

    def test_flat_rgba_png_uses_pixel_palette_and_predictor_for_compact_streams(self):
        from PIL import Image, ImageDraw, PngImagePlugin

        source = Path(self.directory) / "checkmark.png"
        image = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.ellipse((40, 40, 472, 472), fill=(0, 190, 0, 255))
        draw.line([(110, 260), (210, 355), (395, 150)], fill=(255, 255, 255, 255),
                  width=44, joint="curve")
        png_info = PngImagePlugin.PngInfo()
        # Include ordinary source metadata so the source file is similar in
        # size to a typical exported PNG while pixel data remains simple.
        png_info.add_text("ProjectNote", "image metadata " * 900)
        image.save(source, format="PNG", pnginfo=png_info)

        original_pixels = image.tobytes()
        for algorithm, extension in (("huffman", ".huff"),
                                     ("shannon-fano", ".sf"),
                                     ("rle", ".rle")):
            result, restored, restored_extension, metadata = self._round_trip(source, algorithm)
            self.assertEqual(result["compressed_extension"], extension)
            self.assertEqual(restored_extension, ".png")
            self.assertLess(result["metrics"]["compressed_bytes"], source.stat().st_size)
            with Image.open(io.BytesIO(restored)) as decoded:
                self.assertEqual(decoded.size, image.size)
                self.assertEqual(decoded.convert("RGBA").tobytes(), original_pixels)
            image_meta = metadata["algorithm_metadata"]["image_codec"]
            self.assertEqual(image_meta["pixel_format"], "indexed-rgba-v1")
            self.assertEqual(image_meta["predictor"], "sub-left-v1")

    def test_incompressible_image_falls_back_without_growing_and_still_round_trips(self):
        from PIL import Image, PngImagePlugin
        import random

        random.seed(7)
        image = Image.new("RGB", (160, 120))
        image.putdata([(random.randrange(256), random.randrange(256), random.randrange(256))
                       for _ in range(160 * 120)])
        source = Path(self.directory) / "noise.bmp"
        image.save(source, format="BMP")

        for algorithm in ("huffman", "shannon-fano", "rle"):
            result = self.manager.compress_file(source, algorithm)
            self.assertEqual(result["metadata"]["algorithm"], algorithm)
            self.assertEqual(result["metadata"]["algorithm_metadata"]["storage_fallback"], "original")
            self.assertEqual(result["compressed_extension"], ".bmp")
            self.assertLessEqual(result["metrics"]["compressed_bytes"], source.stat().st_size)
            self.assertEqual(result["compressed_file_bytes"], source.read_bytes())

            output = Path(self.directory) / f"{algorithm}.bmp"
            self.manager.save_compressed(result, output)
            restored, extension, _ = self.manager.decompress_file(output)
            self.assertEqual(extension, ".bmp")
            self.assertEqual(restored, source.read_bytes())
            with Image.open(io.BytesIO(restored)) as decoded:
                self.assertEqual(decoded.convert("RGB").tobytes(), image.tobytes())

        png_info = PngImagePlugin.PngInfo()
        png_info.add_text("notes", "x" * 6000)
        metadata_source = Path(self.directory) / "noise-with-metadata.png"
        image.save(metadata_source, pnginfo=png_info)
        result = self.manager.compress_file(metadata_source, "huffman")
        self.assertEqual(result["metadata"]["algorithm"], "huffman")
        self.assertEqual(result["metadata"]["algorithm_metadata"]["storage_fallback"], "optimized_png")
        self.assertEqual(result["compressed_extension"], ".png")
        self.assertLess(result["metrics"]["compressed_bytes"], metadata_source.stat().st_size)
        with Image.open(io.BytesIO(result["compressed_file_bytes"])) as optimized:
            self.assertEqual(optimized.convert("RGB").tobytes(), image.tobytes())

    def test_saving_restored_image_uses_image_bytes_and_matching_extension(self):
        from PIL import Image

        source = Path(self.directory) / "pattern.bmp"
        Image.new("RGB", (32, 24), "navy").save(source, format="BMP")
        result = self.manager.compress_file(source, "huffman")
        output = Path(self.directory) / f"restored{result['metadata']['restored_extension']}"

        self.manager.save_restored_image(result, output)

        self.assertEqual(output.read_bytes(), result["restored_bytes"])
        with Image.open(output) as restored:
            self.assertEqual(restored.format, "PNG")
            self.assertEqual(restored.size, (32, 24))

        wrong_extension = Path(self.directory) / "restored.huff"
        with self.assertRaisesRegex(ValueError, "must be saved with a .png extension"):
            self.manager.save_restored_image(result, wrong_extension)

    def test_shannon_fano_is_image_only(self):
        source = _make(self.directory, "tone.wav", "-f", "lavfi", "-i", "sine=d=1")
        with self.assertRaisesRegex(ValueError, "images only"):
            self.manager.compress_file(source, "shannon-fano")

    def test_already_compressed_audio_gets_smaller(self):
        wav = _make(self.directory, "tone.wav", "-f", "lavfi", "-i", "anoisesrc=d=3:c=pink")
        mp3 = _make(self.directory, "tone.mp3", "-i", str(wav), "-b:a", "128k")
        result, restored, extension, _ = self._round_trip(mp3)
        self.assertLess(result["metrics"]["compressed_bytes"], mp3.stat().st_size)
        self.assertEqual(extension, ".ogg")
        self.assertEqual(restored[:4], b"OggS")
        self.assertLessEqual(len(restored), mp3.stat().st_size)

    def test_legacy_opus_archive_restores_as_compact_ogg_not_wav(self):
        from algorithms import audio_codec

        source = _make(self.directory, "legacy.wav", "-f", "lavfi", "-i", "sine=d=1")
        payload, audio_metadata = audio_codec.compress(source, quality=40)
        header = {
            "version": 2,
            "algorithm": "opus",
            "source_name": source.name,
            "source_extension": ".wav",
            "source_size": source.stat().st_size,
            "restored_extension": ".wav",
            "algorithm_metadata": audio_metadata,
        }
        archive = Path(self.directory) / "legacy.mcmp"
        archive.write_bytes(self.manager._pack_container(header, payload))
        restored, extension, _ = self.manager.decompress_file(archive)
        self.assertEqual(extension, ".ogg")
        self.assertEqual(restored[:4], b"OggS")
        self.assertLess(len(restored), source.stat().st_size)

    def test_video_gets_smaller_and_restores_to_mp4(self):
        source = _make(self.directory, "clip.mp4", "-f", "lavfi", "-i",
                       "testsrc2=size=640x360:rate=24:duration=3",
                       "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p")
        result, restored, extension, metadata = self._round_trip(source)
        self.assertEqual(metadata["algorithm"], "h264")
        self.assertEqual(result["compressed_extension"], ".mp4")
        self.assertEqual(result["compressed_file_bytes"][4:8], b"ftyp")
        self.assertLess(result["metrics"]["compressed_bytes"], source.stat().st_size)
        self.assertEqual(extension, ".mp4")
        self.assertEqual(restored[4:8], b"ftyp")

    def test_lossless_flag_restores_exact_bytes(self):
        source = _make(self.directory, "tone.wav", "-f", "lavfi", "-i", "sine=d=1")
        result = self.manager.compress_file(source, "huffman", lossless=True)
        self.assertEqual(result["metadata"]["algorithm"], "huffman")
        self.assertEqual(result["restored_bytes"], source.read_bytes())


class ContainerTests(unittest.TestCase):
    def test_legacy_version_1_files_still_open(self):
        import base64
        import json
        from algorithms import huffman
        data = b"legacy container test " * 20
        payload, meta = huffman.encode(data)
        legacy = {"version": 1, "algorithm": "huffman", "source_extension": ".dat",
                  "algorithm_metadata": meta, "payload_base64": base64.b64encode(payload).decode()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.mcmp"
            path.write_text(json.dumps(legacy), encoding="utf-8")
            restored, extension, _ = CompressionManager().decompress_file(path)
        self.assertEqual(restored, data)
        self.assertEqual(extension, ".dat")

    def test_invalid_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.mcmp"
            path.write_bytes(b"not a container")
            with self.assertRaises(ValueError):
                CompressionManager().decompress_file(path)


if __name__ == "__main__":
    unittest.main()
