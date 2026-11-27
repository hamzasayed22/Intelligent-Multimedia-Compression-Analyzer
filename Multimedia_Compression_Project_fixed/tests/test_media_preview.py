import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from algorithms.ffmpeg_utils import find_ffmpeg
from compression.compressor import CompressionManager
from gui.media_preview import create_audio_waveform, extract_video_frame, get_media_summary


class ImagePreviewControlTests(unittest.TestCase):
    def test_preview_button_opens_the_image_assigned_to_its_card(self):
        from gui.main_window import CompressionApp

        for image_path in (Path("original.png"), Path("compressed.png")):
            app = Mock()
            app._preview_refs = []
            widget = Mock()
            with patch("gui.main_window.make_thumb", return_value=object()):
                CompressionApp._set_preview(
                    app, widget, b"image data", image_path.name,
                    play_path=image_path, media_kind="image",
                )

            self.assertEqual(widget.play_btn.configure.call_args.kwargs["text"], "Preview")
            widget.play_btn.configure.call_args.kwargs["command"]()
            app._open_image_preview.assert_called_once_with(image_path)
            widget.stop_btn.pack_forget.assert_called_once()
            widget.preview_controls.pack.assert_called_once_with(pady=(0, 12))


def _ffmpeg_available():
    try:
        find_ffmpeg()
        return True
    except RuntimeError:
        return False


@unittest.skipUnless(_ffmpeg_available(), "ffmpeg is not available")
class MediaPreviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ffmpeg = find_ffmpeg()
        self.audio = self.root / "preview.wav"
        self.video = self.root / "preview.mp4"
        subprocess.run([
            self.ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi",
            "-i", "sine=frequency=440:duration=1.5", str(self.audio),
        ], check=True)
        subprocess.run([
            self.ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi",
            "-i", "testsrc2=size=320x240:rate=15:duration=1.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(self.video),
        ], check=True)

    def tearDown(self):
        self.temp.cleanup()

    def test_audio_waveform_is_rendered(self):
        image = create_audio_waveform(self.audio)
        self.assertEqual(image.size, (520, 180))
        self.assertEqual(image.mode, "RGB")

    def test_video_frame_is_extracted(self):
        image = extract_video_frame(self.video)
        self.assertEqual(image.size, (520, 300))
        self.assertEqual(image.mode, "RGB")

    def test_media_summaries_include_duration(self):
        self.assertIn("00:00:01", get_media_summary(self.audio, "audio"))
        self.assertIn("00:00:01", get_media_summary(self.video, "video"))

    def test_before_and_after_previews_work_for_compressed_audio_and_video(self):
        manager = CompressionManager()

        audio_result = manager.compress_file(self.audio, "opus", quality=45)
        compressed_audio = self.root / "compressed.ogg"
        compressed_audio.write_bytes(audio_result["compressed_file_bytes"])
        self.assertEqual(create_audio_waveform(self.audio).size, (520, 180))
        self.assertEqual(create_audio_waveform(compressed_audio, color="#22C55E").size, (520, 180))

        video_result = manager.compress_file(self.video, "h264", quality=45)
        compressed_video = self.root / "compressed.mp4"
        compressed_video.write_bytes(video_result["compressed_file_bytes"])
        self.assertEqual(extract_video_frame(self.video).size, (520, 300))
        self.assertEqual(extract_video_frame(compressed_video).size, (520, 300))


if __name__ == "__main__":
    unittest.main()
