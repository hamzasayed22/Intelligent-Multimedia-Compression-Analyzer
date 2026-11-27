import tempfile
import unittest
from pathlib import Path

from compression.compressor import CompressionManager


class FileCompressionTests(unittest.TestCase):
    def test_huffman_and_rle_save_direct_algorithm_files(self):
        source_data = b"AAAABBBBCCCCDDDD" * 100
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.dat"
            source.write_bytes(source_data)
            manager = CompressionManager()

            for algorithm, extension, signature in (
                ("huffman", ".huff", b"HUF1"),
                ("rle", ".rle", b"RLE1"),
            ):
                result = manager.compress_file(source, algorithm)
                output = Path(directory) / f"{algorithm}{extension}"
                manager.save_compressed(result, output)

                self.assertEqual(output.read_bytes()[:4], signature)
                self.assertNotEqual(output.read_bytes()[:4], b"MCMP")
                restored, restored_extension, _ = manager.decompress_file(output)
                self.assertEqual(restored, source_data)
                self.assertEqual(restored_extension, ".dat")

    def test_saved_file_size_matches_direct_output(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.bin"
            source.write_bytes(b"abcde" * 500)
            result = CompressionManager().compress_file(source, "huffman")
            output = Path(directory) / "source.huff"
            CompressionManager().save_compressed(result, output)
            self.assertEqual(output.stat().st_size, result["metrics"]["compressed_bytes"])
            self.assertEqual(output.read_bytes(), result["compressed_file_bytes"])


if __name__ == "__main__":
    unittest.main()
