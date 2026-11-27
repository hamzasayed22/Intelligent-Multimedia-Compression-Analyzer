import unittest

from algorithms import dct, huffman, rle, shannon_fano


class CompressionAlgorithmTests(unittest.TestCase):
    def test_huffman_round_trip(self):
        for data in (b"", b"aaaaaa", b"abracadabra", bytes(range(256))):
            encoded, metadata = huffman.encode(data)
            self.assertEqual(huffman.decode(encoded, metadata), data)

    def test_rle_round_trip(self):
        for data in (b"", b"aaaaaa", b"abbbccdddd", bytes(range(256))):
            encoded, metadata = rle.encode(data)
            self.assertEqual(rle.decode(encoded, metadata), data)

    def test_rle_reads_legacy_run_pair_streams(self):
        import struct
        original = b"AAAABB"
        legacy_stream = struct.pack(">IB", 4, ord("A")) + struct.pack(">IB", 2, ord("B"))
        self.assertEqual(rle.decode(legacy_stream, {"original_length": len(original)}), original)

    def test_shannon_fano_round_trip(self):
        for data in (b"", b"a", b"aaaaaa", b"abracadabra", bytes(range(256)), b"abc" * 1000):
            encoded, metadata = shannon_fano.encode(data)
            self.assertEqual(shannon_fano.decode(encoded, metadata), data)

    def test_shannon_fano_is_deterministic(self):
        data = b"repeated image-like byte patterns" * 40
        first = shannon_fano.encode(data)
        second = shannon_fano.encode(data)
        self.assertEqual(first, second)

    def test_dct_round_trip_shape(self):
        width, height = 9, 11
        pixels = bytes((i * 13) % 256 for i in range(width * height))
        encoded, metadata = dct.compress_pixels(pixels, width, height, quality=85)
        decoded = dct.decompress_pixels(encoded, metadata)
        self.assertEqual(len(decoded), len(pixels))
        self.assertEqual(metadata["block_count"], 4)


if __name__ == "__main__":
    unittest.main()
