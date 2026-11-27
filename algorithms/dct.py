"""
Educational 8x8 DCT image compression.

The DCT and inverse DCT are implemented directly with the mathematical sums.
Quantized coefficients are zigzag-scanned and zero-run encoded.
"""

import math
import struct

BLOCK_SIZE = 8

# Standard JPEG-like luminance quantization table.
BASE_QUANTIZATION_TABLE = [
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
]


def _alpha(index):
    return math.sqrt(1 / BLOCK_SIZE) if index == 0 else math.sqrt(2 / BLOCK_SIZE)


_COS = [
    [
        math.cos(((2 * position + 1) * frequency * math.pi) / (2 * BLOCK_SIZE))
        for position in range(BLOCK_SIZE)
    ]
    for frequency in range(BLOCK_SIZE)
]


def dct_2d(block):
    """Apply the 2D DCT to an 8x8 block of numeric pixel values."""
    result = [[0.0] * 8 for _ in range(8)]
    for u in range(8):
        for v in range(8):
            total = 0.0
            for x in range(8):
                for y in range(8):
                    total += (
                        block[x][y]
                        * _COS[u][x]
                        * _COS[v][y]
                    )
            result[u][v] = 0.25 * _alpha(u) * _alpha(v) * total
    return result


def inverse_dct_2d(coefficients):
    """Apply the inverse 2D DCT to an 8x8 coefficient block."""
    result = [[0.0] * 8 for _ in range(8)]
    for x in range(8):
        for y in range(8):
            total = 0.0
            for u in range(8):
                for v in range(8):
                    total += (
                        _alpha(u) * _alpha(v)
                        * coefficients[u][v]
                        * _COS[u][x]
                        * _COS[v][y]
                    )
            result[x][y] = 0.25 * total
    return result


def _zigzag_indices():
    indices = []
    for diagonal in range(15):
        cells = []
        for row in range(8):
            col = diagonal - row
            if 0 <= col < 8:
                cells.append((row, col))
        if diagonal % 2 == 0:
            cells.reverse()
        indices.extend(cells)
    return indices


_ZIGZAG = _zigzag_indices()


def _quant_table(quality):
    quality = max(1, min(100, int(quality)))
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    table = []
    for row in BASE_QUANTIZATION_TABLE:
        table.append([
            max(1, min(255, int((value * scale + 50) / 100)))
            for value in row
        ])
    return table


def _encode_block(values):
    """Zero-run encode a 64-value zigzag sequence as (zero_run, value)."""
    pairs = []
    zero_run = 0
    for value in values:
        if value == 0:
            zero_run += 1
        else:
            pairs.append((zero_run, int(value)))
            zero_run = 0
    # The number of pairs lets the decoder fill remaining positions with zeros.
    payload = bytearray(struct.pack(">H", len(pairs)))
    for run, value in pairs:
        payload.extend(struct.pack(">Bi", run, value))
    return bytes(payload)


def _decode_block(payload, offset):
    pair_count = struct.unpack_from(">H", payload, offset)[0]
    offset += 2
    values = []
    for _ in range(pair_count):
        run, value = struct.unpack_from(">Bi", payload, offset)
        offset += 5
        values.extend([0] * run)
        values.append(value)
    values.extend([0] * (64 - len(values)))
    if len(values) != 64:
        raise ValueError("Invalid DCT block data.")
    return values, offset


def compress_pixels(pixels, width, height, quality=50):
    """
    Compress grayscale pixels (bytes) with 8x8 DCT + quantization.
    Returns encoded bytes and metadata.
    """
    if len(pixels) != width * height:
        raise ValueError("Pixel count does not match image dimensions.")

    padded_width = ((width + 7) // 8) * 8
    padded_height = ((height + 7) // 8) * 8
    table = _quant_table(quality)

    encoded = bytearray()
    block_count = 0
    sample_quantized_block = None

    for top in range(0, padded_height, 8):
        for left in range(0, padded_width, 8):
            block = []
            for row in range(8):
                block_row = []
                for col in range(8):
                    x, y = left + col, top + row
                    pixel = pixels[y * width + x] if x < width and y < height else 0
                    block_row.append(float(pixel) - 128.0)
                block.append(block_row)

            transformed = dct_2d(block)
            quantized = [
                [int(round(transformed[r][c] / table[r][c])) for c in range(8)]
                for r in range(8)
            ]
            if sample_quantized_block is None:
                sample_quantized_block = quantized

            sequence = [quantized[r][c] for r, c in _ZIGZAG]
            encoded.extend(_encode_block(sequence))
            block_count += 1

    metadata = {
        "width": width,
        "height": height,
        "padded_width": padded_width,
        "padded_height": padded_height,
        "quality": int(quality),
        "block_count": block_count,
        "quantization_table": table,
        "sample_quantized_block": sample_quantized_block,
    }
    return bytes(encoded), metadata


def decompress_pixels(encoded, metadata):
    """Decode DCT coefficients and return reconstructed grayscale bytes."""
    width = int(metadata["width"])
    height = int(metadata["height"])
    padded_width = int(metadata["padded_width"])
    padded_height = int(metadata["padded_height"])
    table = metadata["quantization_table"]

    reconstructed = [[0] * padded_width for _ in range(padded_height)]
    offset = 0
    block_count = 0

    for top in range(0, padded_height, 8):
        for left in range(0, padded_width, 8):
            sequence, offset = _decode_block(encoded, offset)
            quantized = [[0] * 8 for _ in range(8)]
            for index, (row, col) in enumerate(_ZIGZAG):
                quantized[row][col] = sequence[index]

            dequantized = [
                [quantized[r][c] * int(table[r][c]) for c in range(8)]
                for r in range(8)
            ]
            block = inverse_dct_2d(dequantized)

            for row in range(8):
                for col in range(8):
                    value = int(round(block[row][col] + 128.0))
                    reconstructed[top + row][left + col] = max(0, min(255, value))
            block_count += 1

    if block_count != int(metadata["block_count"]) or offset != len(encoded):
        raise ValueError("Invalid DCT stream or block count.")

    return bytes(
        reconstructed[y][x]
        for y in range(height)
        for x in range(width)
    )
