"""Lossless Shannon-Fano entropy coding for arbitrary byte streams.

This is intended as an educational compression option for image files. Since
PNG/JPEG/WebP files are usually already compressed, Shannon-Fano may not reduce
their size; the caller should always display the measured archive size.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple


def _build_codes(frequencies: Counter[int]) -> Dict[int, str]:
    """Build a deterministic Shannon-Fano code table from byte frequencies."""
    symbols = sorted(frequencies.items(), key=lambda item: (-item[1], item[0]))
    codes: Dict[int, str] = {}

    def split(items: List[Tuple[int, int]], prefix: str) -> None:
        if len(items) == 1:
            # A one-symbol alphabet still needs one bit per symbol so the bit
            # stream has an unambiguous, valid codeword.
            codes[items[0][0]] = prefix or "0"
            return

        total = sum(count for _, count in items)
        left_total = 0
        best_index = 1
        best_difference = None
        for index in range(1, len(items)):
            left_total += items[index - 1][1]
            difference = abs(total - 2 * left_total)
            if best_difference is None or difference < best_difference:
                best_difference = difference
                best_index = index

        split(items[:best_index], prefix + "0")
        split(items[best_index:], prefix + "1")

    if symbols:
        split(symbols, "")
    return codes


def encode(data: bytes) -> tuple[bytes, dict]:
    """Encode bytes and return ``(packed_bits, metadata)``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("Shannon-Fano input must be bytes-like.")
    source = bytes(data)
    if not source:
        return b"", {
            "codec": "shannon-fano",
            "original_size": 0,
            "bit_length": 0,
            "padding_bits": 0,
            "code_table": [],
        }

    codes = _build_codes(Counter(source))
    packed = bytearray()
    accumulator = 0
    used_bits = 0
    bit_length = 0

    for symbol in source:
        code = codes[symbol]
        bit_length += len(code)
        for bit in code:
            accumulator = (accumulator << 1) | (bit == "1")
            used_bits += 1
            if used_bits == 8:
                packed.append(accumulator)
                accumulator = 0
                used_bits = 0

    padding_bits = (8 - used_bits) % 8
    if used_bits:
        packed.append(accumulator << padding_bits)

    metadata = {
        "codec": "shannon-fano",
        "original_size": len(source),
        "bit_length": bit_length,
        "padding_bits": padding_bits,
        # An ordered list keeps JSON metadata compact and deterministic.
        "code_table": [[symbol, codes[symbol]] for symbol in sorted(codes)],
    }
    return bytes(packed), metadata


def decode(payload: bytes, metadata: dict) -> bytes:
    """Decode a Shannon-Fano byte stream using its stored code table."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("Shannon-Fano payload must be bytes-like.")

    source = bytes(payload)
    original_size = int(metadata.get("original_size", -1))
    bit_length = int(metadata.get("bit_length", -1))
    padding_bits = int(metadata.get("padding_bits", -1))
    table = metadata.get("code_table")

    if original_size < 0 or bit_length < 0 or padding_bits not in range(8):
        raise ValueError("Invalid Shannon-Fano metadata.")
    if len(source) * 8 - padding_bits != bit_length:
        raise ValueError("Shannon-Fano payload length does not match its metadata.")
    if not isinstance(table, list):
        raise ValueError("Missing Shannon-Fano code table.")
    if original_size == 0:
        if bit_length or source or table:
            raise ValueError("Invalid empty Shannon-Fano stream.")
        return b""

    # Build a prefix tree for decoding.
    root: dict = {}
    seen_symbols = set()
    for entry in table:
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError("Invalid Shannon-Fano code-table entry.")
        symbol, code = entry
        if not isinstance(symbol, int) or not 0 <= symbol <= 255:
            raise ValueError("Invalid Shannon-Fano symbol.")
        if symbol in seen_symbols or not isinstance(code, str) or not code or any(c not in "01" for c in code):
            raise ValueError("Invalid Shannon-Fano code.")
        seen_symbols.add(symbol)
        node = root
        for bit in code:
            if "symbol" in node:
                raise ValueError("Shannon-Fano code table is not prefix-free.")
            node = node.setdefault(bit, {})
        if node or "symbol" in node:
            raise ValueError("Shannon-Fano code table contains a prefix collision.")
        node["symbol"] = symbol

    output = bytearray()
    node = root
    for bit_index in range(bit_length):
        byte_value = source[bit_index // 8]
        bit = str((byte_value >> (7 - (bit_index % 8))) & 1)
        if bit not in node:
            raise ValueError("Invalid Shannon-Fano bit stream.")
        node = node[bit]
        if "symbol" in node:
            output.append(node["symbol"])
            node = root
            if len(output) > original_size:
                raise ValueError("Shannon-Fano stream expands beyond its declared size.")

    if node is not root or len(output) != original_size:
        raise ValueError("Shannon-Fano stream is incomplete or corrupted.")
    return bytes(output)
