"""Run-Length Encoding for byte sequences.

New streams use a PackBits-style packet format that stores non-repeating data
as literal blocks rather than paying a fixed five-byte cost per input byte.
The decoder also understands the original run-pair format for compatibility
with files produced by earlier project versions.
"""
from __future__ import annotations

import struct


_MAX_PACKET = 128


def encode(data: bytes):
    """Encode bytes using repeat packets and literal packets.

    A control byte in 0..127 is followed by 1..128 literal bytes. A control
    byte in -1..-127 is followed by one value repeated 2..128 times. -128 is
    reserved as a no-op marker.
    """
    if not data:
        return b"", {"original_length": 0, "packet_count": 0, "encoding": "packbits-v2"}

    output = bytearray()
    packet_count = 0
    i = 0
    length = len(data)

    while i < length:
        # A repeat packet is useful from two identical bytes upward.
        run_length = 1
        while (i + run_length < length and data[i + run_length] == data[i]
               and run_length < _MAX_PACKET):
            run_length += 1

        if run_length >= 2:
            output.append((1 - run_length) & 0xFF)  # signed control: -1 .. -127
            output.append(data[i])
            packet_count += 1
            i += run_length
            continue

        # Accumulate a literal block until a repeat starts or the packet fills.
        literal_start = i
        i += 1
        while i < length and i - literal_start < _MAX_PACKET:
            next_run = 1
            while (i + next_run < length and data[i + next_run] == data[i]
                   and next_run < 2):
                next_run += 1
            if next_run >= 2:
                break
            i += 1

        literal = data[literal_start:i]
        output.append(len(literal) - 1)
        output.extend(literal)
        packet_count += 1

    return bytes(output), {
        "original_length": length,
        "packet_count": packet_count,
        "encoding": "packbits-v2",
    }


def _decode_packbits(encoded: bytes, metadata: dict) -> bytes:
    output = bytearray()
    i = 0
    while i < len(encoded):
        control = struct.unpack("b", encoded[i:i + 1])[0]
        i += 1

        if control >= 0:
            count = control + 1
            end = i + count
            if end > len(encoded):
                raise ValueError("Invalid RLE stream: incomplete literal packet.")
            output.extend(encoded[i:end])
            i = end
        elif control >= -127:
            if i >= len(encoded):
                raise ValueError("Invalid RLE stream: missing repeated value.")
            output.extend(bytes([encoded[i]]) * (1 - control))
            i += 1
        # control == -128 is a no-op, reserved for format compatibility.

    expected = int(metadata["original_length"])
    if len(output) != expected:
        raise ValueError("Invalid RLE data: decoded length does not match metadata.")
    return bytes(output)


def _decode_legacy_run_pairs(encoded: bytes, metadata: dict) -> bytes:
    if len(encoded) % 5 != 0:
        raise ValueError("Invalid RLE stream: incomplete run pair.")

    output = bytearray()
    for offset in range(0, len(encoded), 5):
        count, value = struct.unpack(">IB", encoded[offset:offset + 5])
        if count == 0:
            raise ValueError("Invalid RLE stream: zero-length run.")
        output.extend(bytes([value]) * count)

    expected = int(metadata["original_length"])
    if len(output) != expected:
        raise ValueError("Invalid RLE data: decoded length does not match metadata.")
    return bytes(output)


def decode(encoded: bytes, metadata: dict):
    """Decode new PackBits-v2 streams and legacy run-pair streams."""
    if metadata.get("encoding") == "packbits-v2":
        return _decode_packbits(encoded, metadata)
    return _decode_legacy_run_pairs(encoded, metadata)
