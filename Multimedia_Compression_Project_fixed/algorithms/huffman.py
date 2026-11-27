"""Huffman coding for byte sequences. No external compression library is used."""

from collections import Counter
import heapq


class _Node:
    def __init__(self, frequency, symbol=None, left=None, right=None):
        self.frequency = frequency
        self.symbol = symbol
        self.left = left
        self.right = right


def _build_tree(data: bytes):
    frequencies = Counter(data)
    heap = []
    order = 0

    for symbol, frequency in sorted(frequencies.items()):
        heapq.heappush(heap, (frequency, order, _Node(frequency, symbol=symbol)))
        order += 1

    if not heap:
        return None, frequencies

    while len(heap) > 1:
        f1, _, left = heapq.heappop(heap)
        f2, _, right = heapq.heappop(heap)
        parent = _Node(f1 + f2, left=left, right=right)
        heapq.heappush(heap, (parent.frequency, order, parent))
        order += 1

    return heap[0][2], frequencies


def _make_codes(node, prefix="", codes=None):
    if codes is None:
        codes = {}
    if node is None:
        return codes
    if node.symbol is not None:
        codes[node.symbol] = prefix or "0"
        return codes
    _make_codes(node.left, prefix + "0", codes)
    _make_codes(node.right, prefix + "1", codes)
    return codes


def encode(data: bytes):
    """Return (encoded_bytes, metadata). Metadata is needed for decoding."""
    if not data:
        return b"", {"frequencies": [], "original_length": 0, "bit_length": 0}

    tree, frequencies = _build_tree(data)
    codes = _make_codes(tree)
    bit_string = "".join(codes[value] for value in data)
    bit_length = len(bit_string)

    padding = (-bit_length) % 8
    bit_string += "0" * padding
    encoded = bytes(
        int(bit_string[index:index + 8], 2)
        for index in range(0, len(bit_string), 8)
    )

    metadata = {
        "frequencies": [[symbol, count] for symbol, count in sorted(frequencies.items())],
        "original_length": len(data),
        "bit_length": bit_length,
    }
    return encoded, metadata


def decode(encoded: bytes, metadata: dict):
    """Reconstruct the original byte sequence from encode() output."""
    original_length = int(metadata["original_length"])
    if original_length == 0:
        return b""

    frequencies = {int(symbol): int(count) for symbol, count in metadata["frequencies"]}
    heap = []
    order = 0
    for symbol, frequency in sorted(frequencies.items()):
        heapq.heappush(heap, (frequency, order, _Node(frequency, symbol=symbol)))
        order += 1

    while len(heap) > 1:
        f1, _, left = heapq.heappop(heap)
        f2, _, right = heapq.heappop(heap)
        parent = _Node(f1 + f2, left=left, right=right)
        heapq.heappush(heap, (parent.frequency, order, parent))
        order += 1

    root = heap[0][2]
    if root.symbol is not None:
        return bytes([root.symbol]) * original_length

    bits = "".join(f"{byte:08b}" for byte in encoded)[:int(metadata["bit_length"])]
    output = bytearray()
    node = root
    for bit in bits:
        node = node.left if bit == "0" else node.right
        if node.symbol is not None:
            output.append(node.symbol)
            if len(output) == original_length:
                break
            node = root

    if len(output) != original_length:
        raise ValueError("Invalid Huffman data: decoded length does not match metadata.")
    return bytes(output)
