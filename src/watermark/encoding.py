"""
Payload encoding and redundancy utilities.
"""

from __future__ import annotations


def bytes_to_bits(data: bytes) -> list[int]:
    """Convert bytes into a big-endian bit list."""
    bits = []

    for byte in data:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)

    return bits


def bits_to_bytes(bits: list[int]) -> bytes:
    """Convert a bit list back into bytes."""
    if len(bits) % 8 != 0:
        raise ValueError("Number of bits must be divisible by 8")

    output = bytearray()

    for start in range(0, len(bits), 8):
        byte = 0

        for bit in bits[start:start + 8]:
            if bit not in (0, 1):
                raise ValueError("Bits must contain only 0 or 1")

            byte = (byte << 1) | bit

        output.append(byte)

    return bytes(output)


def encode_text(text: str) -> list[int]:
    """Encode UTF-8 text into bits."""
    return bytes_to_bits(text.encode("utf-8"))


def decode_text(bits: list[int]) -> str:
    """Decode bits into UTF-8 text."""
    return bits_to_bytes(bits).decode(
        "utf-8",
        errors="replace",
    )


def repeat_bits(bits: list[int], repetitions: int) -> list[int]:
    """Repeat every bit a fixed number of times."""
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")

    result = []

    for bit in bits:
        result.extend([bit] * repetitions)

    return result


def majority_vote(bits: list[int], repetitions: int) -> list[int]:
    """Recover repeated bits using majority voting."""
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")

    if len(bits) % repetitions != 0:
        raise ValueError(
            "Input length must be divisible by repetitions"
        )

    result = []

    for start in range(0, len(bits), repetitions):
        group = bits[start:start + repetitions]

        result.append(
            int(sum(group) >= len(group) / 2)
        )

    return result
