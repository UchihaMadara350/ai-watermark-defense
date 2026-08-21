"""
Reusable DCT-domain watermark primitives.
"""

from __future__ import annotations

import numpy as np
from scipy.fftpack import dct, idct


BLOCK_SIZE = 8
DEFAULT_COEF_A = (3, 4)
DEFAULT_COEF_B = (4, 3)


def dct2(block: np.ndarray) -> np.ndarray:
    """Compute a 2-D orthonormal DCT."""
    return dct(
        dct(block, axis=0, norm="ortho"),
        axis=1,
        norm="ortho",
    )


def idct2(coefficients: np.ndarray) -> np.ndarray:
    """Compute a 2-D inverse orthonormal DCT."""
    return idct(
        idct(coefficients, axis=0, norm="ortho"),
        axis=1,
        norm="ortho",
    )


def embed_bit(
    block: np.ndarray,
    bit: int,
    *,
    strength: float = 16.0,
    coefficient_a: tuple[int, int] = DEFAULT_COEF_A,
    coefficient_b: tuple[int, int] = DEFAULT_COEF_B,
) -> np.ndarray:
    """Embed one binary bit using the relative ordering of two DCT coefficients."""

    if bit not in (0, 1):
        raise ValueError("bit must be 0 or 1")

    if strength <= 0:
        raise ValueError("strength must be positive")

    block = np.asarray(block, dtype=np.float32)

    if block.shape != (BLOCK_SIZE, BLOCK_SIZE):
        raise ValueError("block must be 8x8")

    coefficients = dct2(block)

    a = coefficients[coefficient_a]
    b = coefficients[coefficient_b]

    if bit == 1:
        if a <= b + strength:
            delta = (b + strength - a) / 2.0
            coefficients[coefficient_a] += delta
            coefficients[coefficient_b] -= delta
    else:
        if b <= a + strength:
            delta = (a + strength - b) / 2.0
            coefficients[coefficient_b] += delta
            coefficients[coefficient_a] -= delta

    return np.clip(idct2(coefficients), 0, 255)


def extract_bit(
    block: np.ndarray,
    *,
    coefficient_a: tuple[int, int] = DEFAULT_COEF_A,
    coefficient_b: tuple[int, int] = DEFAULT_COEF_B,
) -> int:
    """Extract one binary bit from an 8x8 block."""

    block = np.asarray(block, dtype=np.float32)

    if block.shape != (BLOCK_SIZE, BLOCK_SIZE):
        raise ValueError("block must be 8x8")

    coefficients = dct2(block)

    return int(
        coefficients[coefficient_a]
        > coefficients[coefficient_b]
    )
