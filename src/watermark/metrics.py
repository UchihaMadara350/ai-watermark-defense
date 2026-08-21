"""
Image and watermark evaluation metrics.
"""

from __future__ import annotations

import numpy as np
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity,
)


def image_metrics(
    original: np.ndarray,
    modified: np.ndarray,
) -> dict[str, float]:
    """Calculate PSNR, SSIM, and MAE."""
    original = np.asarray(original, dtype=np.float32)
    modified = np.asarray(modified, dtype=np.float32)

    if original.shape != modified.shape:
        raise ValueError("Images must have identical shapes")

    error = np.mean(
        (original - modified) ** 2
    )

    if error == 0:
        psnr = float("inf")
    else:
        psnr = peak_signal_noise_ratio(
            original,
            modified,
            data_range=255,
        )

    ssim = structural_similarity(
        original,
        modified,
        channel_axis=2,
        data_range=255,
    )

    mae = float(
        np.mean(np.abs(original - modified))
    )

    return {
        "psnr": float(psnr),
        "ssim": float(ssim),
        "mae": mae,
    }


def bit_accuracy(
    expected: list[int],
    actual: list[int],
) -> float:
    """Calculate binary watermark bit accuracy."""
    if not expected:
        raise ValueError("Expected bits cannot be empty")

    count = min(len(expected), len(actual))

    if count == 0:
        return 0.0

    return float(
        np.mean(
            np.asarray(expected[:count])
            == np.asarray(actual[:count])
        )
    )
