from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from watermark.adaptive import BlockCandidate, select_blocks
from watermark.dct import dct2, idct2


@dataclass(frozen=True)
class EmbedConfig:
    """Configuration for DCT watermark embedding."""

    block_size: int = 8
    coefficient_a: tuple[int, int] = (1, 5)
    coefficient_b: tuple[int, int] = (1, 1)

    # Multiplier used with the local quantization estimate.
    alpha: float = 2.10

    # Fraction of available blocks used for embedding.
    density: float = 0.125


def _validate_config(config: EmbedConfig) -> None:
    if config.block_size <= 0:
        raise ValueError("block_size must be positive.")

    if not 0 < config.density <= 1:
        raise ValueError("density must be in the range (0, 1].")

    if config.alpha <= 0:
        raise ValueError("alpha must be positive.")

    for coefficient in (
        config.coefficient_a,
        config.coefficient_b,
    ):
        if len(coefficient) != 2:
            raise ValueError(
                "DCT coefficients must contain two indices."
            )

        if any(index < 0 for index in coefficient):
            raise ValueError(
                "DCT coefficient indices must be non-negative."
            )

        if any(
            index >= config.block_size
            for index in coefficient
        ):
            raise ValueError(
                "DCT coefficient is outside the block."
            )

    if config.coefficient_a == config.coefficient_b:
        raise ValueError(
            "DCT coefficient pair must contain two different coefficients."
        )


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array.")

    if image.ndim not in (2, 3):
        raise ValueError(
            "image must be grayscale or RGB/RGBA."
        )

    if image.shape[0] < 8 or image.shape[1] < 8:
        raise ValueError(
            "image must be at least 8x8 pixels."
        )


def _embed_bit(
    block: np.ndarray,
    bit: int,
    strength: float,
    coefficient_a: tuple[int, int],
    coefficient_b: tuple[int, int],
) -> np.ndarray:
    """Embed one bit by forcing a coefficient margin."""

    if bit not in (0, 1):
        raise ValueError("bit must be 0 or 1.")

    coefficients = dct2(
        block.astype(np.float32)
    )

    a = float(coefficients[coefficient_a])
    b = float(coefficients[coefficient_b])

    if bit == 1:
        target = b + strength

        if a < target:
            delta = (target - a) / 2.0

            coefficients[coefficient_a] += delta
            coefficients[coefficient_b] -= delta

    else:
        target = a + strength

        if b < target:
            delta = (target - b) / 2.0

            coefficients[coefficient_b] += delta
            coefficients[coefficient_a] -= delta

    return np.clip(
        idct2(coefficients),
        0,
        255,
    )


def _estimate_strength(
    block: np.ndarray,
    config: EmbedConfig,
) -> float:
    """
    Estimate a local quantization-aware embedding strength.

    This is an initial approximation of JPEG quantization behavior.
    It intentionally remains simple so the model can be improved later.
    """

    coefficients = dct2(
        block.astype(np.float32)
    )

    magnitude_a = abs(
        float(coefficients[config.coefficient_a])
    )

    magnitude_b = abs(
        float(coefficients[config.coefficient_b])
    )

    local_scale = max(
        magnitude_a,
        magnitude_b,
        1.0,
    )

    return config.alpha * np.sqrt(local_scale)


def embed_bits(
    image: np.ndarray,
    bits: list[int],
    config: EmbedConfig | None = None,
) -> np.ndarray:
    """
    Embed a sequence of bits into an image.

    Bits are distributed cyclically across the selected adaptive blocks.
    """

    if config is None:
        config = EmbedConfig()

    _validate_config(config)
    _validate_image(image)

    if not bits:
        raise ValueError("bits must not be empty.")

    if any(bit not in (0, 1) for bit in bits):
        raise ValueError(
            "bits must contain only 0 or 1."
        )

    result = image.astype(
        np.float32,
        copy=True,
    )

    if result.ndim == 2:
        channel = result
    else:
        channel = result[:, :, 0]

    candidates = select_blocks(
        channel,
        count=max(
            1,
            int(
                (
                    channel.shape[0]
                    // config.block_size
                )
                * (
                    channel.shape[1]
                    // config.block_size
                )
                * config.density
            ),
        ),
        block_size=config.block_size,
    )

    for index, candidate in enumerate(candidates):
        bit = bits[index % len(bits)]

        y = candidate.y
        x = candidate.x

        block = channel[
            y:y + config.block_size,
            x:x + config.block_size,
        ]

        strength = _estimate_strength(
            block,
            config,
        )

        channel[
            y:y + config.block_size,
            x:x + config.block_size,
        ] = _embed_bit(
            block,
            bit,
            strength,
            config.coefficient_a,
            config.coefficient_b,
        )

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


def embed_bit(
    block: np.ndarray,
    bit: int,
    strength: float,
    config: EmbedConfig | None = None,
) -> np.ndarray:
    """Public helper for embedding one bit into one DCT block."""

    if config is None:
        config = EmbedConfig()

    _validate_config(config)

    if block.shape != (
        config.block_size,
        config.block_size,
    ):
        raise ValueError(
            "block has an invalid shape."
        )

    return _embed_bit(
        block,
        bit,
        strength,
        config.coefficient_a,
        config.coefficient_b,
    )
