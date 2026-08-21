from __future__ import annotations

import numpy as np

from watermark.config import EmbedConfig
from watermark.dct import dct2, idct2
from watermark.plan import EmbeddingPlan, create_plan


def _validate_config(config: EmbedConfig) -> None:
    if config.block_size <= 0:
        raise ValueError("block_size must be positive.")

    if not 0 < config.density <= 1:
        raise ValueError("density must be in the range (0, 1].")

    if config.alpha <= 0:
        raise ValueError("alpha must be positive.")

    if config.quantization_table is not None:
        table = np.asarray(
            config.quantization_table,
            dtype=np.float32,
        )

        if table.shape != (
            config.block_size,
            config.block_size,
        ):
            raise ValueError(
                "quantization_table must match block_size."
            )

        if not np.all(np.isfinite(table)):
            raise ValueError(
                "quantization_table must contain finite values."
            )

        if np.any(table <= 0):
            raise ValueError(
                "quantization_table values must be positive."
            )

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

    if config.quantization_table is not None:
        table = np.asarray(
            config.quantization_table,
            dtype=np.float32,
        )

        return config.alpha * max(
            float(table[config.coefficient_a]),
            float(table[config.coefficient_b]),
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
    plan: EmbeddingPlan | None = None,
    return_plan: bool = False,
) -> np.ndarray | tuple[np.ndarray, EmbeddingPlan]:
    """
    Embed a sequence of bits into an image.

    A plan created from the original image freezes the adaptive
    block positions. The same plan can then be supplied to extraction.

    By default this returns only the watermarked image, preserving the
    original API.

    If return_plan=True, returns:
        (watermarked_image, embedding_plan)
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

    if plan is None:
        plan = create_plan(
            image,
            config,
        )
    elif plan.config != config:
        raise ValueError(
            "plan configuration does not match config."
        )

    if not plan.blocks:
        raise ValueError(
            "embedding plan contains no blocks."
        )

    if len(bits) > plan.capacity:
        raise ValueError(
            f"Payload contains {len(bits)} bits, "
            f"but the embedding plan has only "
            f"{plan.capacity} positions."
        )

    result = image.astype(
        np.float32,
        copy=True,
    )

    if result.ndim == 2:
        channel = result
    else:
        channel = result[:, :, 0]

    for index, candidate in enumerate(plan.blocks):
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
            x:x + config.block_size
        ] = _embed_bit(
            block,
            bit,
            strength,
            config.coefficient_a,
            config.coefficient_b,
        )

    watermarked = np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)

    if return_plan:
        return watermarked, plan

    return watermarked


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
