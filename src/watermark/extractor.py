from __future__ import annotations

import numpy as np

from watermark.config import EmbedConfig
from watermark.dct import dct2
from watermark.plan import EmbeddingPlan, create_plan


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


def extract_bits(
    image: np.ndarray,
    count: int,
    config: EmbedConfig | None = None,
    plan: EmbeddingPlan | None = None,
) -> list[int]:
    """
    Extract watermark bits from an image.

    A frozen embedding plan should be supplied when available so
    extraction examines exactly the same blocks used for embedding.

    For backward compatibility, if no plan is supplied, a plan is
    created from the supplied image.
    """

    if config is None:
        config = EmbedConfig()

    _validate_image(image)

    if count <= 0:
        raise ValueError(
            "count must be positive."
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

    if count > plan.capacity:
        raise ValueError(
            f"Requested {count} bits, "
            f"but only {plan.capacity} "
            "embedded positions are available."
        )

    if image.ndim == 2:
        channel = image
    else:
        channel = image[:, :, 0]

    bits: list[int] = []

    for candidate in plan.blocks[:count]:
        y = candidate.y
        x = candidate.x

        block = channel[
            y:y + config.block_size,
            x:x + config.block_size,
        ]

        coefficients = dct2(
            block.astype(np.float32)
        )

        a = float(
            coefficients[
                config.coefficient_a
            ]
        )

        b = float(
            coefficients[
                config.coefficient_b
            ]
        )

        bits.append(
            1 if a > b else 0
        )

    return bits
