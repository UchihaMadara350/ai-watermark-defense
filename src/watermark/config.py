from __future__ import annotations

from dataclasses import dataclass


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

    # Optional JPEG quantization table.
    #
    # When supplied, embedding strength is derived from the
    # quantization values of the selected DCT coefficients.
    quantization_table: tuple[tuple[float, ...], ...] | None = None
