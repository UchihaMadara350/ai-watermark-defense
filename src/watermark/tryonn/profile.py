from __future__ import annotations

from watermark.config import EmbedConfig


TRYONN_PARITY_SYMBOLS = 16


def default_embed_config() -> EmbedConfig:
    """Return the baseline invisible-watermark configuration for TRYONN."""
    return EmbedConfig(
        block_size=8,
        coefficient_a=(1, 5),
        coefficient_b=(1, 1),
        alpha=2.10,
        density=0.125,
    )
