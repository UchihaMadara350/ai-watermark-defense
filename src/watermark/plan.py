from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from watermark.adaptive import BlockCandidate, select_blocks
from watermark.config import EmbedConfig


@dataclass(frozen=True)
class EmbeddingPlan:
    """Frozen block layout shared by embedding and extraction."""

    config: EmbedConfig
    blocks: tuple[BlockCandidate, ...]

    @property
    def capacity(self) -> int:
        return len(self.blocks)


def create_plan(
    image: np.ndarray,
    config: EmbedConfig | None = None,
) -> EmbeddingPlan:
    """Analyze the original image once and freeze selected blocks."""

    if config is None:
        config = EmbedConfig()

    height, width = image.shape[:2]

    total_blocks = (
        height // config.block_size
    ) * (
        width // config.block_size
    )

    selected_count = max(
        1,
        int(total_blocks * config.density),
    )

    blocks = select_blocks(
        image,
        count=selected_count,
        block_size=config.block_size,
    )

    return EmbeddingPlan(
        config=config,
        blocks=tuple(blocks),
    )
