from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BlockCandidate:
    """A candidate image block and its measured properties."""

    y: int
    x: int
    variance: float


def find_blocks(
    image: np.ndarray,
    block_size: int = 8,
) -> list[BlockCandidate]:
    """
    Analyze an image and return all valid non-overlapping blocks.

    Blocks are ranked later by the caller. This function only measures
    local variance so the selection strategy remains separate.
    """

    if image.ndim == 3:
        image = np.mean(
            image.astype(np.float32),
            axis=2,
        )
    else:
        image = image.astype(np.float32)

    height, width = image.shape

    blocks: list[BlockCandidate] = []

    for y in range(
        0,
        height - block_size + 1,
        block_size,
    ):
        for x in range(
            0,
            width - block_size + 1,
            block_size,
        ):
            block = image[
                y:y + block_size,
                x:x + block_size,
            ]

            blocks.append(
                BlockCandidate(
                    y=y,
                    x=x,
                    variance=float(
                        np.var(block)
                    ),
                )
            )

    return blocks


def select_blocks(
    image: np.ndarray,
    count: int,
    block_size: int = 8,
) -> list[BlockCandidate]:
    """
    Select the most stable blocks for watermark embedding.

    Lower local variance is currently treated as more stable.
    """

    if count <= 0:
        return []

    candidates = find_blocks(
        image,
        block_size=block_size,
    )

    if count > len(candidates):
        raise ValueError(
            f"Requested {count} blocks, "
            f"but only {len(candidates)} are available."
        )

    candidates.sort(
        key=lambda block: block.variance
    )

    return candidates[:count]
