import numpy as np
import pytest

from watermark.adaptive import (
    BlockCandidate,
    find_blocks,
    select_blocks,
)


def test_find_blocks_count():
    image = np.zeros(
        (16, 16),
        dtype=np.float32,
    )

    blocks = find_blocks(
        image,
        block_size=8,
    )

    assert len(blocks) == 4


def test_find_blocks_coordinates():
    image = np.zeros(
        (16, 16),
        dtype=np.float32,
    )

    blocks = find_blocks(
        image,
        block_size=8,
    )

    coordinates = {
        (block.y, block.x)
        for block in blocks
    }

    assert coordinates == {
        (0, 0),
        (0, 8),
        (8, 0),
        (8, 8),
    }


def test_uniform_block_has_zero_variance():
    image = np.full(
        (8, 8),
        128,
        dtype=np.float32,
    )

    blocks = find_blocks(image)

    assert len(blocks) == 1
    assert blocks[0].variance == pytest.approx(0.0)


def test_select_blocks_prefers_low_variance():
    image = np.zeros(
        (16, 16),
        dtype=np.float32,
    )

    image[0:8, 8:16] = 100
    image[8:16, 0:8] = 200
    image[8:16, 8:16] = 50

    selected = select_blocks(
        image,
        count=2,
        block_size=8,
    )

    selected_coordinates = [
        (block.y, block.x)
        for block in selected
    ]

    assert selected_coordinates == [
        (0, 0),
        (0, 8),
    ]


def test_select_zero_returns_empty():
    image = np.zeros(
        (16, 16),
        dtype=np.float32,
    )

    assert select_blocks(
        image,
        count=0,
    ) == []


def test_select_too_many_blocks_raises():
    image = np.zeros(
        (8, 8),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        select_blocks(
            image,
            count=2,
        )


def test_rgb_image_is_supported():
    image = np.zeros(
        (16, 16, 3),
        dtype=np.uint8,
    )

    image[8:, 8:] = 255

    blocks = find_blocks(
        image,
        block_size=8,
    )

    assert len(blocks) == 4
    assert all(
        isinstance(block, BlockCandidate)
        for block in blocks
    )
