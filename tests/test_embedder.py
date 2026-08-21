import numpy as np
import pytest

from watermark.embedder import (
    EmbedConfig,
    embed_bit,
    embed_bits,
)


def test_embed_bit_zero_preserves_shape():
    block = np.full(
        (8, 8),
        128,
        dtype=np.float32,
    )

    result = embed_bit(
        block,
        bit=0,
        strength=10.0,
    )

    assert result.shape == (8, 8)
    assert result.dtype == np.float64 or result.dtype == np.float32


def test_embed_bit_one_preserves_shape():
    block = np.full(
        (8, 8),
        128,
        dtype=np.float32,
    )

    result = embed_bit(
        block,
        bit=1,
        strength=10.0,
    )

    assert result.shape == (8, 8)


@pytest.mark.parametrize("bit", [-1, 2, 3])
def test_embed_bit_rejects_invalid_bit(bit):
    block = np.zeros(
        (8, 8),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        embed_bit(
            block,
            bit=bit,
            strength=10.0,
        )


def test_embed_bits_returns_uint8_image():
    image = np.full(
        (64, 64, 3),
        128,
        dtype=np.uint8,
    )

    result = embed_bits(
        image,
        [0, 1, 1, 0],
    )

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert np.all(result >= 0)
    assert np.all(result <= 255)


def test_embed_bits_supports_grayscale():
    image = np.full(
        (64, 64),
        128,
        dtype=np.uint8,
    )

    result = embed_bits(
        image,
        [0, 1, 1, 0],
    )

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_empty_bits_rejected():
    image = np.zeros(
        (64, 64),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        embed_bits(
            image,
            [],
        )


def test_invalid_bits_rejected():
    image = np.zeros(
        (64, 64),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        embed_bits(
            image,
            [0, 1, 2, 1],
        )


def test_invalid_density_rejected():
    image = np.zeros(
        (64, 64),
        dtype=np.uint8,
    )

    config = EmbedConfig(
        density=0.0,
    )

    with pytest.raises(ValueError):
        embed_bits(
            image,
            [0, 1],
            config,
        )


def test_invalid_alpha_rejected():
    image = np.zeros(
        (64, 64),
        dtype=np.uint8,
    )

    config = EmbedConfig(
        alpha=0.0,
    )

    with pytest.raises(ValueError):
        embed_bits(
            image,
            [0, 1],
            config,
        )


def test_invalid_image_shape_rejected():
    image = np.zeros(
        (4, 4),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        embed_bits(
            image,
            [0, 1],
        )


def test_custom_configuration():
    image = np.full(
        (32, 32),
        128,
        dtype=np.uint8,
    )

    config = EmbedConfig(
        block_size=8,
        coefficient_a=(1, 3),
        coefficient_b=(2, 1),
        alpha=1.5,
        density=0.25,
    )

    result = embed_bits(
        image,
        [0, 1, 0, 1],
        config,
    )

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_embedding_changes_image():
    image = np.full(
        (64, 64),
        128,
        dtype=np.uint8,
    )

    result = embed_bits(
        image,
        [1, 1, 1, 1],
    )

    assert not np.array_equal(
        image,
        result,
    )


def test_quantization_table_changes_strength_path():
    image = np.full(
        (32, 32),
        128,
        dtype=np.uint8,
    )

    table = tuple(
        tuple(10.0 for _ in range(8))
        for _ in range(8)
    )

    config = EmbedConfig(
        quantization_table=table,
    )

    result = embed_bits(
        image,
        [0, 1],
        config,
    )

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_invalid_quantization_table_shape_rejected():
    image = np.zeros(
        (32, 32),
        dtype=np.uint8,
    )

    config = EmbedConfig(
        quantization_table=(
            (10.0, 10.0),
            (10.0, 10.0),
        ),
    )

    with pytest.raises(ValueError):
        embed_bits(
            image,
            [0, 1],
            config,
        )


def test_invalid_quantization_table_values_rejected():
    image = np.zeros(
        (32, 32),
        dtype=np.uint8,
    )

    config = EmbedConfig(
        quantization_table=tuple(
            tuple(
                0.0 if (y == 0 and x == 0) else 10.0
                for x in range(8)
            )
            for y in range(8)
        ),
    )

    with pytest.raises(ValueError):
        embed_bits(
            image,
            [0, 1],
            config,
        )
