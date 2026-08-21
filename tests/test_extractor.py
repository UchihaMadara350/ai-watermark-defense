import numpy as np
import pytest

from watermark.config import EmbedConfig
from watermark.embedder import embed_bits
from watermark.extractor import extract_bits
from watermark.plan import create_plan


def test_extract_raw_bits_after_embedding():
    image = np.full(
        (64, 64),
        128,
        dtype=np.uint8,
    )

    bits = [0, 1, 1, 0]

    plan = create_plan(image)

    watermarked = embed_bits(
        image,
        bits,
        plan=plan,
    )

    recovered = extract_bits(
        watermarked,
        len(bits),
        plan=plan,
    )

    assert recovered == bits


def test_extract_rgb_bits_after_embedding():
    image = np.full(
        (64, 64, 3),
        128,
        dtype=np.uint8,
    )

    bits = [1, 0, 1, 1]

    plan = create_plan(image)

    watermarked = embed_bits(
        image,
        bits,
        plan=plan,
    )

    recovered = extract_bits(
        watermarked,
        len(bits),
        plan=plan,
    )

    assert recovered == bits


def test_extract_custom_configuration():
    image = np.full(
        (64, 64),
        128,
        dtype=np.uint8,
    )

    bits = [1, 0, 0, 1]

    config = EmbedConfig(
        coefficient_a=(1, 3),
        coefficient_b=(2, 1),
        alpha=2.0,
        density=0.25,
    )

    plan = create_plan(
        image,
        config,
    )

    watermarked = embed_bits(
        image,
        bits,
        config,
        plan=plan,
    )

    recovered = extract_bits(
        watermarked,
        len(bits),
        config,
        plan=plan,
    )

    assert recovered == bits


def test_extract_rejects_zero_count():
    image = np.zeros(
        (64, 64),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        extract_bits(
            image,
            0,
        )


def test_extract_rejects_too_many_bits():
    image = np.zeros(
        (64, 64),
        dtype=np.uint8,
    )

    config = EmbedConfig(
        density=0.125,
    )

    with pytest.raises(ValueError):
        extract_bits(
            image,
            100,
            config,
        )


def test_extract_rejects_small_image():
    image = np.zeros(
        (4, 4),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        extract_bits(
            image,
            1,
        )
