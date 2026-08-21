import numpy as np
import pytest

from src.watermark.dct import (
    BLOCK_SIZE,
    dct2,
    idct2,
    embed_bit,
    extract_bit,
)

from src.watermark.encoding import (
    bytes_to_bits,
    bits_to_bytes,
    encode_text,
    decode_text,
    repeat_bits,
    majority_vote,
)

from src.watermark.metrics import (
    bit_accuracy,
    image_metrics,
)


def test_dct_round_trip():
    block = (
        np.random.default_rng(42).random(
            (BLOCK_SIZE, BLOCK_SIZE)
        ) * 255
    )

    reconstructed = idct2(dct2(block))

    assert np.allclose(
        block,
        reconstructed,
        atol=1e-5,
    )


@pytest.mark.parametrize("bit", [0, 1])
def test_embed_extract_bit(bit):
    block = (
        np.random.default_rng(42 + bit).random(
            (BLOCK_SIZE, BLOCK_SIZE)
        ) * 255
    )

    watermarked = embed_bit(
        block,
        bit,
        strength=16,
    )

    assert extract_bit(watermarked) == bit


def test_invalid_bit():
    block = np.zeros((BLOCK_SIZE, BLOCK_SIZE))

    with pytest.raises(ValueError):
        embed_bit(block, 2)


def test_text_round_trip():
    text = "AIWD-001"

    bits = encode_text(text)

    assert decode_text(bits) == text


def test_bytes_round_trip():
    data = b"AIWD"

    bits = bytes_to_bits(data)

    assert bits_to_bytes(bits) == data


def test_majority_vote():
    original = [1, 0, 1]

    repeated = repeat_bits(original, 5)

    corrupted = repeated.copy()

    corrupted[0] = 0
    corrupted[1] = 0

    corrupted[5] = 1
    corrupted[6] = 1

    corrupted[10] = 0
    corrupted[11] = 0

    assert majority_vote(corrupted, 5) == original


def test_bit_accuracy():
    assert bit_accuracy(
        [1, 0, 1, 1],
        [1, 0, 1, 1],
    ) == 1.0

    assert bit_accuracy(
        [1, 0, 1, 1],
        [1, 1, 1, 0],
    ) == 0.5


def test_image_metrics():
    image = np.zeros(
        (32, 32, 3),
        dtype=np.uint8,
    )

    metrics = image_metrics(image, image)

    assert metrics["ssim"] == pytest.approx(1.0)
    assert metrics["mae"] == pytest.approx(0.0)
