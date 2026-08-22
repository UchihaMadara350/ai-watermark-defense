import pytest

from watermark.payload import (
    encode_payload,
    decode_payload,
    recover_repeated_bits,
)


def test_payload_round_trip():
    payload = b"AIWD-001"

    bits = encode_payload(
        payload,
        parity_symbols=16,
    )

    assert len(bits) == 192

    assert decode_payload(
        bits,
        parity_symbols=16,
    ) == payload


def test_payload_corrects_corrupted_bytes():
    payload = b"AIWD-001"

    bits = encode_payload(
        payload,
        parity_symbols=16,
    )

    corrupted = bits.copy()

    for byte_index in (0, 5, 10):
        start = byte_index * 8

        for index in range(8):
            corrupted[start + index] ^= 1

    assert decode_payload(
        corrupted,
        parity_symbols=16,
    ) == payload


def test_payload_rejects_invalid_bit_length():
    with pytest.raises(ValueError):
        decode_payload(
            [0, 1, 0],
            parity_symbols=16,
        )


def test_payload_rejects_empty_payload():
    with pytest.raises(ValueError):
        encode_payload(
            b"",
            parity_symbols=16,
        )


def test_recover_repeated_bits_uses_cyclic_layout():
    original = [1, 0, 1, 1]

    repeated = []

    for _ in range(5):
        repeated.extend(original)

    corrupted = repeated.copy()

    # Two errors in the observations of each payload bit.
    corrupted[0] = 0
    corrupted[4] = 0

    corrupted[1] = 1
    corrupted[5] = 1

    corrupted[2] = 0
    corrupted[6] = 0

    corrupted[3] = 0
    corrupted[7] = 0

    recovered = recover_repeated_bits(
        corrupted,
        payload_bit_count=len(original),
    )

    assert recovered == original
