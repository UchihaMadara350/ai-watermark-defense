import pytest

from watermark.payload import encode_payload, decode_payload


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
