import pytest

from watermark.ecc import encode_ecc, decode_ecc


def test_ecc_round_trip():
    payload = b"AIWD-001"

    encoded = encode_ecc(
        payload,
        parity_symbols=16,
    )

    assert len(encoded) == len(payload) + 16

    assert decode_ecc(
        encoded,
        parity_symbols=16,
    ) == payload


def test_ecc_corrects_errors():
    payload = b"AIWD-001"

    encoded = encode_ecc(
        payload,
        parity_symbols=16,
    )

    corrupted = bytearray(encoded)

    corrupted[0] ^= 0xFF
    corrupted[5] ^= 0xFF
    corrupted[10] ^= 0xFF

    assert decode_ecc(
        bytes(corrupted),
        parity_symbols=16,
    ) == payload


def test_ecc_rejects_empty_data():
    with pytest.raises(ValueError):
        encode_ecc(
            b"",
            parity_symbols=16,
        )

    with pytest.raises(ValueError):
        decode_ecc(
            b"",
            parity_symbols=16,
        )


def test_ecc_rejects_invalid_parity():
    with pytest.raises(ValueError):
        encode_ecc(
            b"AIWD",
            parity_symbols=0,
        )

    with pytest.raises(ValueError):
        decode_ecc(
            b"AIWD",
            parity_symbols=0,
        )
