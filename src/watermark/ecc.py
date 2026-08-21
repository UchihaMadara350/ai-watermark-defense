from __future__ import annotations

from reedsolo import RSCodec, ReedSolomonError


def encode_ecc(
    data: bytes,
    parity_symbols: int,
) -> bytes:
    """Add Reed-Solomon error-correction symbols to data."""

    if parity_symbols < 1:
        raise ValueError(
            "parity_symbols must be at least 1."
        )

    if not data:
        raise ValueError(
            "data must not be empty."
        )

    codec = RSCodec(parity_symbols)

    return bytes(
        codec.encode(data)
    )


def decode_ecc(
    data: bytes,
    parity_symbols: int,
) -> bytes:
    """Decode and correct Reed-Solomon protected data."""

    if parity_symbols < 1:
        raise ValueError(
            "parity_symbols must be at least 1."
        )

    if not data:
        raise ValueError(
            "data must not be empty."
        )

    codec = RSCodec(parity_symbols)

    try:
        decoded = codec.decode(data)

    except ReedSolomonError as exc:
        raise ValueError(
            "Reed-Solomon decoding failed."
        ) from exc

    if isinstance(decoded, tuple):
        return bytes(decoded[0])

    return bytes(decoded)
