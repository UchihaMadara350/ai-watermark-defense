from __future__ import annotations

from watermark.ecc import decode_ecc, encode_ecc
from watermark.encoding import bytes_to_bits, bits_to_bytes


def encode_payload(
    data: bytes,
    parity_symbols: int = 16,
) -> list[int]:
    """Encode payload bytes with Reed-Solomon and convert to bits."""

    protected = encode_ecc(
        data,
        parity_symbols,
    )

    return bytes_to_bits(protected)


def decode_payload(
    bits: list[int],
    parity_symbols: int = 16,
) -> bytes:
    """Convert extracted bits to bytes and apply Reed-Solomon correction."""

    protected = bits_to_bytes(bits)

    return decode_ecc(
        protected,
        parity_symbols,
    )
