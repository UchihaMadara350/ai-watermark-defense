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


def recover_repeated_bits(
    bits: list[int],
    payload_bit_count: int,
) -> list[int]:
    """
    Recover payload bits from repeated observations.

    The embedding pipeline distributes each payload bit across the
    available embedding blocks in cyclic order. This function groups
    those observations and performs majority voting.
    """

    if payload_bit_count <= 0:
        raise ValueError(
            "payload_bit_count must be positive."
        )

    if not bits:
        raise ValueError(
            "bits must not be empty."
        )

    if any(bit not in (0, 1) for bit in bits):
        raise ValueError(
            "bits must contain only 0 or 1."
        )

    if len(bits) < payload_bit_count:
        raise ValueError(
            "Not enough observations for the payload."
        )

    recovered: list[int] = []

    for index in range(payload_bit_count):
        observations = bits[
            index::payload_bit_count
        ]

        recovered.append(
            int(
                sum(observations)
                >= len(observations) / 2
            )
        )

    return recovered
