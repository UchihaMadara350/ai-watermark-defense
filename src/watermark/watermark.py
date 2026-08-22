from __future__ import annotations

import numpy as np

from watermark.config import EmbedConfig
from watermark.embedder import embed_bits
from watermark.extractor import extract_bits
from watermark.payload import (
    encode_payload,
    decode_payload,
    recover_repeated_bits,
)
from watermark.plan import EmbeddingPlan


def embed_payload(
    image: np.ndarray,
    payload: bytes,
    config: EmbedConfig | None = None,
    parity_symbols: int = 16,
) -> tuple[np.ndarray, EmbeddingPlan]:
    """
    ECC-protect a payload and embed it into an image.

    Returns the watermarked image together with the frozen
    embedding plan required for extraction.
    """

    if config is None:
        config = EmbedConfig()

    bits = encode_payload(
        payload,
        parity_symbols=parity_symbols,
    )

    watermarked, plan = embed_bits(
        image,
        bits,
        config=config,
        return_plan=True,
    )

    return watermarked, plan


def extract_payload(
    image: np.ndarray,
    payload_size: int,
    plan: EmbeddingPlan,
    parity_symbols: int = 16,
) -> bytes:
    """
    Extract and ECC-decode a payload using a frozen embedding plan.

    payload_size is the original payload size in bytes.
    """

    protected_size = payload_size + parity_symbols
    bit_count = protected_size * 8

    if bit_count > plan.capacity:
        raise ValueError(
            f"Protected payload requires {bit_count} bits, "
            f"but the plan has only {plan.capacity} "
            "embedding positions."
        )

    observations = extract_bits(
        image,
        plan.capacity,
        config=plan.config,
        plan=plan,
    )

    bits = recover_repeated_bits(
        observations,
        payload_bit_count=bit_count,
    )

    return decode_payload(
        bits,
        parity_symbols=parity_symbols,
    )
