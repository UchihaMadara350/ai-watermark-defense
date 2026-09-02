from __future__ import annotations

import uuid


VERSION = 1
GENERATION_ID_SIZE = 16
PAYLOAD_SIZE = 1 + GENERATION_ID_SIZE


def create_payload(generation_id: str) -> bytes:
    """
    Create the binary TRYONN watermark payload.

    Format:
        1 byte  : payload version
        16 bytes: UUID generation identifier
    """
    try:
        identifier = uuid.UUID(generation_id)
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValueError(
            "generation_id must be a valid UUID string."
        ) from exc

    return bytes([VERSION]) + identifier.bytes


def parse_payload(payload: bytes) -> str:
    """Extract the generation UUID from a TRYONN payload."""
    if not isinstance(payload, bytes):
        raise TypeError("payload must be bytes.")

    if len(payload) != PAYLOAD_SIZE:
        raise ValueError(
            f"payload must contain exactly {PAYLOAD_SIZE} bytes."
        )

    version = payload[0]

    if version != VERSION:
        raise ValueError(
            f"Unsupported TRYONN payload version: {version}."
        )

    return str(uuid.UUID(bytes=payload[1:]))


def payload_size() -> int:
    """Return the fixed TRYONN payload size in bytes."""
    return PAYLOAD_SIZE
