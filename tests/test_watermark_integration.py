import io

import numpy as np
from PIL import Image

from watermark.config import EmbedConfig
from watermark.watermark import embed_payload, extract_payload


def jpeg_quantization_table(quality: int):
    image = Image.new(
        "RGB",
        (8, 8),
        (128, 128, 128),
    )

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=quality,
    )

    buffer.seek(0)

    table = np.asarray(
        Image.open(buffer).quantization[0],
        dtype=np.float32,
    ).reshape(8, 8)

    return tuple(
        tuple(float(value) for value in row)
        for row in table
    )


def test_payload_survives_jpeg30():
    image = np.asarray(
        Image.open(
            "data/output/original.png"
        ).convert("RGB"),
        dtype=np.uint8,
    )

    payload = b"AIWD-001"

    config = EmbedConfig(
        quantization_table=jpeg_quantization_table(50),
    )

    watermarked, plan = embed_payload(
        image,
        payload,
        config=config,
        parity_symbols=16,
    )

    buffer = io.BytesIO()

    Image.fromarray(watermarked).save(
        buffer,
        format="JPEG",
        quality=30,
    )

    buffer.seek(0)

    attacked = np.asarray(
        Image.open(buffer).convert("RGB"),
        dtype=np.uint8,
    )

    recovered = extract_payload(
        attacked,
        payload_size=len(payload),
        plan=plan,
        parity_symbols=16,
    )

    assert recovered == payload
