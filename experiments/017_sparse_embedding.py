from pathlib import Path
import io

import numpy as np
from PIL import Image

from watermark.dct import dct2, idct2
from watermark.encoding import encode_text
from watermark.metrics import image_metrics


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "output"

BLOCK = 8
PAYLOAD = "AIWD-001"

COEF_A = (2, 5)
COEF_B = (3, 1)

ALPHA = 2.10

DENSITIES = [
    1.00,
    0.75,
    0.50,
    0.25,
    0.125,
]


def jpeg_quantization_table(quality):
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

    return np.asarray(
        Image.open(buffer).quantization[0],
        dtype=np.float32,
    ).reshape(8, 8)


def jpeg(image, quality):
    buffer = io.BytesIO()

    Image.fromarray(image).save(
        buffer,
        format="JPEG",
        quality=quality,
    )

    buffer.seek(0)

    return np.asarray(
        Image.open(buffer).convert("RGB"),
        dtype=np.uint8,
    )


def embed_bit(block, bit, strength):
    c = dct2(block)

    a = c[COEF_A]
    b = c[COEF_B]

    if bit == 1:

        target = b + strength

        if a < target:
            delta = (target - a) / 2

            c[COEF_A] += delta
            c[COEF_B] -= delta

    else:

        target = a + strength

        if b < target:
            delta = (target - b) / 2

            c[COEF_B] += delta
            c[COEF_A] -= delta

    return np.clip(
        idct2(c),
        0,
        255,
    )


def embed_payload(
    image,
    bits,
    density,
    table,
):
    result = image.astype(
        np.float32
    ).copy()

    channel = result[:, :, 0]

    strength = ALPHA * max(
        table[COEF_A],
        table[COEF_B],
    )

    positions = []

    for y in range(
        0,
        channel.shape[0] - BLOCK + 1,
        BLOCK,
    ):
        for x in range(
            0,
            channel.shape[1] - BLOCK + 1,
            BLOCK,
        ):
            positions.append(
                (y, x)
            )

    # Deterministic selection.
    # This keeps experiments reproducible.
    rng = np.random.default_rng(42)

    selected_count = max(
        1,
        int(len(positions) * density),
    )

    selected_indices = rng.choice(
        len(positions),
        size=selected_count,
        replace=False,
    )

    selected_indices = sorted(
        selected_indices
    )

    for payload_index, position_index in enumerate(
        selected_indices
    ):

        y, x = positions[
            position_index
        ]

        bit = bits[
            payload_index % len(bits)
        ]

        block = channel[
            y:y + BLOCK,
            x:x + BLOCK,
        ]

        channel[
            y:y + BLOCK,
            x:x + BLOCK,
        ] = embed_bit(
            block,
            bit,
            strength,
        )

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


def extract_payload(
    image,
    count,
    density,
):
    channel = image[:, :, 0]

    positions = []

    for y in range(
        0,
        channel.shape[0] - BLOCK + 1,
        BLOCK,
    ):
        for x in range(
            0,
            channel.shape[1] - BLOCK + 1,
            BLOCK,
        ):
            positions.append(
                (y, x)
            )

    rng = np.random.default_rng(42)

    selected_count = max(
        1,
        int(len(positions) * density),
    )

    selected_indices = rng.choice(
        len(positions),
        size=selected_count,
        replace=False,
    )

    selected_indices = sorted(
        selected_indices
    )

    bits = []

    for position_index in selected_indices:

        y, x = positions[
            position_index
        ]

        block = channel[
            y:y + BLOCK,
            x:x + BLOCK,
        ]

        c = dct2(block)

        bits.append(
            int(
                c[COEF_A]
                > c[COEF_B]
            )
        )

        if len(bits) >= count:
            break

    return bits


def accuracy(expected, actual):
    count = min(
        len(expected),
        len(actual),
    )

    if count == 0:
        return 0.0

    return float(
        np.mean(
            np.asarray(
                expected[:count]
            )
            ==
            np.asarray(
                actual[:count]
            )
        )
    )


def main():

    original = np.asarray(
        Image.open(
            OUTPUT_DIR / "original.png"
        ).convert("RGB"),
        dtype=np.uint8,
    )

    bits = encode_text(
        PAYLOAD
    )

    table = jpeg_quantization_table(
        50
    )

    print()
    print("=" * 105)
    print("SPARSE QUANTIZATION-AWARE WATERMARK")
    print("=" * 105)
    print()
    print(
        "Payload :",
        PAYLOAD,
    )
    print(
        "Alpha   :",
        ALPHA,
    )
    print()

    print(
        f"{'Density':<12}"
        f"{'Blocks':<10}"
        f"{'JPEG90':<12}"
        f"{'JPEG70':<12}"
        f"{'JPEG50':<12}"
        f"{'JPEG30':<12}"
        f"{'PSNR':<12}"
        f"{'SSIM':<12}"
    )

    print("-" * 105)

    for density in DENSITIES:

        watermarked = embed_payload(
            original,
            bits,
            density,
            table,
        )

        scores = {}

        for quality in [
            90,
            70,
            50,
            30,
        ]:

            attacked = jpeg(
                watermarked,
                quality,
            )

            recovered = extract_payload(
                attacked,
                len(bits),
                density,
            )

            scores[quality] = accuracy(
                bits,
                recovered,
            )

        metrics = image_metrics(
            original,
            watermarked,
        )

        total_blocks = (
            (original.shape[0] // BLOCK)
            * (original.shape[1] // BLOCK)
        )

        used_blocks = max(
            1,
            int(
                total_blocks
                * density
            ),
        )

        print(
            f"{density:<12.3f}"
            f"{used_blocks:<10}"
            f"{scores[90]:<12.3f}"
            f"{scores[70]:<12.3f}"
            f"{scores[50]:<12.3f}"
            f"{scores[30]:<12.3f}"
            f"{metrics['psnr']:<12.2f}"
            f"{metrics['ssim']:<12.4f}"
        )

    print()
    print("=" * 105)


if __name__ == "__main__":
    main()
