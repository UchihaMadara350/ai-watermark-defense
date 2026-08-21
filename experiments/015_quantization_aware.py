from pathlib import Path
import io
import sys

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

# Multiplier of the local JPEG quantization step.
ALPHA_VALUES = [1.0, 1.5, 2.0, 2.5, 3.0]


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

    jpeg = Image.open(buffer)

    return np.asarray(
        jpeg.quantization[0],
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


def embed_payload(image, bits, alpha, table):
    result = image.astype(np.float32).copy()
    channel = result[:, :, 0]

    # Use the quantization values of the
    # coefficients themselves.
    qa = table[COEF_A]
    qb = table[COEF_B]

    strength = alpha * max(
        qa,
        qb,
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
            positions.append((y, x))

    for index, (y, x) in enumerate(positions):

        bit = bits[
            index % len(bits)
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


def extract_bits(image, count):
    channel = image[:, :, 0]

    bits = []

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
                return bits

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
            np.asarray(expected[:count])
            == np.asarray(actual[:count])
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

    qualities = [90, 70, 50, 30]

    print()
    print("=" * 105)
    print("QUANTIZATION-AWARE DCT WATERMARK")
    print("=" * 105)
    print()
    print(
        "Payload :",
        PAYLOAD,
    )
    print(
        "Pair    :",
        COEF_A,
        "<->",
        COEF_B,
    )
    print()

    print(
        f"{'Alpha':<10}"
        f"{'JPEG90':<12}"
        f"{'JPEG70':<12}"
        f"{'JPEG50':<12}"
        f"{'JPEG30':<12}"
        f"{'PSNR':<12}"
        f"{'SSIM':<12}"
    )

    print("-" * 105)

    table = jpeg_quantization_table(
        50
    )

    for index, alpha in enumerate(
        ALPHA_VALUES,
        1,
    ):

        width = 30
        filled = int(
            width * index / len(ALPHA_VALUES)
        )

        sys.stdout.write(
            "\rTesting: "
            + "█" * filled
            + "░" * (width - filled)
            + f" {index}/{len(ALPHA_VALUES)}"
        )

        sys.stdout.flush()

        watermarked = embed_payload(
            original,
            bits,
            alpha,
            table,
        )

        scores = {}

        for quality in qualities:

            attacked = jpeg(
                watermarked,
                quality,
            )

            recovered = extract_bits(
                attacked,
                len(bits),
            )

            scores[quality] = accuracy(
                bits,
                recovered,
            )

        metrics = image_metrics(
            original,
            watermarked,
        )

        print(
            f"\r"
            f"{alpha:<10.1f}"
            f"{scores[90]:<12.3f}"
            f"{scores[70]:<12.3f}"
            f"{scores[50]:<12.3f}"
            f"{scores[30]:<12.3f}"
            f"{metrics['psnr']:<12.2f}"
            f"{metrics['ssim']:<12.4f}"
        )

    print()
    print("-" * 105)
    print()
    print(
        "Higher recovery = stronger watermark."
    )
    print(
        "Higher PSNR/SSIM = better visual quality."
    )
    print("=" * 105)


if __name__ == "__main__":
    main()
