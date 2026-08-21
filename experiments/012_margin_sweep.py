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
COEF_A = (2, 5)
COEF_B = (3, 1)

PAYLOAD = "AIWD-001"
MARGINS = [8, 12, 16, 20, 24, 32]


def embed_bit(block, bit, margin):
    c = dct2(block)

    a = c[COEF_A]
    b = c[COEF_B]

    if bit == 1:
        required = b + margin

        if a < required:
            delta = (required - a) / 2
            c[COEF_A] += delta
            c[COEF_B] -= delta

    else:
        required = a + margin

        if b < required:
            delta = (required - b) / 2
            c[COEF_B] += delta
            c[COEF_A] -= delta

    return np.clip(
        idct2(c),
        0,
        255,
    )


def extract_bit(block):
    c = dct2(block)

    return int(
        c[COEF_A] > c[COEF_B]
    )


def embed_payload(image, bits, margin):
    result = image.astype(np.float32).copy()
    channel = result[:, :, 0]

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
            margin,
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

            bits.append(
                extract_bit(block)
            )

            if len(bits) >= count:
                return bits

    return bits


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


def progress(current, total):
    width = 30

    filled = int(
        width * current / total
    )

    bar = (
        "█" * filled
        + "░" * (width - filled)
    )

    sys.stdout.write(
        f"\rTesting margins: "
        f"[{bar}] "
        f"{current}/{total}"
    )

    sys.stdout.flush()


def main():

    original = np.asarray(
        Image.open(
            OUTPUT_DIR / "original.png"
        ).convert("RGB"),
        dtype=np.uint8,
    )

    expected = encode_text(
        PAYLOAD
    )

    print()
    print("=" * 105)
    print("MARGIN-BASED DCT WATERMARK SWEEP")
    print("=" * 105)
    print()
    print("Payload :", PAYLOAD)
    print("Pair    :", COEF_A, "<->", COEF_B)
    print()

    qualities = [90, 70, 50, 30]

    print(
        f"{'Margin':<10}"
        f"{'JPEG90':<12}"
        f"{'JPEG70':<12}"
        f"{'JPEG50':<12}"
        f"{'JPEG30':<12}"
        f"{'PSNR':<12}"
        f"{'SSIM':<12}"
    )

    print("-" * 105)

    total = len(MARGINS)

    for index, margin in enumerate(MARGINS, 1):

        progress(
            index - 1,
            total,
        )

        watermarked = embed_payload(
            original,
            expected,
            margin,
        )

        scores = {}

        for quality in qualities:

            attacked = jpeg(
                watermarked,
                quality,
            )

            extracted = extract_bits(
                attacked,
                len(expected),
            )

            scores[quality] = accuracy(
                expected,
                extracted,
            )

        quality_metrics = image_metrics(
            original,
            watermarked,
        )

        progress(
            index,
            total,
        )

        print(
            f"\r"
            f"{margin:<10}"
            f"{scores[90]:<12.3f}"
            f"{scores[70]:<12.3f}"
            f"{scores[50]:<12.3f}"
            f"{scores[30]:<12.3f}"
            f"{quality_metrics['psnr']:<12.2f}"
            f"{quality_metrics['ssim']:<12.4f}"
        )

    print()
    print("-" * 105)
    print()
    print("Higher accuracy = better watermark recovery.")
    print("Higher PSNR/SSIM = less visible image modification.")
    print("=" * 105)


if __name__ == "__main__":
    main()
