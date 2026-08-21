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

ALPHAS = [
    2.00,
    2.05,
    2.10,
    2.15,
    2.20,
    2.25,
    2.30,
    2.35,
    2.40,
    2.45,
    2.50,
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


def embed_payload(image, bits, alpha, table):
    result = image.astype(np.float32).copy()
    channel = result[:, :, 0]

    strength = alpha * max(
        table[COEF_A],
        table[COEF_B],
    )

    for index, y in enumerate(
        range(0, channel.shape[0] - BLOCK + 1, BLOCK)
    ):
        for x in range(
            0,
            channel.shape[1] - BLOCK + 1,
            BLOCK,
        ):
            bit = bits[
                (index * (channel.shape[1] // BLOCK) + x // BLOCK)
                % len(bits)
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
                int(c[COEF_A] > c[COEF_B])
            )

            if len(bits) >= count:
                return bits

    return bits


def accuracy(expected, actual):
    return float(
        np.mean(
            np.asarray(expected)
            == np.asarray(actual[:len(expected)])
        )
    )


def main():

    original = np.asarray(
        Image.open(
            OUTPUT_DIR / "original.png"
        ).convert("RGB"),
        dtype=np.uint8,
    )

    bits = encode_text(PAYLOAD)

    table = jpeg_quantization_table(50)

    print()
    print("=" * 110)
    print("QUANTIZATION-AWARE PARAMETER OPTIMIZATION")
    print("=" * 110)
    print()

    print(
        f"{'Alpha':<10}"
        f"{'JPEG90':<10}"
        f"{'JPEG70':<10}"
        f"{'JPEG50':<10}"
        f"{'JPEG30':<10}"
        f"{'PSNR':<10}"
        f"{'SSIM':<10}"
        f"{'Score':<10}"
    )

    print("-" * 110)

    for alpha in ALPHAS:

        watermarked = embed_payload(
            original,
            bits,
            alpha,
            table,
        )

        scores = {}

        for quality in [90, 70, 50, 30]:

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

        # Favor JPEG50 heavily while preserving visual quality.
        score = (
            scores[50] * 0.50
            + scores[70] * 0.20
            + scores[90] * 0.10
            + scores[30] * 0.05
            + min(metrics["psnr"] / 50.0, 1.0) * 0.15
        )

        print(
            f"{alpha:<10.2f}"
            f"{scores[90]:<10.3f}"
            f"{scores[70]:<10.3f}"
            f"{scores[50]:<10.3f}"
            f"{scores[30]:<10.3f}"
            f"{metrics['psnr']:<10.2f}"
            f"{metrics['ssim']:<10.4f}"
            f"{score:<10.3f}"
        )

    print()
    print("=" * 110)
    print("Optimization target:")
    print("  Strong JPEG50 recovery + maximum visual quality")
    print("=" * 110)


if __name__ == "__main__":
    main()
