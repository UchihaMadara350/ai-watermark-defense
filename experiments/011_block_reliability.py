from pathlib import Path
import io

import numpy as np
from PIL import Image

from watermark.dct import dct2, idct2


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "output"

BLOCK = 8
COEF_A = (2, 5)
COEF_B = (3, 1)
STRENGTH = 16.0


def embed_bit(block, bit):
    c = dct2(block)

    a = c[COEF_A]
    b = c[COEF_B]

    if bit == 1 and a <= b + STRENGTH:
        delta = (b + STRENGTH - a) / 2
        c[COEF_A] += delta
        c[COEF_B] -= delta

    elif bit == 0 and b <= a + STRENGTH:
        delta = (a + STRENGTH - b) / 2
        c[COEF_B] += delta
        c[COEF_A] -= delta

    return np.clip(idct2(c), 0, 255)


def extract_bit(block):
    c = dct2(block)
    return int(c[COEF_A] > c[COEF_B])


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


def main():
    original = np.asarray(
        Image.open(
            OUTPUT_DIR / "original.png"
        ).convert("RGB"),
        dtype=np.uint8,
    )

    channel = original[:, :, 0].astype(np.float32)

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

    watermarked = original.astype(np.float32).copy()
    wm_channel = watermarked[:, :, 0]

    for index, (y, x) in enumerate(positions):
        bit = index % 2

        block = wm_channel[
            y:y + BLOCK,
            x:x + BLOCK,
        ]

        wm_channel[
            y:y + BLOCK,
            x:x + BLOCK,
        ] = embed_bit(
            block,
            bit,
        )

    watermarked = np.clip(
        watermarked,
        0,
        255,
    ).astype(np.uint8)

    attacks = {
        quality: jpeg(
            watermarked,
            quality,
        )
        for quality in [90, 70, 50, 30]
    }

    scores = []

    for index, (y, x) in enumerate(positions):
        expected = index % 2

        errors = []

        for quality, attacked in attacks.items():
            block = attacked[
                y:y + BLOCK,
                x:x + BLOCK,
                0,
            ]

            actual = extract_bit(block)

            errors.append(
                int(actual != expected)
            )

        scores.append(
            (
                sum(errors) / len(errors),
                y,
                x,
                errors,
            )
        )

    scores.sort()

    print()
    print("=" * 100)
    print("BLOCK RELIABILITY ANALYSIS")
    print("=" * 100)

    print(
        f"Total blocks: {len(scores)}"
    )

    print()
    print("MOST RELIABLE BLOCKS")
    print("-" * 100)

    for error_rate, y, x, errors in scores[:20]:
        print(
            f"({y:4},{x:4}) "
            f"error={error_rate:.2f} "
            f"JPEG90/70/50/30={errors}"
        )

    print()
    print("MOST FRAGILE BLOCKS")
    print("-" * 100)

    for error_rate, y, x, errors in scores[-20:][::-1]:
        print(
            f"({y:4},{x:4}) "
            f"error={error_rate:.2f} "
            f"JPEG90/70/50/30={errors}"
        )

    print()
    print("RELIABILITY DISTRIBUTION")
    print("-" * 100)

    rates = np.asarray(
        [score[0] for score in scores]
    )

    for threshold in [0.0, 0.25, 0.50, 0.75, 1.0]:
        print(
            f"Blocks with error <= {threshold:.2f}: "
            f"{np.sum(rates <= threshold)} "
            f"({np.mean(rates <= threshold) * 100:.2f}%)"
        )

    print()
    print("=" * 100)


if __name__ == "__main__":
    main()
