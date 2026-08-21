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


def test_block(image, y, x, bit):
    result = image.astype(np.float32).copy()

    channel = result[:, :, 0]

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
    )

    result = np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)

    results = {}

    for quality in [90, 70, 50, 30]:

        attacked = jpeg(
            result,
            quality,
        )

        attacked_block = attacked[
            y:y + BLOCK,
            x:x + BLOCK,
            0,
        ]

        results[quality] = int(
            extract_bit(attacked_block)
            == bit
        )

    return results


def main():
    original = np.asarray(
        Image.open(
            OUTPUT_DIR / "original.png"
        ).convert("RGB"),
        dtype=np.uint8,
    )

    channel = original[:, :, 0]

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

    print()
    print("=" * 100)
    print("TWO-SIDED BLOCK RELIABILITY")
    print("=" * 100)
    print()
    print(
        f"Testing {len(positions)} blocks × 2 bits × 4 JPEG qualities"
    )
    print()

    categories = {
        "both": [],
        "zero_only": [],
        "one_only": [],
        "neither": [],
    }

    for y, x in positions:

        zero = test_block(
            original,
            y,
            x,
            0,
        )

        one = test_block(
            original,
            y,
            x,
            1,
        )

        zero_ok = all(
            zero[q] for q in [90, 70, 50, 30]
        )

        one_ok = all(
            one[q] for q in [90, 70, 50, 30]
        )

        if zero_ok and one_ok:
            categories["both"].append(
                (y, x, zero, one)
            )

        elif zero_ok:
            categories["zero_only"].append(
                (y, x, zero, one)
            )

        elif one_ok:
            categories["one_only"].append(
                (y, x, zero, one)
            )

        else:
            categories["neither"].append(
                (y, x, zero, one)
            )

    total = len(positions)

    print("=" * 100)
    print("RESULT")
    print("=" * 100)

    for name, blocks in categories.items():

        percentage = (
            len(blocks) / total * 100
        )

        print(
            f"{name:<12}"
            f"{len(blocks):>7}"
            f" ({percentage:6.2f}%)"
        )

    print()
    print("TRUE TWO-SIDED ROBUST BLOCKS")
    print("-" * 100)

    for y, x, zero, one in categories["both"][:30]:

        print(
            f"({y:4},{x:4}) "
            f"0={zero} "
            f"1={one}"
        )

    print()
    print("=" * 100)


if __name__ == "__main__":
    main()
