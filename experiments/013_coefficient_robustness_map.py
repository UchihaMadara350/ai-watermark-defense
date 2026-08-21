from pathlib import Path
import io
import sys

import numpy as np
from PIL import Image

from watermark.dct import dct2, idct2


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "output"

BLOCK = 8
STRENGTH = 24.0

# Avoid DC coefficient (0,0).
COEFFICIENTS = [
    (r, c)
    for r in range(1, 6)
    for c in range(1, 6)
]


def embed_bit(block, bit, coef_a, coef_b):
    c = dct2(block)

    a = c[coef_a]
    b = c[coef_b]

    if bit == 1:
        required = b + STRENGTH

        if a < required:
            delta = (required - a) / 2
            c[coef_a] += delta
            c[coef_b] -= delta

    else:
        required = a + STRENGTH

        if b < required:
            delta = (required - b) / 2
            c[coef_b] += delta
            c[coef_a] -= delta

    return np.clip(
        idct2(c),
        0,
        255,
    )


def extract_bit(block, coef_a, coef_b):
    c = dct2(block)

    return int(
        c[coef_a] > c[coef_b]
    )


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


def test_pair(image, coef_a, coef_b):
    qualities = [90, 70, 50, 30]

    scores = {
        q: []
        for q in qualities
    }

    # Test multiple blocks so a single image region
    # doesn't determine the result.
    positions = []

    channel = image[:, :, 0]

    for y in range(
        0,
        channel.shape[0] - BLOCK + 1,
        BLOCK * 8,
    ):
        for x in range(
            0,
            channel.shape[1] - BLOCK + 1,
            BLOCK * 8,
        ):
            positions.append((y, x))

    for bit in [0, 1]:

        test_image = image.astype(
            np.float32
        ).copy()

        test_channel = test_image[:, :, 0]

        for y, x in positions:

            block = test_channel[
                y:y + BLOCK,
                x:x + BLOCK,
            ]

            test_channel[
                y:y + BLOCK,
                x:x + BLOCK,
            ] = embed_bit(
                block,
                bit,
                coef_a,
                coef_b,
            )

        test_image = np.clip(
            test_image,
            0,
            255,
        ).astype(np.uint8)

        for quality in qualities:

            attacked = jpeg(
                test_image,
                quality,
            )

            correct = 0

            for y, x in positions:

                block = attacked[
                    y:y + BLOCK,
                    x:x + BLOCK,
                    0,
                ]

                recovered = extract_bit(
                    block,
                    coef_a,
                    coef_b,
                )

                correct += int(
                    recovered == bit
                )

            scores[quality].append(
                correct / len(positions)
            )

    # Both bit directions must work.
    two_sided = {
        quality: min(
            scores[quality]
        )
        for quality in qualities
    }

    # JPEG50 is the primary target.
    score = (
        two_sided[50] * 0.45
        + two_sided[70] * 0.25
        + two_sided[90] * 0.15
        + two_sided[30] * 0.15
    )

    return (
        two_sided,
        score,
    )


def progress(current, total):
    width = 32

    filled = int(
        width * current / total
    )

    bar = (
        "█" * filled
        + "░" * (width - filled)
    )

    sys.stdout.write(
        f"\rSearching coefficient pairs: "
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

    pairs = []

    for i, a in enumerate(COEFFICIENTS):
        for b in COEFFICIENTS:
            if a != b:
                pairs.append((a, b))

    results = []

    total = len(pairs)

    print()
    print("=" * 105)
    print("DCT COEFFICIENT ROBUSTNESS MAP")
    print("=" * 105)
    print()
    print(
        f"Testing {total} coefficient pairs"
    )
    print(
        f"Strength: {STRENGTH}"
    )
    print()

    for index, (a, b) in enumerate(
        pairs,
        1,
    ):

        progress(
            index - 1,
            total,
        )

        robustness, score = test_pair(
            original,
            a,
            b,
        )

        results.append(
            (
                score,
                a,
                b,
                robustness,
            )
        )

        progress(
            index,
            total,
        )

    print()
    print()

    results.sort(
        reverse=True,
        key=lambda item: item[0],
    )

    print("=" * 105)
    print("TOP COEFFICIENT PAIRS")
    print("=" * 105)

    print(
        f"{'Pair':<18}"
        f"{'JPEG90':<10}"
        f"{'JPEG70':<10}"
        f"{'JPEG50':<10}"
        f"{'JPEG30':<10}"
        f"{'Score':<10}"
    )

    print("-" * 105)

    for score, a, b, robustness in results[:25]:

        print(
            f"{str((a, b)):<18}"
            f"{robustness[90]:<10.3f}"
            f"{robustness[70]:<10.3f}"
            f"{robustness[50]:<10.3f}"
            f"{robustness[30]:<10.3f}"
            f"{score:<10.3f}"
        )

    best = results[0]

    print()
    print("=" * 105)
    print("BEST PAIR")
    print("=" * 105)

    print(
        "Pair    :",
        best[1],
        "<->",
        best[2],
    )

    print(
        "JPEG90  :",
        f"{best[3][90]:.4f}",
    )

    print(
        "JPEG70  :",
        f"{best[3][70]:.4f}",
    )

    print(
        "JPEG50  :",
        f"{best[3][50]:.4f}",
    )

    print(
        "JPEG30  :",
        f"{best[3][30]:.4f}",
    )

    print(
        "Score   :",
        f"{best[0]:.4f}",
    )

    print("=" * 105)


if __name__ == "__main__":
    main()
