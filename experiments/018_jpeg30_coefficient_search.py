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

ALPHA = 2.10
DENSITY = 0.125

# Promising pairs from our previous coefficient search.
PAIRS = [
    ((2, 5), (3, 1)),
    ((1, 3), (2, 1)),
    ((1, 1), (1, 2)),
    ((1, 1), (3, 2)),
    ((4, 3), (1, 1)),
    ((1, 1), (2, 2)),
    ((1, 3), (1, 1)),
    ((2, 1), (2, 2)),
    ((3, 1), (1, 2)),
    ((2, 2), (1, 2)),
    ((2, 5), (2, 1)),
    ((4, 4), (1, 2)),
    ((5, 2), (1, 2)),
    ((3, 2), (1, 2)),
    ((1, 5), (1, 1)),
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


def embed_bit(block, bit, coef_a, coef_b, strength):
    c = dct2(block)

    a = c[coef_a]
    b = c[coef_b]

    if bit == 1:
        target = b + strength

        if a < target:
            delta = (target - a) / 2
            c[coef_a] += delta
            c[coef_b] -= delta

    else:
        target = a + strength

        if b < target:
            delta = (target - b) / 2
            c[coef_b] += delta
            c[coef_a] -= delta

    return np.clip(
        idct2(c),
        0,
        255,
    )


def selected_positions(shape):
    positions = []

    for y in range(
        0,
        shape[0] - BLOCK + 1,
        BLOCK,
    ):
        for x in range(
            0,
            shape[1] - BLOCK + 1,
            BLOCK,
        ):
            positions.append((y, x))

    rng = np.random.default_rng(42)

    count = max(
        1,
        int(len(positions) * DENSITY),
    )

    indices = rng.choice(
        len(positions),
        size=count,
        replace=False,
    )

    return [
        positions[i]
        for i in sorted(indices)
    ]


def embed_payload(
    image,
    bits,
    coef_a,
    coef_b,
    table,
):
    result = image.astype(
        np.float32
    ).copy()

    channel = result[:, :, 0]

    strength = ALPHA * max(
        table[coef_a],
        table[coef_b],
    )

    positions = selected_positions(
        channel.shape
    )

    for i, (y, x) in enumerate(
        positions
    ):

        bit = bits[
            i % len(bits)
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
            coef_a,
            coef_b,
            strength,
        )

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


def extract_bits(
    image,
    count,
    coef_a,
    coef_b,
):
    channel = image[:, :, 0]

    positions = selected_positions(
        channel.shape
    )

    bits = []

    for y, x in positions:

        block = channel[
            y:y + BLOCK,
            x:x + BLOCK,
        ]

        c = dct2(block)

        bits.append(
            int(
                c[coef_a]
                > c[coef_b]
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
            np.asarray(expected[:count])
            ==
            np.asarray(actual[:count])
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
    print("=" * 110)
    print("SPARSE JPEG30 COEFFICIENT SEARCH")
    print("=" * 110)
    print()
    print(
        "Density:",
        f"{DENSITY * 100:.1f}%",
    )
    print(
        "Alpha:",
        ALPHA,
    )
    print()

    print(
        f"{'Pair':<22}"
        f"{'JPEG90':<10}"
        f"{'JPEG70':<10}"
        f"{'JPEG50':<10}"
        f"{'JPEG30':<10}"
        f"{'PSNR':<10}"
        f"{'SSIM':<10}"
        f"{'Score':<10}"
    )

    print("-" * 110)

    results = []

    for index, (coef_a, coef_b) in enumerate(
        PAIRS,
        1,
    ):

        watermarked = embed_payload(
            original,
            bits,
            coef_a,
            coef_b,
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

            recovered = extract_bits(
                attacked,
                len(bits),
                coef_a,
                coef_b,
            )

            scores[quality] = accuracy(
                bits,
                recovered,
            )

        metrics = image_metrics(
            original,
            watermarked,
        )

        score = (
            scores[30] * 0.50
            + scores[50] * 0.25
            + scores[70] * 0.10
            + scores[90] * 0.05
            + min(
                metrics["psnr"] / 50.0,
                1.0,
            ) * 0.10
        )

        results.append(
            (
                score,
                coef_a,
                coef_b,
                scores,
                metrics,
            )
        )

        print(
            f"{str((coef_a, coef_b)):<22}"
            f"{scores[90]:<10.3f}"
            f"{scores[70]:<10.3f}"
            f"{scores[50]:<10.3f}"
            f"{scores[30]:<10.3f}"
            f"{metrics['psnr']:<10.2f}"
            f"{metrics['ssim']:<10.4f}"
            f"{score:<10.3f}"
        )

    results.sort(
        key=lambda x: x[0],
        reverse=True,
    )

    best = results[0]

    print()
    print("=" * 110)
    print("BEST CURRENT PAIR")
    print("=" * 110)

    print(
        "Pair   :",
        best[1],
        "<->",
        best[2],
    )

    print(
        "JPEG90 :",
        f"{best[3][90]:.4f}",
    )

    print(
        "JPEG70 :",
        f"{best[3][70]:.4f}",
    )

    print(
        "JPEG50 :",
        f"{best[3][50]:.4f}",
    )

    print(
        "JPEG30 :",
        f"{best[3][30]:.4f}",
    )

    print(
        "PSNR   :",
        f"{best[4]['psnr']:.2f}",
    )

    print(
        "SSIM   :",
        f"{best[4]['ssim']:.4f}",
    )

    print(
        "Score  :",
        f"{best[0]:.4f}",
    )

    print("=" * 110)


if __name__ == "__main__":
    main()
