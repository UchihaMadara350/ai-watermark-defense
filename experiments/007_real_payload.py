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
COEF_A = (2, 5)
COEF_B = (3, 1)
STRENGTH = 16.0
PAYLOAD = "AIWD-001"


def embed_bit(block, bit):
    c = dct2(block)

    a = c[COEF_A]
    b = c[COEF_B]

    if bit == 1:
        if a <= b + STRENGTH:
            delta = (b + STRENGTH - a) / 2
            c[COEF_A] += delta
            c[COEF_B] -= delta
    else:
        if b <= a + STRENGTH:
            delta = (a + STRENGTH - b) / 2
            c[COEF_B] += delta
            c[COEF_A] -= delta

    return np.clip(idct2(c), 0, 255)


def extract_bit(block):
    c = dct2(block)
    return int(c[COEF_A] > c[COEF_B])


def embed_payload(image, bits):
    result = image.astype(np.float32).copy()
    channel = result[:, :, 0]

    positions = []

    for y in range(0, channel.shape[0] - BLOCK + 1, BLOCK):
        for x in range(0, channel.shape[1] - BLOCK + 1, BLOCK):
            positions.append((y, x))

    # Repeat the payload across the available blocks.
    for index, (y, x) in enumerate(positions):
        bit = bits[index % len(bits)]

        block = channel[
            y:y + BLOCK,
            x:x + BLOCK,
        ]

        channel[
            y:y + BLOCK,
            x:x + BLOCK,
        ] = embed_bit(block, bit)

    return np.clip(result, 0, 255).astype(np.uint8)


def extract_payload(image, bit_count):
    channel = image[:, :, 0]

    bits = []

    for y in range(0, channel.shape[0] - BLOCK + 1, BLOCK):
        for x in range(0, channel.shape[1] - BLOCK + 1, BLOCK):
            block = channel[
                y:y + BLOCK,
                x:x + BLOCK,
            ]

            bits.append(extract_bit(block))

            if len(bits) >= bit_count:
                return bits

    return bits


def majority_payload(bits, payload_length):
    groups = []

    for start in range(0, len(bits), payload_length):
        group = bits[start:start + payload_length]

        if len(group) == payload_length:
            groups.append(group)

    if not groups:
        return bits[:payload_length]

    result = []

    for index in range(payload_length):
        votes = sum(
            group[index]
            for group in groups
        )

        result.append(
            int(votes >= len(groups) / 2)
        )

    return result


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


def resize(image):
    h, w = image.shape[:2]

    small = Image.fromarray(image).resize(
        (int(w * 0.75), int(h * 0.75)),
        Image.Resampling.LANCZOS,
    )

    restored = small.resize(
        (w, h),
        Image.Resampling.LANCZOS,
    )

    return np.asarray(
        restored.convert("RGB"),
        dtype=np.uint8,
    )


def noise(image):
    rng = np.random.default_rng(42)

    attacked = (
        image.astype(np.float32)
        + rng.normal(0, 2, image.shape)
    )

    return np.clip(
        attacked,
        0,
        255,
    ).astype(np.uint8)


def accuracy(expected, actual):
    count = min(len(expected), len(actual))

    if count == 0:
        return 0.0

    return float(
        np.mean(
            np.asarray(expected[:count])
            == np.asarray(actual[:count])
        )
    )


def false_positive_rate(expected, actual):
    expected = np.asarray(expected)
    actual = np.asarray(actual)

    zeros = expected == 0

    if not np.any(zeros):
        return 0.0

    return float(
        np.mean(actual[zeros] == 1)
    )


def false_negative_rate(expected, actual):
    expected = np.asarray(expected)
    actual = np.asarray(actual)

    ones = expected == 1

    if not np.any(ones):
        return 0.0

    return float(
        np.mean(actual[ones] == 0)
    )


def main():
    original = np.asarray(
        Image.open(
            OUTPUT_DIR / "original.png"
        ).convert("RGB"),
        dtype=np.uint8,
    )

    expected = encode_text(PAYLOAD)

    watermarked = embed_payload(
        original,
        expected,
    )

    attacks = {
        "clean": watermarked,
        "jpeg90": jpeg(watermarked, 90),
        "jpeg70": jpeg(watermarked, 70),
        "jpeg50": jpeg(watermarked, 50),
        "jpeg30": jpeg(watermarked, 30),
        "resize75": resize(watermarked),
        "noise2": noise(watermarked),
    }

    print()
    print("=" * 110)
    print("REAL PAYLOAD WATERMARK BENCHMARK")
    print("=" * 110)

    print("Payload :", PAYLOAD)
    print("Bits    :", len(expected))
    print("Pair    :", COEF_A, "<->", COEF_B)
    print("Strength:", STRENGTH)
    print()

    print(
        f"{'Attack':<12}"
        f"{'Raw Acc.':<12}"
        f"{'Majority':<12}"
        f"{'FPR':<12}"
        f"{'FNR':<12}"
        f"{'PSNR':<12}"
        f"{'SSIM':<12}"
    )

    print("-" * 110)

    for name, attacked in attacks.items():
        raw_bits = extract_payload(
            attacked,
            len(expected),
        )

        raw_accuracy = accuracy(
            expected,
            raw_bits,
        )

        majority_bits = majority_payload(
            extract_payload(
                attacked,
                len(expected) * 10,
            ),
            len(expected),
        )

        majority_accuracy = accuracy(
            expected,
            majority_bits,
        )

        fpr = false_positive_rate(
            expected,
            majority_bits,
        )

        fnr = false_negative_rate(
            expected,
            majority_bits,
        )

        quality = image_metrics(
            original,
            attacked,
        )

        print(
            f"{name:<12}"
            f"{raw_accuracy:<12.3f}"
            f"{majority_accuracy:<12.3f}"
            f"{fpr:<12.3f}"
            f"{fnr:<12.3f}"
            f"{quality['psnr']:<12.2f}"
            f"{quality['ssim']:<12.4f}"
        )

    print("-" * 110)
    print("Expected payload:", PAYLOAD)


if __name__ == "__main__":
    main()
