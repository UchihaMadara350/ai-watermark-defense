from pathlib import Path
import io

import numpy as np
from PIL import Image

from watermark.dct import dct2, idct2
from watermark.encoding import encode_text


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

    return int(
        c[COEF_A] > c[COEF_B]
    )


def embed_payload(image, bits):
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

    extracted_positions = []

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
        )

        extracted_positions.append(
            (y, x, bit)
        )

    return (
        np.clip(
            result,
            0,
            255,
        ).astype(np.uint8),
        extracted_positions,
    )


def extract(image, positions):
    channel = image[:, :, 0]

    results = []

    for y, x, expected in positions:

        block = channel[
            y:y + BLOCK,
            x:x + BLOCK,
        ]

        actual = extract_bit(block)

        results.append(
            (
                expected,
                actual,
                y,
                x,
            )
        )

    return results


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


def analyze(results):
    errors = [
        r for r in results
        if r[0] != r[1]
    ]

    zero_to_one = [
        r for r in errors
        if r[0] == 0 and r[1] == 1
    ]

    one_to_zero = [
        r for r in errors
        if r[0] == 1 and r[1] == 0
    ]

    total = len(results)

    accuracy = (
        1 - len(errors) / total
        if total
        else 0
    )

    return (
        total,
        len(errors),
        accuracy,
        len(zero_to_one),
        len(one_to_zero),
        errors,
    )


def main():

    original = np.asarray(
        Image.open(
            OUTPUT_DIR / "original.png"
        ).convert("RGB"),
        dtype=np.uint8,
    )

    payload_bits = encode_text(
        PAYLOAD
    )

    watermarked, positions = embed_payload(
        original,
        payload_bits,
    )

    print()
    print("=" * 100)
    print("JPEG ERROR-PATTERN ANALYSIS")
    print("=" * 100)
    print()
    print("Payload :", PAYLOAD)
    print("Bits    :", len(payload_bits))
    print("Pair    :", COEF_A, "<->", COEF_B)
    print("Strength:", STRENGTH)
    print()

    for quality in [90, 70, 50, 30]:

        attacked = jpeg(
            watermarked,
            quality,
        )

        results = extract(
            attacked,
            positions,
        )

        (
            total,
            errors,
            accuracy,
            zero_to_one,
            one_to_zero,
            error_list,
        ) = analyze(results)

        print(
            f"JPEG {quality}:"
        )

        print(
            f"  Total bits tested : {total}"
        )

        print(
            f"  Errors            : {errors}"
        )

        print(
            f"  Accuracy          : {accuracy:.4f}"
        )

        print(
            f"  0 -> 1 errors     : {zero_to_one}"
        )

        print(
            f"  1 -> 0 errors     : {one_to_zero}"
        )

        if error_list:

            print(
                "  First 20 error locations:"
            )

            for expected, actual, y, x in (
                error_list[:20]
            ):

                print(
                    f"    ({y:4},{x:4}) "
                    f"{expected} -> {actual}"
                )

        print()

    print("=" * 100)


if __name__ == "__main__":
    main()
