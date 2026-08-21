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
REPETITIONS = [1, 3, 5, 10, 20]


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


def embed_payload(image, bits, repetitions):
    result = image.astype(np.float32).copy()
    channel = result[:, :, 0]

    repeated = []

    for bit in bits:
        repeated.extend([bit] * repetitions)

    index = 0

    for y in range(0, channel.shape[0] - BLOCK + 1, BLOCK):
        for x in range(0, channel.shape[1] - BLOCK + 1, BLOCK):

            bit = repeated[index % len(repeated)]

            block = channel[
                y:y + BLOCK,
                x:x + BLOCK,
            ]

            channel[
                y:y + BLOCK,
                x:x + BLOCK,
            ] = embed_bit(block, bit)

            index += 1

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


def extract_bits(image, count):
    channel = image[:, :, 0]

    bits = []

    for y in range(0, channel.shape[0] - BLOCK + 1, BLOCK):
        for x in range(0, channel.shape[1] - BLOCK + 1, BLOCK):

            block = channel[
                y:y + BLOCK,
                x:x + BLOCK,
            ]

            bits.append(extract_bit(block))

            if len(bits) >= count:
                return bits

    return bits


def majority_vote(bits, repetitions):
    result = []

    for start in range(
        0,
        len(bits),
        repetitions,
    ):
        group = bits[
            start:start + repetitions
        ]

        if len(group) != repetitions:
            break

        result.append(
            int(
                sum(group)
                >= repetitions / 2
            )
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

    expected = encode_text(PAYLOAD)

    print()
    print("=" * 100)
    print("REDUNDANCY SWEEP")
    print("=" * 100)

    print(
        f"{'Rep.':<8}"
        f"{'JPEG90':<12}"
        f"{'JPEG70':<12}"
        f"{'JPEG50':<12}"
        f"{'JPEG30':<12}"
        f"{'PSNR':<12}"
        f"{'SSIM':<12}"
    )

    print("-" * 100)

    for repetitions in REPETITIONS:

        watermarked = embed_payload(
            original,
            expected,
            repetitions,
        )

        attacks = {
            "jpeg90": jpeg(
                watermarked,
                90,
            ),
            "jpeg70": jpeg(
                watermarked,
                70,
            ),
            "jpeg50": jpeg(
                watermarked,
                50,
            ),
            "jpeg30": jpeg(
                watermarked,
                30,
            ),
        }

        scores = {}

        for name, attacked in attacks.items():

            raw = extract_bits(
                attacked,
                len(expected) * repetitions,
            )

            recovered = majority_vote(
                raw,
                repetitions,
            )

            scores[name] = accuracy(
                expected,
                recovered,
            )

        quality = image_metrics(
            original,
            watermarked,
        )

        print(
            f"{repetitions:<8}"
            f"{scores['jpeg90']:<12.3f}"
            f"{scores['jpeg70']:<12.3f}"
            f"{scores['jpeg50']:<12.3f}"
            f"{scores['jpeg30']:<12.3f}"
            f"{quality['psnr']:<12.2f}"
            f"{quality['ssim']:<12.4f}"
        )


if __name__ == "__main__":
    main()
