from pathlib import Path
import io

import numpy as np
from PIL import Image

from watermark.dct import dct2, idct2
from watermark.encoding import encode_text
from watermark.metrics import image_metrics


ROOT = Path(__file__).resolve().parents[1]

BLOCK = 8
PAYLOAD = "AIWD-001"

COEF_A = (1, 5)
COEF_B = (1, 1)

ALPHA = 2.10
DENSITY = 0.125

IMAGE_PATH = (
    ROOT
    / "data"
    / "output"
    / "original.png"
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


def extract_bit(block):
    c = dct2(block)

    return int(
        c[COEF_A] > c[COEF_B]
    )


def block_variance(image, y, x):
    block = image[
        y:y + BLOCK,
        x:x + BLOCK,
    ]

    return float(
        np.var(block)
    )


def get_positions(image, mode):
    height, width = image.shape[:2]

    positions = []

    for y in range(
        0,
        height - BLOCK + 1,
        BLOCK,
    ):
        for x in range(
            0,
            width - BLOCK + 1,
            BLOCK,
        ):
            positions.append(
                (
                    block_variance(
                        image,
                        y,
                        x,
                    ),
                    y,
                    x,
                )
            )

    count = int(
        len(positions) * DENSITY
    )

    if mode == "adaptive":
        positions.sort(
            key=lambda item: item[0]
        )

        chosen = positions[:count]

    else:
        rng = np.random.default_rng(42)

        indices = rng.choice(
            len(positions),
            size=count,
            replace=False,
        )

        chosen = [
            positions[i]
            for i in indices
        ]

    return [
        (y, x)
        for _, y, x in chosen
    ]


def embed(image, bits, positions):
    result = image.astype(
        np.float32
    ).copy()

    channel = result[:, :, 0]

    # Approximate JPEG50 quantization
    # scale used by our previous tests.
    strength = ALPHA * 20.0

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
            x:x + BLOCK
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


def extract(image, positions, count):
    channel = image[:, :, 0]

    bits = []

    for y, x in positions:
        block = channel[
            y:y + BLOCK,
            x:x + BLOCK,
        ]

        bits.append(
            extract_bit(block)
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
    image = np.asarray(
        Image.open(
            IMAGE_PATH
        ).convert("RGB"),
        dtype=np.uint8,
    )

    bits = encode_text(
        PAYLOAD
    )

    print()
    print("=" * 115)
    print("ADAPTIVE VS RANDOM BLOCK SELECTION")
    print("=" * 115)
    print()
    print(
        "Pair   :",
        COEF_A,
        "<->",
        COEF_B,
    )
    print(
        "Alpha  :",
        ALPHA,
    )
    print(
        "Density:",
        DENSITY,
    )
    print()

    print(
        f"{'Method':<14}"
        f"{'JPEG90':<12}"
        f"{'JPEG70':<12}"
        f"{'JPEG50':<12}"
        f"{'JPEG30':<12}"
        f"{'PSNR':<12}"
        f"{'SSIM':<12}"
    )

    print("-" * 115)

    for mode in [
        "random",
        "adaptive",
    ]:
        positions = get_positions(
            image,
            mode,
        )

        watermarked = embed(
            image,
            bits,
            positions,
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

            recovered = extract(
                attacked,
                positions,
                len(bits),
            )

            scores[quality] = accuracy(
                bits,
                recovered,
            )

        metrics = image_metrics(
            image,
            watermarked,
        )

        print(
            f"{mode:<14}"
            f"{scores[90]:<12.3f}"
            f"{scores[70]:<12.3f}"
            f"{scores[50]:<12.3f}"
            f"{scores[30]:<12.3f}"
            f"{metrics['psnr']:<12.2f}"
            f"{metrics['ssim']:<12.4f}"
        )

    print()
    print("=" * 115)


if __name__ == "__main__":
    main()
