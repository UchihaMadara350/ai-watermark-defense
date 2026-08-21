from pathlib import Path
import io

import numpy as np
from PIL import Image, ImageDraw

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


def make_images():

    rng = np.random.default_rng(42)

    images = {}

    # 1. Smooth gradient
    gradient = np.zeros(
        (1024, 1024, 3),
        dtype=np.uint8,
    )

    for y in range(1024):
        value = int(
            255 * y / 1023
        )
        gradient[y, :, :] = value

    images["gradient"] = gradient

    # 2. Random texture
    images["noise"] = rng.integers(
        0,
        256,
        (1024, 1024, 3),
        dtype=np.uint8,
    )

    # 3. Geometric image
    geometric = Image.new(
        "RGB",
        (1024, 1024),
        "white",
    )

    draw = ImageDraw.Draw(
        geometric
    )

    for i in range(0, 1024, 64):
        draw.rectangle(
            (
                i,
                i // 2,
                min(i + 300, 1023),
                min(i // 2 + 200, 1023),
            ),
            outline="black",
            width=8,
        )

    images["geometric"] = np.asarray(
        geometric,
        dtype=np.uint8,
    )

    # 4. Existing research image
    original_path = (
        ROOT
        / "data"
        / "output"
        / "original.png"
    )

    if original_path.exists():
        existing = np.asarray(
            Image.open(
                original_path
            ).convert("RGB")
        )

        # Resize so all test images have
        # comparable dimensions.
        existing = np.asarray(
            Image.fromarray(existing)
            .resize(
                (1024, 1024)
            )
        )

        images["research"] = existing

    return images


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
        Image.open(buffer)
        .quantization[0],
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
        Image.open(buffer)
        .convert("RGB"),
        dtype=np.uint8,
    )


def embed_bit(
    block,
    bit,
    strength,
):

    c = dct2(block)

    a = c[COEF_A]
    b = c[COEF_B]

    if bit == 1:

        target = b + strength

        if a < target:

            delta = (
                target - a
            ) / 2

            c[COEF_A] += delta
            c[COEF_B] -= delta

    else:

        target = a + strength

        if b < target:

            delta = (
                target - b
            ) / 2

            c[COEF_B] += delta
            c[COEF_A] -= delta

    return np.clip(
        idct2(c),
        0,
        255,
    )


def positions(shape):

    all_positions = []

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

            all_positions.append(
                (y, x)
            )

    rng = np.random.default_rng(
        42
    )

    count = max(
        1,
        int(
            len(all_positions)
            * DENSITY
        ),
    )

    indices = rng.choice(
        len(all_positions),
        size=count,
        replace=False,
    )

    return [
        all_positions[i]
        for i in sorted(indices)
    ]


def embed(
    image,
    bits,
    table,
):

    result = image.astype(
        np.float32
    ).copy()

    channel = result[:, :, 0]

    strength = (
        ALPHA
        * max(
            table[COEF_A],
            table[COEF_B],
        )
    )

    selected = positions(
        channel.shape
    )

    for i, (y, x) in enumerate(
        selected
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


def extract(
    image,
    count,
):

    channel = image[:, :, 0]

    selected = positions(
        channel.shape
    )

    bits = []

    for y, x in selected:

        block = channel[
            y:y + BLOCK,
            x:x + BLOCK,
        ]

        c = dct2(block)

        bits.append(
            int(
                c[COEF_A]
                > c[COEF_B]
            )
        )

        if len(bits) >= count:
            break

    return bits


def accuracy(
    expected,
    actual,
):

    count = min(
        len(expected),
        len(actual),
    )

    if count == 0:
        return 0.0

    return float(
        np.mean(
            np.asarray(
                expected[:count]
            )
            ==
            np.asarray(
                actual[:count]
            )
        )
    )


def main():

    images = make_images()

    bits = encode_text(
        PAYLOAD
    )

    table = jpeg_quantization_table(
        50
    )

    print()
    print("=" * 120)
    print("CROSS-IMAGE WATERMARK VALIDATION")
    print("=" * 120)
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
        f"{'Image':<15}"
        f"{'JPEG90':<12}"
        f"{'JPEG70':<12}"
        f"{'JPEG50':<12}"
        f"{'JPEG30':<12}"
        f"{'PSNR':<12}"
        f"{'SSIM':<12}"
    )

    print("-" * 120)

    for name, image in images.items():

        watermarked = embed(
            image,
            bits,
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

            recovered = extract(
                attacked,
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
            f"{name:<15}"
            f"{scores[90]:<12.3f}"
            f"{scores[70]:<12.3f}"
            f"{scores[50]:<12.3f}"
            f"{scores[30]:<12.3f}"
            f"{metrics['psnr']:<12.2f}"
            f"{metrics['ssim']:<12.4f}"
        )

    print()
    print("=" * 120)
    print("Validation complete.")
    print("=" * 120)


if __name__ == "__main__":
    main()
