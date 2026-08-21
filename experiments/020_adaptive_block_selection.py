from pathlib import Path
import io
import sys

import numpy as np
from PIL import Image

from watermark.dct import dct2, idct2


ROOT = Path(__file__).resolve().parents[1]

BLOCK = 8
COEF_A = (1, 5)
COEF_B = (1, 1)

ALPHA = 2.10
JPEG_QUALITY = 30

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
        Image.open(buffer).convert("L"),
        dtype=np.float32,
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


def block_features(block):
    c = dct2(block)

    energy = float(
        np.sum(np.abs(c[1:, 1:]))
    )

    variance = float(
        np.var(block)
    )

    margin = abs(
        float(c[COEF_A])
        - float(c[COEF_B])
    )

    magnitude = (
        abs(float(c[COEF_A]))
        + abs(float(c[COEF_B]))
    )

    return {
        "energy": energy,
        "variance": variance,
        "margin": margin,
        "magnitude": magnitude,
    }


def progress(current, total):
    width = 40

    ratio = current / total

    filled = int(
        width * ratio
    )

    bar = (
        "█" * filled
        + "░" * (width - filled)
    )

    print(
        f"\r[{bar}] "
        f"{current}/{total} "
        f"({ratio * 100:6.2f}%)",
        end="",
        flush=True,
    )


def main():

    image = np.asarray(
        Image.open(
            IMAGE_PATH
        ).convert("L"),
        dtype=np.float32,
    )

    height, width = image.shape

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
                (y, x)
            )

    total = len(positions)

    print()
    print("=" * 110)
    print("CORRECTED CONTENT-ADAPTIVE BLOCK ANALYSIS")
    print("=" * 110)
    print()
    print(
        f"Image size     : {image.shape}"
    )
    print(
        f"Total blocks   : {total}"
    )
    print(
        f"JPEG quality   : {JPEG_QUALITY}"
    )
    print(
        f"Coefficient pair: "
        f"{COEF_A} <-> {COEF_B}"
    )
    print(
        f"Alpha          : {ALPHA}"
    )
    print()
    print(
        "Testing both bit values through JPEG..."
    )
    print()

    results = []

    for index, (y, x) in enumerate(
        positions,
        start=1,
    ):

        block = image[
            y:y + BLOCK,
            x:x + BLOCK,
        ]

        features = block_features(
            block
        )

        strength = (
            ALPHA * 20.0
        )

        block0 = embed_bit(
            block,
            0,
            strength,
        )

        block1 = embed_bit(
            block,
            1,
            strength,
        )

        # Put the modified block into
        # complete images so JPEG operates
        # on the same kind of data as the
        # real watermark pipeline.
        image0 = image.copy()
        image1 = image.copy()

        image0[
            y:y + BLOCK,
            x:x + BLOCK,
        ] = block0

        image1[
            y:y + BLOCK,
            x:x + BLOCK,
        ] = block1

        attacked0 = jpeg(
            image0.astype(np.uint8),
            JPEG_QUALITY,
        )

        attacked1 = jpeg(
            image1.astype(np.uint8),
            JPEG_QUALITY,
        )

        recovered0 = extract_bit(
            attacked0[
                y:y + BLOCK,
                x:x + BLOCK,
            ]
        )

        recovered1 = extract_bit(
            attacked1[
                y:y + BLOCK,
                x:x + BLOCK,
            ]
        )

        success0 = (
            recovered0 == 0
        )

        success1 = (
            recovered1 == 1
        )

        reliability = (
            int(success0)
            + int(success1)
        ) / 2.0

        results.append(
            (
                reliability,
                y,
                x,
                features,
            )
        )

        if (
            index % 10 == 0
            or index == total
        ):
            progress(
                index,
                total,
            )

    print()
    print()

    reliable = sorted(
        results,
        key=lambda r: r[0],
        reverse=True,
    )

    fragile = sorted(
        results,
        key=lambda r: r[0],
    )

    print("=" * 110)
    print("RELIABILITY DISTRIBUTION")
    print("=" * 110)

    for threshold in [
        0.00,
        0.25,
        0.50,
        0.75,
        1.00,
    ]:

        count = sum(
            r[0] <= threshold
            for r in results
        )

        print(
            f"Reliability <= "
            f"{threshold:.2f}: "
            f"{count:5d} "
            f"({count / total * 100:6.2f}%)"
        )

    print()
    print("=" * 110)
    print("MOST RELIABLE BLOCKS")
    print("=" * 110)

    print(
        f"{'Position':<16}"
        f"{'Reliability':<14}"
        f"{'Energy':<14}"
        f"{'Variance':<14}"
        f"{'Margin':<14}"
        f"{'Magnitude':<14}"
    )

    print("-" * 110)

    for reliability, y, x, f in reliable[:20]:

        print(
            f"{str((y, x)):<16}"
            f"{reliability:<14.2f}"
            f"{f['energy']:<14.2f}"
            f"{f['variance']:<14.2f}"
            f"{f['margin']:<14.2f}"
            f"{f['magnitude']:<14.2f}"
        )

    print()
    print("=" * 110)
    print("MOST FRAGILE BLOCKS")
    print("=" * 110)

    print(
        f"{'Position':<16}"
        f"{'Reliability':<14}"
        f"{'Energy':<14}"
        f"{'Variance':<14}"
        f"{'Margin':<14}"
        f"{'Magnitude':<14}"
    )

    print("-" * 110)

    for reliability, y, x, f in fragile[:20]:

        print(
            f"{str((y, x)):<16}"
            f"{reliability:<14.2f}"
            f"{f['energy']:<14.2f}"
            f"{f['variance']:<14.2f}"
            f"{f['margin']:<14.2f}"
            f"{f['magnitude']:<14.2f}"
        )

    print()
    print("=" * 110)
    print("ANALYSIS COMPLETE")
    print("=" * 110)


if __name__ == "__main__":
    main()
