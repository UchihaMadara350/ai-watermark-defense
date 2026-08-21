from pathlib import Path
import io

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "output"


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

    jpeg = Image.open(buffer)

    # Pillow exposes JPEG quantization tables.
    return np.asarray(
        jpeg.quantization[0],
        dtype=np.int32,
    ).reshape(8, 8)


def main():

    print()
    print("=" * 90)
    print("JPEG QUANTIZATION ANALYSIS")
    print("=" * 90)

    for quality in [100, 90, 80, 70, 60, 50, 40, 30, 20]:

        table = jpeg_quantization_table(
            quality
        )

        print()
        print(f"JPEG QUALITY {quality}")
        print("-" * 90)

        for row in table:
            print(
                " ".join(
                    f"{value:4d}"
                    for value in row
                )
            )

        print(
            "Mean quantization:",
            f"{table.mean():.2f}"
        )

        print(
            "Max quantization :",
            int(table.max())
        )

    print()
    print("=" * 90)
    print("INTERPRETATION")
    print("=" * 90)
    print(
        "Larger values mean stronger quantization "
        "and therefore greater potential watermark loss."
    )
    print("=" * 90)


if __name__ == "__main__":
    main()
