from pathlib import Path
import io

import numpy as np
from PIL import Image

from watermark.dct import dct2, idct2
from watermark.metrics import image_metrics


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "output"

BLOCK = 8
COEF_A = (2, 5)
COEF_B = (3, 1)

STRENGTHS = [8, 12, 16, 20, 24, 32, 40]


def embed(block, bit, strength):
    c = dct2(block)

    a = c[COEF_A]
    b = c[COEF_B]

    if bit == 1 and a <= b + strength:
        delta = (b + strength - a) / 2
        c[COEF_A] += delta
        c[COEF_B] -= delta

    return np.clip(idct2(c), 0, 255)


def extract(block):
    c = dct2(block)
    return int(c[COEF_A] > c[COEF_B])


def embed_image(image, strength):
    result = image.astype(np.float32).copy()
    channel = result[:, :, 0]

    for y in range(0, channel.shape[0] - BLOCK + 1, BLOCK):
        for x in range(0, channel.shape[1] - BLOCK + 1, BLOCK):
            block = channel[y:y+BLOCK, x:x+BLOCK]
            channel[y:y+BLOCK, x:x+BLOCK] = embed(
                block, 1, strength
            )

    return np.clip(result, 0, 255).astype(np.uint8)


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


def accuracy(image):
    channel = image[:, :, 0]

    correct = 0
    total = 0

    for y in range(0, channel.shape[0] - BLOCK + 1, BLOCK):
        for x in range(0, channel.shape[1] - BLOCK + 1, BLOCK):
            block = channel[y:y+BLOCK, x:x+BLOCK]

            correct += extract(block)
            total += 1

    return correct / total


def main():
    original = np.asarray(
        Image.open(
            OUTPUT_DIR / "original.png"
        ).convert("RGB"),
        dtype=np.uint8,
    )

    print()
    print("=" * 90)
    print("WATERMARK STRENGTH SWEEP")
    print("=" * 90)

    print(
        f"{'Strength':<10}"
        f"{'JPEG90':<10}"
        f"{'JPEG50':<10}"
        f"{'Resize':<10}"
        f"{'Noise':<10}"
        f"{'PSNR':<10}"
        f"{'SSIM':<10}"
    )

    print("-" * 90)

    for strength in STRENGTHS:
        watermarked = embed_image(
            original,
            strength,
        )

        attacks = {
            "jpeg90": jpeg(watermarked, 90),
            "jpeg50": jpeg(watermarked, 50),
            "resize": resize(watermarked),
            "noise": noise(watermarked),
        }

        quality = image_metrics(
            original,
            watermarked,
        )

        print(
            f"{strength:<10}"
            f"{accuracy(attacks['jpeg90']):<10.3f}"
            f"{accuracy(attacks['jpeg50']):<10.3f}"
            f"{accuracy(attacks['resize']):<10.3f}"
            f"{accuracy(attacks['noise']):<10.3f}"
            f"{quality['psnr']:<10.2f}"
            f"{quality['ssim']:<10.4f}"
        )


if __name__ == "__main__":
    main()
