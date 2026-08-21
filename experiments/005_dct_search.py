from pathlib import Path
import io

import numpy as np
from PIL import Image
from scipy.fftpack import dct, idct

from watermark.dct import dct2, idct2
from watermark.metrics import bit_accuracy, image_metrics


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "data" / "output"
ATTACK_DIR = ROOT / "data" / "attacks"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ATTACK_DIR.mkdir(parents=True, exist_ok=True)


BLOCK_SIZE = 8
PAYLOAD_BIT = 1

STRENGTH = 16.0


def embed_bit(block, coefficient_a, coefficient_b):
    coefficients = dct2(block)

    a = coefficients[coefficient_a]
    b = coefficients[coefficient_b]

    if a <= b + STRENGTH:
        delta = (b + STRENGTH - a) / 2

        coefficients[coefficient_a] += delta
        coefficients[coefficient_b] -= delta

    return np.clip(
        idct2(coefficients),
        0,
        255,
    )


def extract_bit(
    block,
    coefficient_a,
    coefficient_b,
):
    coefficients = dct2(block)

    return int(
        coefficients[coefficient_a]
        > coefficients[coefficient_b]
    )


def jpeg_attack(image, quality):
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


def resize_attack(image, scale):
    height, width = image.shape[:2]

    resized = Image.fromarray(image).resize(
        (
            int(width * scale),
            int(height * scale),
        ),
        Image.Resampling.LANCZOS,
    )

    restored = resized.resize(
        (width, height),
        Image.Resampling.LANCZOS,
    )

    return np.asarray(
        restored.convert("RGB"),
        dtype=np.uint8,
    )


def noise_attack(image, sigma):
    rng = np.random.default_rng(42)

    noise = rng.normal(
        0,
        sigma,
        image.shape,
    )

    attacked = (
        image.astype(np.float32)
        + noise
    )

    return np.clip(
        attacked,
        0,
        255,
    ).astype(np.uint8)


def evaluate_pair(
    image,
    coefficient_a,
    coefficient_b,
):
    """
    Embed one bit into every available block,
    then evaluate survival under attacks.
    """

    original = image.astype(np.uint8)

    watermarked = original.astype(
        np.float32
    ).copy()

    channel = watermarked[:, :, 0]

    for y in range(
        0,
        channel.shape[0] - BLOCK_SIZE + 1,
        BLOCK_SIZE,
    ):
        for x in range(
            0,
            channel.shape[1] - BLOCK_SIZE + 1,
            BLOCK_SIZE,
        ):

            block = channel[
                y:y + BLOCK_SIZE,
                x:x + BLOCK_SIZE,
            ]

            channel[
                y:y + BLOCK_SIZE,
                x:x + BLOCK_SIZE,
            ] = embed_bit(
                block,
                coefficient_a,
                coefficient_b,
            )

    watermarked = np.clip(
        watermarked,
        0,
        255,
    ).astype(np.uint8)

    attacks = {
        "jpeg90": jpeg_attack(
            watermarked,
            90,
        ),
        "jpeg50": jpeg_attack(
            watermarked,
            50,
        ),
        "resize75": resize_attack(
            watermarked,
            0.75,
        ),
        "noise2": noise_attack(
            watermarked,
            2,
        ),
    }

    results = []

    # Evaluate clean image quality.
    quality = image_metrics(
        original,
        watermarked,
    )

    # Clean extraction.
    clean_bits = []

    for y in range(
        0,
        channel.shape[0] - BLOCK_SIZE + 1,
        BLOCK_SIZE,
    ):
        for x in range(
            0,
            channel.shape[1] - BLOCK_SIZE + 1,
            BLOCK_SIZE,
        ):

            block = watermarked[
                y:y + BLOCK_SIZE,
                x:x + BLOCK_SIZE,
                0,
            ]

            clean_bits.append(
                extract_bit(
                    block,
                    coefficient_a,
                    coefficient_b,
                )
            )

    clean_accuracy = bit_accuracy(
        [PAYLOAD_BIT] * len(clean_bits),
        clean_bits,
    )

    results.append(clean_accuracy)

    for attacked in attacks.values():

        bits = []

        for y in range(
            0,
            attacked.shape[0] - BLOCK_SIZE + 1,
            BLOCK_SIZE,
        ):
            for x in range(
                0,
                attacked.shape[1] - BLOCK_SIZE + 1,
                BLOCK_SIZE,
            ):

                block = attacked[
                    y:y + BLOCK_SIZE,
                    x:x + BLOCK_SIZE,
                    0,
                ]

                bits.append(
                    extract_bit(
                        block,
                        coefficient_a,
                        coefficient_b,
                    )
                )

        accuracy = bit_accuracy(
            [PAYLOAD_BIT] * len(bits),
            bits,
        )

        results.append(accuracy)

    robustness = float(
        np.mean(results)
    )

    # Penalize visible image distortion.
    psnr = quality["psnr"]
    ssim = quality["ssim"]

    # Score:
    # robustness is primary,
    # image quality is secondary.
    quality_score = min(
        psnr / 50.0,
        1.0,
    )

    score = (
        0.75 * robustness
        + 0.25 * quality_score
    )

    return {
        "pair": (
            coefficient_a,
            coefficient_b,
        ),
        "robustness": robustness,
        "clean": clean_accuracy,
        "jpeg90": results[1],
        "jpeg50": results[2],
        "resize75": results[3],
        "noise2": results[4],
        "psnr": psnr,
        "ssim": ssim,
        "score": score,
    }


def main():

    image = np.asarray(
        Image.open(
            OUTPUT_DIR / "original.png"
        ).convert("RGB"),
        dtype=np.uint8,
    )

    # Mid-frequency coefficient region.
    candidates = [
        (u, v)
        for u in range(1, 6)
        for v in range(1, 6)
        if (u, v) != (0, 0)
    ]

    results = []

    print()
    print("=" * 100)
    print("DCT COEFFICIENT SEARCH")
    print("=" * 100)

    print(
        f"{'Pair':<14}"
        f"{'Robust':<10}"
        f"{'JPEG90':<10}"
        f"{'JPEG50':<10}"
        f"{'Resize':<10}"
        f"{'Noise':<10}"
        f"{'PSNR':<10}"
        f"{'SSIM':<10}"
        f"{'Score':<10}"
    )

    print("-" * 100)

    # Test every unique pair.
    for i, a in enumerate(candidates):

        for b in candidates[i + 1:]:

            if a == b:
                continue

            result = evaluate_pair(
                image,
                a,
                b,
            )

            results.append(result)

    results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    for result in results[:20]:

        print(
            f"{str(result['pair']):<14}"
            f"{result['robustness']:<10.3f}"
            f"{result['jpeg90']:<10.3f}"
            f"{result['jpeg50']:<10.3f}"
            f"{result['resize75']:<10.3f}"
            f"{result['noise2']:<10.3f}"
            f"{result['psnr']:<10.2f}"
            f"{result['ssim']:<10.4f}"
            f"{result['score']:<10.3f}"
        )

    print("-" * 100)

    best = results[0]

    print()
    print("BEST COEFFICIENT PAIR")
    print("---------------------")
    print("Pair       :", best["pair"])
    print("Robustness :", f"{best['robustness']:.4f}")
    print("JPEG 90    :", f"{best['jpeg90']:.4f}")
    print("JPEG 50    :", f"{best['jpeg50']:.4f}")
    print("Resize 75  :", f"{best['resize75']:.4f}")
    print("Noise 2    :", f"{best['noise2']:.4f}")
    print("PSNR       :", f"{best['psnr']:.2f}")
    print("SSIM       :", f"{best['ssim']:.4f}")
    print("Score      :", f"{best['score']:.4f}")


if __name__ == "__main__":
    main()
