from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fftpack import dct, idct
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "data" / "output"
ATTACK_DIR = ROOT / "data" / "attacks"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ATTACK_DIR.mkdir(parents=True, exist_ok=True)


PAYLOAD = "AIWD-001"

BLOCK_SIZE = 8

COEF_A = (3, 4)
COEF_B = (4, 3)

# Strength of the DCT relationship.
ALPHA = 16.0

# Each bit is embedded this many times.
REPETITIONS = 25


def dct2(block):
    return dct(
        dct(block, axis=0, norm="ortho"),
        axis=1,
        norm="ortho",
    )


def idct2(block):
    return idct(
        idct(block, axis=0, norm="ortho"),
        axis=1,
        norm="ortho",
    )


def bytes_to_bits(data):
    bits = []

    for byte in data:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)

    return bits


def bits_to_bytes(bits):
    output = bytearray()

    for i in range(0, len(bits), 8):
        byte = 0

        for bit in bits[i:i + 8]:
            byte = (byte << 1) | bit

        output.append(byte)

    return bytes(output)


def embed_bit(block, bit):
    coeff = dct2(block)

    a = coeff[COEF_A]
    b = coeff[COEF_B]

    if bit == 1:
        target = b + ALPHA

        if a < target:
            delta = (target - a) / 2
            coeff[COEF_A] += delta
            coeff[COEF_B] -= delta

    else:
        target = a + ALPHA

        if b < target:
            delta = (target - b) / 2
            coeff[COEF_B] += delta
            coeff[COEF_A] -= delta

    return np.clip(
        idct2(coeff),
        0,
        255,
    )


def extract_bit(block):
    coeff = dct2(block)

    return 1 if coeff[COEF_A] > coeff[COEF_B] else 0


def embed_watermark(image, payload):
    payload_bits = bytes_to_bits(payload.encode())

    # Repeat each payload bit.
    bits = []

    for bit in payload_bits:
        bits.extend([bit] * REPETITIONS)

    result = image.astype(np.float32).copy()

    channel = result[:, :, 0]

    bit_index = 0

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

            if bit_index >= len(bits):
                return np.clip(
                    result,
                    0,
                    255,
                ).astype(np.uint8)

            block = channel[
                y:y + BLOCK_SIZE,
                x:x + BLOCK_SIZE,
            ]

            channel[
                y:y + BLOCK_SIZE,
                x:x + BLOCK_SIZE,
            ] = embed_bit(
                block,
                bits[bit_index],
            )

            bit_index += 1

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


def extract_watermark(image):
    channel = image[:, :, 0]

    raw_bits = []

    required_bits = (
        len(PAYLOAD.encode()) * 8 * REPETITIONS
    )

    block_index = 0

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

            if block_index >= required_bits:
                break

            block = channel[
                y:y + BLOCK_SIZE,
                x:x + BLOCK_SIZE,
            ]

            raw_bits.append(
                extract_bit(block)
            )

            block_index += 1

        if block_index >= required_bits:
            break

    recovered_bits = []

    for i in range(
        0,
        len(raw_bits),
        REPETITIONS,
    ):

        group = raw_bits[
            i:i + REPETITIONS
        ]

        if not group:
            break

        ones = sum(group)

        recovered_bits.append(
            1 if ones >= len(group) / 2 else 0
        )

    return bits_to_bytes(recovered_bits)


def jpeg_attack(image, quality):
    import io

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

    small = Image.fromarray(image).resize(
        (
            int(width * scale),
            int(height * scale),
        ),
        Image.Resampling.LANCZOS,
    )

    restored = small.resize(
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


def bit_accuracy(expected, recovered):
    expected_bits = bytes_to_bits(
        expected.encode()
    )

    recovered_bits = bytes_to_bits(
        recovered[:len(expected)]
    )

    n = min(
        len(expected_bits),
        len(recovered_bits),
    )

    if n == 0:
        return 0.0

    return float(
        np.mean(
            np.array(expected_bits[:n])
            == np.array(recovered_bits[:n])
        )
    )


def evaluate(name, original, attacked):
    recovered = extract_watermark(attacked)

    accuracy = bit_accuracy(
        PAYLOAD,
        recovered,
    )

    psnr = peak_signal_noise_ratio(
        original,
        attacked,
        data_range=255,
    )

    ssim = structural_similarity(
        original,
        attacked,
        channel_axis=2,
        data_range=255,
    )

    Image.fromarray(attacked).save(
        ATTACK_DIR / f"robust_{name}.png"
    )

    return (
        recovered.decode(
            "utf-8",
            errors="replace",
        ),
        accuracy,
        psnr,
        ssim,
    )


def main():
    original = np.asarray(
        Image.open(
            OUTPUT_DIR / "original.png"
        ).convert("RGB"),
        dtype=np.uint8,
    )

    watermarked = embed_watermark(
        original,
        PAYLOAD,
    )

    output_path = (
        OUTPUT_DIR
        / "robust_dct_watermarked.png"
    )

    Image.fromarray(
        watermarked
    ).save(output_path)

    attacks = {
        "clean": watermarked,
        "jpeg_90": jpeg_attack(
            watermarked,
            90,
        ),
        "jpeg_50": jpeg_attack(
            watermarked,
            50,
        ),
        "jpeg_20": jpeg_attack(
            watermarked,
            20,
        ),
        "resize_75": resize_attack(
            watermarked,
            0.75,
        ),
        "resize_50": resize_attack(
            watermarked,
            0.50,
        ),
        "noise_2": noise_attack(
            watermarked,
            2,
        ),
        "noise_5": noise_attack(
            watermarked,
            5,
        ),
    }

    print()
    print("=" * 82)
    print("ROBUST DCT WATERMARK BENCHMARK")
    print("=" * 82)

    print(
        f"{'Attack':<15}"
        f"{'Recovery':<15}"
        f"{'Bit Acc.':<12}"
        f"{'PSNR':<12}"
        f"{'SSIM':<12}"
    )

    print("-" * 82)

    for name, attacked in attacks.items():

        recovered, accuracy, psnr, ssim = evaluate(
            name,
            original,
            attacked,
        )

        print(
            f"{name:<15}"
            f"{recovered:<15}"
            f"{accuracy:<12.3f}"
            f"{psnr:<12.2f}"
            f"{ssim:<12.4f}"
        )

    print("-" * 82)

    print()
    print("Expected payload:", PAYLOAD)
    print("Watermarked image:", output_path)
    print("Attack images:", ATTACK_DIR)


if __name__ == "__main__":
    main()
