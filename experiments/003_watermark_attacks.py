from pathlib import Path
import io

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "output"
ATTACK_DIR = ROOT / "data" / "attacks"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ATTACK_DIR.mkdir(parents=True, exist_ok=True)


PAYLOAD = "AIWD-001"


def dct2(block):
    from scipy.fftpack import dct

    return dct(
        dct(block, axis=0, norm="ortho"),
        axis=1,
        norm="ortho",
    )


def extract_bit(block):
    coeff = dct2(block)

    return 1 if coeff[3, 4] > coeff[4, 3] else 0


def bits_to_bytes(bits):
    output = bytearray()

    for i in range(0, len(bits), 8):
        byte = 0

        for bit in bits[i:i + 8]:
            byte = (byte << 1) | bit

        output.append(byte)

    return bytes(output)


def extract_watermark(image, num_bits):
    channel = image[:, :, 0]

    bits = []
    block_index = 0

    for y in range(0, channel.shape[0] - 7, 8):
        for x in range(0, channel.shape[1] - 7, 8):

            if block_index >= num_bits:
                return bits_to_bytes(bits)

            block = channel[
                y:y + 8,
                x:x + 8,
            ]

            bits.append(extract_bit(block))
            block_index += 1

    return bits_to_bytes(bits)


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

    new_size = (
        int(width * scale),
        int(height * scale),
    )

    smaller = Image.fromarray(image).resize(
        new_size,
        Image.Resampling.LANCZOS,
    )

    restored = smaller.resize(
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

    attacked = image.astype(np.float32) + noise

    return np.clip(
        attacked,
        0,
        255,
    ).astype(np.uint8)


def crop_attack(image, fraction):
    height, width = image.shape[:2]

    crop_h = int(height * fraction)
    crop_w = int(width * fraction)

    y1 = (height - crop_h) // 2
    x1 = (width - crop_w) // 2

    cropped = image[
        y1:y1 + crop_h,
        x1:x1 + crop_w,
    ]

    restored = Image.fromarray(cropped).resize(
        (width, height),
        Image.Resampling.LANCZOS,
    )

    return np.asarray(
        restored.convert("RGB"),
        dtype=np.uint8,
    )


def evaluate(name, original, attacked):
    extracted = extract_watermark(
        attacked,
        len(PAYLOAD.encode()) * 8,
    )

    decoded = extracted.decode(
        "utf-8",
        errors="replace",
    )

    expected_bits = np.unpackbits(
        np.frombuffer(
            PAYLOAD.encode(),
            dtype=np.uint8,
        )
    )

    actual_bits = np.unpackbits(
        np.frombuffer(
            extracted[:len(PAYLOAD.encode())],
            dtype=np.uint8,
        )
    )

    min_len = min(
        len(expected_bits),
        len(actual_bits),
    )

    bit_accuracy = (
        np.mean(
            expected_bits[:min_len]
            == actual_bits[:min_len]
        )
        if min_len
        else 0.0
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
        ATTACK_DIR / f"{name}.png"
    )

    return decoded, bit_accuracy, psnr, ssim


def main():
    original = np.asarray(
        Image.open(
            OUTPUT_DIR / "original.png"
        ).convert("RGB"),
        dtype=np.uint8,
    )

    watermarked = np.asarray(
        Image.open(
            OUTPUT_DIR / "dct_watermarked.png"
        ).convert("RGB"),
        dtype=np.uint8,
    )

    attacks = {
        "jpeg_90": jpeg_attack(watermarked, 90),
        "jpeg_50": jpeg_attack(watermarked, 50),
        "jpeg_20": jpeg_attack(watermarked, 20),
        "resize_75": resize_attack(watermarked, 0.75),
        "resize_50": resize_attack(watermarked, 0.50),
        "noise_2": noise_attack(watermarked, 2),
        "noise_5": noise_attack(watermarked, 5),
        "crop_90": crop_attack(watermarked, 0.90),
        "crop_70": crop_attack(watermarked, 0.70),
    }

    print()
    print("=" * 78)
    print("WATERMARK ATTACK BENCHMARK")
    print("=" * 78)

    print(
        f"{'Attack':<15}"
        f"{'Recovery':<15}"
        f"{'Bit Acc.':<12}"
        f"{'PSNR':<12}"
        f"{'SSIM':<12}"
    )

    print("-" * 78)

    for name, attacked in attacks.items():

        decoded, accuracy, psnr, ssim = evaluate(
            name,
            original,
            attacked,
        )

        print(
            f"{name:<15}"
            f"{decoded:<15}"
            f"{accuracy:<12.3f}"
            f"{psnr:<12.2f}"
            f"{ssim:<12.4f}"
        )

    print("-" * 78)
    print()
    print(f"Expected payload: {PAYLOAD}")
    print(f"Attack images:    {ATTACK_DIR}")


if __name__ == "__main__":
    main()
