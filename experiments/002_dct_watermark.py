from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fftpack import dct, idct


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BLOCK_SIZE = 8
COEF_A = (3, 4)
COEF_B = (4, 3)
ALPHA = 12.0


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


def embed_bit(block, bit, strength=ALPHA):
    coeff = dct2(block)

    a = coeff[COEF_A]
    b = coeff[COEF_B]

    if bit == 1:
        if a <= b + strength:
            delta = (b + strength - a) / 2
            coeff[COEF_A] += delta
            coeff[COEF_B] -= delta
    else:
        if b <= a + strength:
            delta = (a + strength - b) / 2
            coeff[COEF_B] += delta
            coeff[COEF_A] -= delta

    return np.clip(idct2(coeff), 0, 255)


def extract_bit(block):
    coeff = dct2(block)

    return 1 if coeff[COEF_A] > coeff[COEF_B] else 0


def embed_watermark(image, payload):
    bits = bytes_to_bits(payload.encode("utf-8"))

    result = image.astype(np.float32).copy()
    channel = result[:, :, 0]

    block_index = 0

    for y in range(0, channel.shape[0] - BLOCK_SIZE + 1, BLOCK_SIZE):
        for x in range(0, channel.shape[1] - BLOCK_SIZE + 1, BLOCK_SIZE):

            if block_index >= len(bits):
                return result.astype(np.uint8)

            block = channel[
                y:y + BLOCK_SIZE,
                x:x + BLOCK_SIZE,
            ]

            channel[
                y:y + BLOCK_SIZE,
                x:x + BLOCK_SIZE,
            ] = embed_bit(
                block,
                bits[block_index],
            )

            block_index += 1

    return np.clip(result, 0, 255).astype(np.uint8)


def extract_watermark(image, num_bits):
    channel = image[:, :, 0]

    bits = []
    block_index = 0

    for y in range(0, channel.shape[0] - BLOCK_SIZE + 1, BLOCK_SIZE):
        for x in range(0, channel.shape[1] - BLOCK_SIZE + 1, BLOCK_SIZE):

            if block_index >= num_bits:
                return bits_to_bytes(bits)

            block = channel[
                y:y + BLOCK_SIZE,
                x:x + BLOCK_SIZE,
            ]

            bits.append(extract_bit(block))
            block_index += 1

    return bits_to_bytes(bits)


def main():
    original_path = OUTPUT_DIR / "original.png"
    watermarked_path = OUTPUT_DIR / "dct_watermarked.png"

    payload = "AIWD-001"

    image = np.asarray(
        Image.open(original_path).convert("RGB"),
        dtype=np.float32,
    )

    watermarked = embed_watermark(
        image,
        payload,
    )

    Image.fromarray(watermarked).save(
        watermarked_path
    )

    extracted = extract_watermark(
        watermarked,
        len(payload.encode("utf-8")) * 8,
    )

    decoded = extracted.decode(
        "utf-8",
        errors="replace",
    )

    print()
    print("=== DCT WATERMARK EXPERIMENT ===")
    print("Payload  :", payload)
    print("Extracted:", decoded)

    if decoded == payload:
        print("STATUS   : PASS")
    else:
        print("STATUS   : FAIL")

    print()
    print("Created:")
    print(f"  {watermarked_path}")


if __name__ == "__main__":
    main()
