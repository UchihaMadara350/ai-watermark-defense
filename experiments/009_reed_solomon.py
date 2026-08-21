from pathlib import Path
import io

import numpy as np
from PIL import Image
from reedsolo import RSCodec, ReedSolomonError

from watermark.dct import dct2, idct2
from watermark.metrics import image_metrics


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "output"

BLOCK = 8
COEF_A = (2, 5)
COEF_B = (3, 1)
STRENGTH = 16.0

PAYLOAD = b"AIWD-001"

PARITY_SYMBOLS = [0, 8, 16, 32]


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

    return int(
        c[COEF_A] > c[COEF_B]
    )


def bytes_to_bits(data):
    bits = []

    for byte in data:
        for shift in range(7, -1, -1):
            bits.append(
                (byte >> shift) & 1
            )

    return bits


def bits_to_bytes(bits):
    output = bytearray()

    for start in range(
        0,
        len(bits),
        8,
    ):
        value = 0

        for bit in bits[start:start + 8]:
            value = (value << 1) | bit

        output.append(value)

    return bytes(output)


def embed_payload(image, bits):
    result = image.astype(np.float32).copy()
    channel = result[:, :, 0]

    index = 0

    for y in range(
        0,
        channel.shape[0] - BLOCK + 1,
        BLOCK,
    ):
        for x in range(
            0,
            channel.shape[1] - BLOCK + 1,
            BLOCK,
        ):

            bit = bits[
                index % len(bits)
            ]

            block = channel[
                y:y + BLOCK,
                x:x + BLOCK,
            ]

            channel[
                y:y + BLOCK,
                x:x + BLOCK,
            ] = embed_bit(
                block,
                bit,
            )

            index += 1

    return np.clip(
        result,
        0,
        255,
    ).astype(np.uint8)


def extract_bits(image, count):
    channel = image[:, :, 0]

    bits = []

    for y in range(
        0,
        channel.shape[0] - BLOCK + 1,
        BLOCK,
    ):
        for x in range(
            0,
            channel.shape[1] - BLOCK + 1,
            BLOCK,
        ):

            block = channel[
                y:y + BLOCK,
                x:x + BLOCK,
            ]

            bits.append(
                extract_bit(block)
            )

            if len(bits) >= count:
                return bits

    return bits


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
        (
            int(w * 0.75),
            int(h * 0.75),
        ),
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
        + rng.normal(
            0,
            2,
            image.shape,
        )
    )

    return np.clip(
        attacked,
        0,
        255,
    ).astype(np.uint8)


def recover_symbols(
    bits,
    symbol_count,
):
    available = len(bits)

    usable = min(
        available,
        symbol_count * 8,
    )

    usable -= usable % 8

    if usable == 0:
        return b""

    return bits_to_bytes(
        bits[:usable]
    )


def majority_bits(bits, expected_count):
    if len(bits) < expected_count:
        return bits

    return bits[:expected_count]


def run_case(
    original,
    parity,
):
    if parity == 0:
        encoded = PAYLOAD
    else:
        codec = RSCodec(parity)
        encoded = bytes(
            codec.encode(PAYLOAD)
        )

    encoded_bits = bytes_to_bits(encoded)

    watermarked = embed_payload(
        original,
        encoded_bits,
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
        "resize75": resize(
            watermarked
        ),
        "noise2": noise(
            watermarked
        ),
    }

    results = {}

    for name, attacked in attacks.items():

        extracted = extract_bits(
            attacked,
            len(encoded_bits),
        )

        received = recover_symbols(
            extracted,
            len(encoded),
        )

        if parity == 0:
            recovered = received
            success = recovered == PAYLOAD

        else:
            try:
                codec = RSCodec(parity)

                decoded = codec.decode(
                    received
                )

                if isinstance(decoded, tuple):
                    recovered = bytes(
                        decoded[0]
                    )
                else:
                    recovered = bytes(
                        decoded
                    )

                success = (
                    recovered == PAYLOAD
                )

            except (
                ReedSolomonError,
                ValueError,
                IndexError,
            ):
                success = False

        results[name] = int(success)

    quality = image_metrics(
        original,
        watermarked,
    )

    return results, quality


def main():

    original = np.asarray(
        Image.open(
            OUTPUT_DIR / "original.png"
        ).convert("RGB"),
        dtype=np.uint8,
    )

    print()
    print("=" * 110)
    print("REED-SOLOMON ECC BENCHMARK")
    print("=" * 110)

    print("Payload :", PAYLOAD.decode())
    print(
        "Pair    :",
        COEF_A,
        "<->",
        COEF_B,
    )
    print(
        "Strength:",
        STRENGTH,
    )
    print()

    print(
        f"{'Parity':<10}"
        f"{'JPEG90':<12}"
        f"{'JPEG70':<12}"
        f"{'JPEG50':<12}"
        f"{'JPEG30':<12}"
        f"{'Resize':<12}"
        f"{'Noise':<12}"
        f"{'PSNR':<12}"
        f"{'SSIM':<12}"
    )

    print("-" * 110)

    for parity in PARITY_SYMBOLS:

        results, quality = run_case(
            original,
            parity,
        )

        print(
            f"{parity:<10}"
            f"{results['jpeg90']:<12}"
            f"{results['jpeg70']:<12}"
            f"{results['jpeg50']:<12}"
            f"{results['jpeg30']:<12}"
            f"{results['resize75']:<12}"
            f"{results['noise2']:<12}"
            f"{quality['psnr']:<12.2f}"
            f"{quality['ssim']:<12.4f}"
        )

    print("-" * 110)
    print("1 = payload recovered exactly")
    print("0 = payload recovery failed")


if __name__ == "__main__":
    main()
