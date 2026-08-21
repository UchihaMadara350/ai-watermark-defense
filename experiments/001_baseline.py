from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity
from skimage.metrics import peak_signal_noise_ratio


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "input"
OUTPUT_DIR = ROOT / "data" / "output"

INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_test_image(path: Path) -> None:
    """
    Create a synthetic image for controlled watermark experiments.

    We deliberately start with a synthetic image so that every pixel
    is known and reproducible.
    """

    width, height = 1024, 1024

    image = np.zeros((height, width, 3), dtype=np.uint8)

    # Smooth background gradient.
    y = np.linspace(0, 255, height, dtype=np.uint8)
    x = np.linspace(0, 255, width, dtype=np.uint8)

    image[:, :, 0] = y[:, None]
    image[:, :, 1] = x[None, :]
    image[:, :, 2] = 180

    pil_image = Image.fromarray(image, "RGB")

    draw = ImageDraw.Draw(pil_image)

    # Add several recognizable structures.
    draw.ellipse(
        (250, 180, 774, 704),
        fill=(230, 180, 120),
        outline=(30, 30, 30),
        width=8,
    )

    draw.rectangle(
        (350, 620, 674, 900),
        fill=(70, 100, 180),
        outline=(20, 20, 20),
        width=8,
    )

    draw.line(
        (350, 700, 200, 950),
        fill=(20, 20, 20),
        width=12,
    )

    draw.line(
        (674, 700, 824, 950),
        fill=(20, 20, 20),
        width=12,
    )

    # Add a text-like feature to make the image less trivial.
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 48)
    except OSError:
        font = ImageFont.load_default()

    draw.text(
        (40, 40),
        "WATERMARK DEFENSE TEST",
        fill=(255, 255, 255),
        font=font,
    )

    pil_image.save(path)


def add_visible_watermark(
    source: Path,
    destination: Path,
) -> None:
    """Add a simple visible watermark baseline."""

    image = Image.open(source).convert("RGBA")

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 64)
    except OSError:
        font = ImageFont.load_default()

    text = "YOUR BRAND"

    bbox = draw.textbbox((0, 0), text, font=font)

    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    x = (image.width - text_width) // 2
    y = (image.height - text_height) // 2

    draw.text(
        (x, y),
        text,
        fill=(255, 255, 255, 130),
        font=font,
        stroke_width=2,
        stroke_fill=(0, 0, 0, 120),
    )

    result = Image.alpha_composite(image, overlay)

    result.convert("RGB").save(destination)


def calculate_metrics(
    original_path: Path,
    modified_path: Path,
) -> None:
    """Calculate basic image similarity metrics."""

    original = np.asarray(
        Image.open(original_path).convert("RGB"),
        dtype=np.float32,
    )

    modified = np.asarray(
        Image.open(modified_path).convert("RGB"),
        dtype=np.float32,
    )

    psnr = peak_signal_noise_ratio(
        original,
        modified,
        data_range=255,
    )

    ssim = structural_similarity(
        original,
        modified,
        channel_axis=2,
        data_range=255,
    )

    mae = np.mean(np.abs(original - modified))

    print()
    print("=== IMAGE COMPARISON ===")
    print(f"PSNR : {psnr:.4f} dB")
    print(f"SSIM : {ssim:.6f}")
    print(f"MAE  : {mae:.6f}")


def main() -> None:
    original = OUTPUT_DIR / "original.png"
    watermarked = OUTPUT_DIR / "watermarked.png"

    print("Creating controlled test image...")
    create_test_image(original)

    print("Creating visible watermark...")
    add_visible_watermark(original, watermarked)

    print()
    print("Created:")
    print(f"  {original}")
    print(f"  {watermarked}")

    calculate_metrics(original, watermarked)


if __name__ == "__main__":
    main()
