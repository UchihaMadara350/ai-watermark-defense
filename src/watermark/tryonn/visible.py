from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_BRAND = "TRYONN"

# Luxury-gold presentation for the visible TRYONN mark.
GOLD = (212, 175, 55, 220)

# Dark translucent edge/shadow keeps the gold readable over light fabric
# and bright backgrounds.
DARK_EDGE = (0, 0, 0, 150)


def apply_visible_watermark(
    image: np.ndarray,
    brand: str = DEFAULT_BRAND,
) -> np.ndarray:
    """Apply the visible TRYONN wordmark to an RGB/RGBA image."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array.")

    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("image must be an RGB or RGBA NumPy array.")

    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8.")

    if not brand.strip():
        raise ValueError("brand must not be empty.")

    pil_image = Image.fromarray(image).convert(
        "RGBA" if image.shape[2] == 4 else "RGB"
    )

    draw = ImageDraw.Draw(pil_image, "RGBA")

    height, width = image.shape[:2]

    font_path = _find_font()
    font_size = max(20, round(width * 0.042))
    font = ImageFont.truetype(font_path, font_size)

    spacing = max(2, round(font_size * 0.18))

    text_width, text_height = _measure_spaced_text(
        draw,
        brand,
        font,
        spacing,
    )

    x = (width - text_width) // 2
    y = height - text_height - round(height * 0.08)

    edge_width = max(1, round(font_size * 0.045))
    shadow_offset = max(1, round(font_size * 0.055))

    _draw_spaced_text(
        draw,
        (x + shadow_offset, y + shadow_offset),
        brand,
        font,
        spacing,
        fill=(0, 0, 0, 120),
        stroke_width=edge_width,
        stroke_fill=(0, 0, 0, 150),
    )

    _draw_spaced_text(
        draw,
        (x, y),
        brand,
        font,
        spacing,
        fill=GOLD,
        stroke_width=edge_width,
        stroke_fill=DARK_EDGE,
    )

    return np.asarray(pil_image, dtype=np.uint8)


def _find_font() -> str:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]

    for candidate in candidates:
        if Path(candidate).exists():
            return candidate

    raise FileNotFoundError("No suitable font was found.")


def _measure_spaced_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    spacing: int,
) -> tuple[int, int]:
    widths = [
        draw.textlength(char, font=font)
        for char in text
    ]

    bbox = draw.textbbox((0, 0), text, font=font)
    height = bbox[3] - bbox[1]

    width = round(sum(widths) + spacing * max(0, len(text) - 1))

    return width, height


def _draw_spaced_text(
    draw: ImageDraw.ImageDraw,
    position: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    spacing: int,
    fill: tuple[int, int, int, int],
    stroke_width: int,
    stroke_fill: tuple[int, int, int, int],
) -> None:
    x, y = position

    for char in text:
        draw.text(
            (x, y),
            char,
            font=font,
            fill=fill,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill,
        )

        x += round(draw.textlength(char, font=font)) + spacing
