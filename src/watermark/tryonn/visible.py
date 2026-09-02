from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_BRAND = "TRYONN"


@dataclass(frozen=True)
class VisibleWatermarkConfig:
    """Visual configuration for the TRYONN wordmark."""

    gold: tuple[int, int, int, int] = (212, 175, 55, 220)
    edge: tuple[int, int, int, int] = (0, 0, 0, 150)

    font_scale: float = 0.042
    letter_spacing: float = 0.18

    bottom_margin: float = 0.08

    edge_scale: float = 0.045
    shadow_scale: float = 0.055


def apply_visible_watermark(
    image: np.ndarray,
    brand: str = DEFAULT_BRAND,
    config: VisibleWatermarkConfig | None = None,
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

    if config is None:
        config = VisibleWatermarkConfig()

    _validate_config(config)

    pil_image = Image.fromarray(image).convert(
        "RGBA" if image.shape[2] == 4 else "RGB"
    )

    draw = ImageDraw.Draw(pil_image, "RGBA")

    height, width = image.shape[:2]

    font_path = _find_font()
    font_size = max(20, round(width * config.font_scale))
    font = ImageFont.truetype(font_path, font_size)

    spacing = max(
        2,
        round(font_size * config.letter_spacing),
    )

    text_width, text_height = _measure_spaced_text(
        draw,
        brand,
        font,
        spacing,
    )

    x = (width - text_width) // 2
    y = height - text_height - round(
        height * config.bottom_margin
    )

    edge_width = max(
        1,
        round(font_size * config.edge_scale),
    )

    shadow_offset = max(
        1,
        round(font_size * config.shadow_scale),
    )

    _draw_spaced_text(
        draw,
        (x + shadow_offset, y + shadow_offset),
        brand,
        font,
        spacing,
        fill=(0, 0, 0, 120),
        stroke_width=edge_width,
        stroke_fill=config.edge,
    )

    _draw_spaced_text(
        draw,
        (x, y),
        brand,
        font,
        spacing,
        fill=config.gold,
        stroke_width=edge_width,
        stroke_fill=config.edge,
    )

    return np.asarray(pil_image, dtype=np.uint8)


def _validate_config(config: VisibleWatermarkConfig) -> None:
    if config.font_scale <= 0:
        raise ValueError("font_scale must be positive.")

    if config.letter_spacing < 0:
        raise ValueError("letter_spacing must not be negative.")

    if not 0 <= config.bottom_margin < 1:
        raise ValueError(
            "bottom_margin must be in the range [0, 1)."
        )

    if config.edge_scale < 0:
        raise ValueError("edge_scale must not be negative.")

    if config.shadow_scale < 0:
        raise ValueError("shadow_scale must not be negative.")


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

    width = round(
        sum(widths) + spacing * max(0, len(text) - 1)
    )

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

        x += round(
            draw.textlength(char, font=font)
        ) + spacing
