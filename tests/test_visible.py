import numpy as np
import pytest

from watermark.tryonn.visible import (
    VisibleWatermarkConfig,
    apply_visible_watermark,
)


def test_visible_watermark_changes_rgb_image():
    image = np.full((600, 400, 3), 128, dtype=np.uint8)

    result = apply_visible_watermark(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
    assert not np.array_equal(result, image)


def test_visible_watermark_preserves_rgba_shape():
    image = np.full((600, 400, 4), 128, dtype=np.uint8)
    image[:, :, 3] = 255

    result = apply_visible_watermark(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_custom_configuration_changes_rendering():
    image = np.full((600, 400, 3), 128, dtype=np.uint8)

    default_result = apply_visible_watermark(image)

    custom_config = VisibleWatermarkConfig(
        gold=(255, 215, 0, 255),
        font_scale=0.06,
        letter_spacing=0.30,
        bottom_margin=0.12,
    )

    custom_result = apply_visible_watermark(
        image,
        config=custom_config,
    )

    assert not np.array_equal(
        default_result,
        custom_result,
    )


def test_visible_watermark_rejects_invalid_image():
    image = np.full((600, 400), 128, dtype=np.uint8)

    with pytest.raises(ValueError):
        apply_visible_watermark(image)


def test_visible_watermark_rejects_non_uint8():
    image = np.full((600, 400, 3), 128.0, dtype=np.float32)

    with pytest.raises(ValueError):
        apply_visible_watermark(image)


def test_visible_watermark_rejects_empty_brand():
    image = np.full((600, 400, 3), 128, dtype=np.uint8)

    with pytest.raises(ValueError):
        apply_visible_watermark(image, brand="   ")


@pytest.mark.parametrize(
    "config",
    [
        VisibleWatermarkConfig(font_scale=0),
        VisibleWatermarkConfig(letter_spacing=-1),
        VisibleWatermarkConfig(bottom_margin=-1),
        VisibleWatermarkConfig(bottom_margin=1),
        VisibleWatermarkConfig(edge_scale=-1),
        VisibleWatermarkConfig(shadow_scale=-1),
    ],
)
def test_invalid_configuration_rejected(config):
    image = np.full((600, 400, 3), 128, dtype=np.uint8)

    with pytest.raises(ValueError):
        apply_visible_watermark(
            image,
            config=config,
        )
