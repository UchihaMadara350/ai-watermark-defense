from watermark.config import EmbedConfig
from watermark.tryonn.profile import (
    TRYONN_PARITY_SYMBOLS,
    default_embed_config,
)


def test_tryonn_parity_symbols():
    assert TRYONN_PARITY_SYMBOLS == 16


def test_default_tryonn_config():
    config = default_embed_config()

    assert isinstance(config, EmbedConfig)
    assert config.block_size == 8
    assert config.coefficient_a == (1, 5)
    assert config.coefficient_b == (1, 1)
    assert config.alpha == 2.10
    assert config.density == 0.125
    assert config.quantization_table is None
