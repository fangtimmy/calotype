import numpy as np

from photolab.color import (
    linear_to_srgb,
    lstar_to_luminance,
    luminance,
    luminance_to_lstar,
    srgb_to_linear,
    white_balance_gains,
)
from photolab.edit import Edit


def test_srgb_roundtrip():
    values = np.linspace(0.0, 1.0, 10_001, dtype=np.float32)
    assert np.max(np.abs(linear_to_srgb(srgb_to_linear(values)) - values)) < 1e-6


def test_lstar_roundtrip():
    values = np.linspace(0.0, 1.0, 10_001, dtype=np.float32)
    assert np.max(np.abs(lstar_to_luminance(luminance_to_lstar(values)) - values)) < 1e-6


def test_white_balance_identity():
    assert np.allclose(white_balance_gains(Edit().white_balance), 1.0)


def test_temperature_direction():
    warm = Edit.model_validate({"white_balance": {"temperature": 50}}).white_balance
    cool = Edit.model_validate({"white_balance": {"temperature": -50}}).white_balance
    warm_gains = white_balance_gains(warm)
    cool_gains = white_balance_gains(cool)
    assert warm_gains[0] > warm_gains[2]
    assert cool_gains[2] > cool_gains[0]
    assert abs(float(luminance(warm_gains)) - 1.0) < 1e-4


def test_tint_direction():
    magenta = Edit.model_validate({"white_balance": {"tint": 50}}).white_balance
    green = Edit.model_validate({"white_balance": {"tint": -50}}).white_balance
    assert white_balance_gains(magenta)[1] < 1.0
    assert white_balance_gains(green)[1] > 1.0
