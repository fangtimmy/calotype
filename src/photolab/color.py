from __future__ import annotations

import warnings

import cv2
import numpy as np

warnings.filterwarnings("ignore", message=".*Matplotlib.*")
import colour  # noqa: E402

from .edit import WhiteBalance  # noqa: E402

LUMA_WEIGHTS = np.array([0.2126729, 0.7151522, 0.0721750], dtype=np.float32)
BASE_CCT = 6500.0
TEMP_MIRED_RANGE = 60.0
TINT_GAIN_RANGE = 0.04


def srgb_to_linear(value: np.ndarray) -> np.ndarray:
    value = np.clip(np.asarray(value, dtype=np.float32), 0.0, 1.0)
    return np.where(
        value <= 0.04045,
        value / 12.92,
        ((value + 0.055) / 1.055) ** 2.4,
    ).astype(np.float32)


def linear_to_srgb(value: np.ndarray) -> np.ndarray:
    value = np.clip(np.asarray(value, dtype=np.float32), 0.0, 1.0)
    return np.where(
        value <= 0.0031308,
        value * 12.92,
        1.055 * np.power(value, 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def luminance(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb)
    if rgb.dtype != np.float32:
        rgb = rgb.astype(np.float32, copy=False)
    return np.einsum("...c,c->...", rgb, LUMA_WEIGHTS)


def luminance_to_lstar(y: np.ndarray) -> np.ndarray:
    y = np.clip(np.asarray(y, dtype=np.float32), 0.0, 1.0)
    return np.where(
        y > 0.008856,
        116.0 * np.cbrt(y) - 16.0,
        903.3 * y,
    ).astype(np.float32)


def lstar_to_luminance(lstar: np.ndarray) -> np.ndarray:
    lstar = np.clip(np.asarray(lstar, dtype=np.float32), 0.0, 100.0)
    return np.where(
        lstar > 8.0,
        ((lstar + 16.0) / 116.0) ** 3,
        lstar / 903.3,
    ).astype(np.float32)


def rgb_to_lstar(rgb: np.ndarray) -> np.ndarray:
    return luminance_to_lstar(luminance(rgb))


def scale_to_lstar(rgb: np.ndarray, lstar_new: np.ndarray) -> np.ndarray:
    y = luminance(rgb)
    y_new = lstar_to_luminance(lstar_new)
    scale = np.divide(
        y_new,
        y,
        out=np.zeros_like(y_new, dtype=np.float32),
        where=y > 1e-7,
    )
    np.clip(scale, 0.0, 16.0, out=scale)
    return rgb * scale[..., None]


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    if edge0 == edge1:
        return (x >= edge0).astype(np.float32)
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gaussian_mask(x: np.ndarray, center: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - center) / sigma) ** 2).astype(np.float32)


def _white_rgb_at(cct: float) -> np.ndarray:
    cct = float(np.clip(cct, 2000.0, 20000.0))
    xy = colour.temperature.CCT_to_xy(cct, method="daylight")
    xyz = colour.xy_to_XYZ(xy)
    rgb = np.asarray(colour.XYZ_to_sRGB(xyz), dtype=np.float32).reshape(3)
    return np.clip(rgb, 1e-4, None)


def white_balance_gains(wb: WhiteBalance) -> np.ndarray:
    if wb.temperature == 0 and wb.tint == 0:
        return np.ones(3, dtype=np.float32)

    base_mired = 1_000_000.0 / BASE_CCT
    target_mired = base_mired + wb.temperature / 100.0 * TEMP_MIRED_RANGE
    target_cct = 1_000_000.0 / target_mired
    target = _white_rgb_at(target_cct)
    base = _white_rgb_at(BASE_CCT)
    gains = target / base
    tint = wb.tint / 100.0 * TINT_GAIN_RANGE
    gains *= np.array([1.0 + tint * 0.5, 1.0 - tint, 1.0 + tint * 0.5], dtype=np.float32)
    gains /= max(float(luminance(gains)), 1e-6)
    return np.clip(gains, 0.2, 8.0).astype(np.float32)


def apply_white_balance(rgb: np.ndarray, wb: WhiteBalance) -> np.ndarray:
    if wb.temperature == 0 and wb.tint == 0:
        return rgb
    return rgb * white_balance_gains(wb)


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32, copy=False), cv2.COLOR_RGB2HSV)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(hsv.astype(np.float32, copy=False), cv2.COLOR_HSV2RGB)


def hue_rgb(hue_degrees: float, saturation: float = 1.0) -> np.ndarray:
    hsv = np.array([[[hue_degrees % 360.0, float(saturation), 1.0]]], dtype=np.float32)
    return hsv_to_rgb(hsv).reshape(3)
