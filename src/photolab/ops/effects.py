from __future__ import annotations

import cv2
import numpy as np

from ..color import linear_to_srgb, luminance, rgb_to_lstar, smoothstep, srgb_to_linear
from ..edit import Effects


def apply_vignette(rgb: np.ndarray, effects: Effects) -> np.ndarray:
    if effects.vignette_amount == 0:
        return rgb
    height, width = rgb.shape[:2]
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    radius = np.sqrt(x * x + y * y) * np.float32(0.7071067811865476)
    midpoint = effects.vignette_midpoint / 100.0
    feather = max(0.01, effects.vignette_feather / 100.0)
    mask = smoothstep(midpoint - feather / 2.0, midpoint + feather / 2.0, radius)
    factor = np.float32(1.0) + np.float32(effects.vignette_amount / 100.0 * 0.8) * mask
    if effects.vignette_highlights:
        lstar = rgb_to_lstar(rgb)
        highlights = smoothstep(60.0, 100.0, lstar)
        protection = np.float32(effects.vignette_highlights / 100.0) * highlights
        factor = np.float32(1.0) + (factor - np.float32(1.0)) * (np.float32(1.0) - protection)
    return (rgb * factor[..., None]).astype(np.float32, copy=False)


def apply_grain(rgb: np.ndarray, effects: Effects) -> np.ndarray:
    if effects.grain_amount == 0:
        return rgb
    height, width = rgb.shape[:2]
    size = max(1, int(round(1.0 + effects.grain_size / 100.0 * 6.0)))
    rng = np.random.default_rng(42)
    small = rng.normal(0.0, 1.0, (height // size + 2, width // size + 2)).astype(np.float32)
    noise = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    gamma = linear_to_srgb(rgb)
    light = luminance(gamma)
    modulation = 0.4 + 0.6 * (1.0 - light)
    noise *= (
        effects.grain_amount / 100.0 * 0.035 * (0.5 + effects.grain_roughness / 100.0) * modulation
    )
    gamma = np.clip(gamma + noise[..., None], 0.0, 1.0)
    return np.clip(srgb_to_linear(gamma), 0.0, 1.0)


def apply_effects(rgb: np.ndarray, effects: Effects) -> np.ndarray:
    result = apply_vignette(rgb, effects)
    result = apply_grain(result, effects)
    return result.astype(np.float32, copy=False)
