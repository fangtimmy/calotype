from __future__ import annotations

import numpy as np

from .color import apply_white_balance
from .edit import Edit
from .io import LoadedImage, resize_linear
from .ops.basic import apply_basic
from .ops.color_ops import apply_color
from .ops.detail import (
    apply_clarity_texture,
    apply_dehaze,
    apply_noise_reduction,
    apply_sharpen,
)
from .ops.effects import apply_effects
from .ops.geometry import apply_geometry


def render(rgb: np.ndarray, edit: Edit) -> np.ndarray:
    if edit.is_identity():
        return rgb.copy()
    image = apply_geometry(rgb, edit.geometry)
    image = apply_white_balance(image, edit.white_balance)
    image = apply_basic(image, edit.basic, edit.presence, edit.tone_curve)
    image = apply_dehaze(image, edit.presence.dehaze)
    image = apply_color(image, edit.presence, edit.color_mixer, edit.color_grading)
    image = apply_clarity_texture(image, edit.presence.clarity, edit.presence.texture)
    image = apply_noise_reduction(
        image,
        edit.detail.nr_luminance,
        edit.detail.nr_chroma,
    )
    image = apply_sharpen(
        image,
        edit.detail.sharpen_amount,
        edit.detail.sharpen_radius,
        edit.detail.sharpen_detail,
        edit.detail.sharpen_masking,
    )
    image = apply_effects(image, edit.effects)
    return np.clip(image, 0.0, 1.0).astype(np.float32, copy=False)


def render_proxy(loaded: LoadedImage, edit: Edit, *, long_edge: int = 1600) -> np.ndarray:
    return render(resize_linear(loaded.rgb, long_edge), edit)
