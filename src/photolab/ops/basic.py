from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..color import gaussian_mask, rgb_to_lstar, scale_to_lstar, smoothstep
from ..edit import BasicTone, ParametricCurve, Presence, ToneCurve

DEFAULT_POINTS = ((0.0, 0.0), (1.0, 1.0))


def _curve_is_identity(curve: ToneCurve) -> bool:
    p = curve.parametric
    return (
        p.shadows == 0
        and p.darks == 0
        and p.lights == 0
        and p.highlights == 0
        and curve.points == DEFAULT_POINTS
    )


def _tone_is_identity(basic: BasicTone, presence: Presence, curve: ToneCurve) -> bool:
    return (
        basic.exposure == 0
        and basic.brightness == 0
        and basic.contrast == 0
        and basic.highlights == 0
        and basic.shadows == 0
        and basic.whites == 0
        and basic.blacks == 0
        and presence.brilliance == 0
        and _curve_is_identity(curve)
    )


def _apply_parametric(lstar: np.ndarray, curve: ParametricCurve) -> np.ndarray:
    if not any((curve.shadows, curve.darks, curve.lights, curve.highlights)):
        return lstar
    result = lstar
    result = result + curve.shadows / 100.0 * 18.0 * gaussian_mask(lstar, 20.0, 15.0)
    result = result + curve.darks / 100.0 * 18.0 * gaussian_mask(lstar, 40.0, 15.0)
    result = result + curve.lights / 100.0 * 18.0 * gaussian_mask(lstar, 60.0, 15.0)
    result = result + curve.highlights / 100.0 * 18.0 * gaussian_mask(lstar, 80.0, 15.0)
    return result


def _apply_point_curve(lstar: np.ndarray, points: tuple[tuple[float, float], ...]) -> np.ndarray:
    if points == DEFAULT_POINTS:
        return lstar
    xs = np.array([p[0] for p in points], dtype=np.float64)
    ys = np.array([p[1] for p in points], dtype=np.float64)
    interpolator = PchipInterpolator(xs, ys, extrapolate=True)
    mapped = interpolator(np.clip(lstar / 100.0, 0.0, 1.0))
    return np.clip(mapped, 0.0, 1.0).astype(np.float32) * 100.0


def tone_transfer(
    lstar: np.ndarray, basic: BasicTone, presence: Presence, curve: ToneCurve
) -> np.ndarray:
    result = lstar.astype(np.float32, copy=True)

    result += basic.shadows / 100.0 * 30.0 * (1.0 - smoothstep(20.0, 60.0, lstar))
    result += basic.highlights / 100.0 * 30.0 * smoothstep(40.0, 80.0, lstar)
    result += basic.blacks / 100.0 * 20.0 * (1.0 - smoothstep(0.0, 40.0, lstar))
    result += basic.whites / 100.0 * 20.0 * smoothstep(60.0, 100.0, lstar)
    result += basic.brightness / 100.0 * 15.0 * gaussian_mask(lstar, 50.0, 25.0)

    contrast = (basic.contrast + presence.brilliance * 0.25) / 100.0
    if contrast:
        x = np.clip(result / 100.0, 0.0, 1.0)
        s_curve = x * x * (3.0 - 2.0 * x)
        result = (x + contrast * 0.8 * (s_curve - x)) * 100.0

    result = _apply_parametric(result, curve.parametric)
    result = _apply_point_curve(result, curve.points)
    np.clip(result, 0.0, 100.0, out=result)
    return result.astype(np.float32)


def apply_basic(
    rgb: np.ndarray,
    basic: BasicTone,
    presence: Presence,
    curve: ToneCurve,
) -> np.ndarray:
    if _tone_is_identity(basic, presence, curve):
        return rgb
    image = rgb
    if basic.exposure:
        image = image * np.float32(2.0**basic.exposure)
    if (
        basic.shadows == 0
        and basic.highlights == 0
        and basic.blacks == 0
        and basic.whites == 0
        and basic.brightness == 0
        and basic.contrast == 0
        and presence.brilliance == 0
        and _curve_is_identity(curve)
    ):
        return image
    lstar = rgb_to_lstar(image)
    mapped = tone_transfer(lstar, basic, presence, curve)
    result = scale_to_lstar(image, mapped)
    return np.clip(result, 0.0, None)
