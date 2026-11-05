from __future__ import annotations

import numpy as np

from ..color import (
    gaussian_mask,
    hsv_to_rgb,
    hue_rgb,
    linear_to_srgb,
    rgb_to_hsv,
    rgb_to_lstar,
    smoothstep,
    srgb_to_linear,
)
from ..edit import ColorGrading, ColorMixer, Presence

BAND_CENTERS = {
    "red": 0.0,
    "orange": 30.0,
    "yellow": 60.0,
    "green": 120.0,
    "aqua": 180.0,
    "blue": 240.0,
    "purple": 280.0,
    "magenta": 320.0,
}
BAND_SIGMA = 28.0
TABLE_SIZE = 720


def _hsl_identity(mixer: ColorMixer) -> bool:
    return all(
        band.hue == 0 and band.saturation == 0 and band.luminance == 0
        for band in (
            mixer.red,
            mixer.orange,
            mixer.yellow,
            mixer.green,
            mixer.aqua,
            mixer.blue,
            mixer.purple,
            mixer.magenta,
        )
    )


def _grading_identity(grading: ColorGrading) -> bool:
    return all(
        zone.saturation == 0 and zone.luminance == 0
        for zone in (grading.shadows, grading.midtones, grading.highlights)
    )


def _color_identity(presence: Presence, mixer: ColorMixer, grading: ColorGrading) -> bool:
    return (
        presence.vibrance == 0
        and presence.saturation == 0
        and presence.brilliance == 0
        and _hsl_identity(mixer)
        and _grading_identity(grading)
    )


def _band_tables(mixer: ColorMixer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axis = np.linspace(0.0, 360.0, TABLE_SIZE, endpoint=False, dtype=np.float32)
    hue_shift = np.zeros(TABLE_SIZE, dtype=np.float32)
    sat_factor = np.ones(TABLE_SIZE, dtype=np.float32)
    lum_factor = np.ones(TABLE_SIZE, dtype=np.float32)
    for name, center in BAND_CENTERS.items():
        band = getattr(mixer, name)
        if band.hue == 0 and band.saturation == 0 and band.luminance == 0:
            continue
        distance = np.abs(((axis - center + 180.0) % 360.0) - 180.0)
        weight = np.exp(-0.5 * (distance / BAND_SIGMA) ** 2).astype(np.float32)
        hue_shift += weight * (band.hue / 100.0 * 40.0)
        sat_factor += weight * (band.saturation / 100.0 * 0.8)
        lum_factor += weight * (band.luminance / 100.0 * 0.5)
    np.clip(sat_factor, 0.05, 2.5, out=sat_factor)
    np.clip(lum_factor, 0.4, 2.0, out=lum_factor)
    return hue_shift, sat_factor, lum_factor


def _apply_grading(gamma: np.ndarray, grading: ColorGrading, lstar: np.ndarray) -> np.ndarray:
    if _grading_identity(grading):
        return gamma
    shift = grading.balance / 100.0 * 12.0
    sigma = 18.0 + grading.blending / 100.0 * 12.0
    axis = np.linspace(0.0, 100.0, 1024, dtype=np.float32)
    lut_shadows = gaussian_mask(axis, 22.0 + shift, sigma)
    lut_midtones = gaussian_mask(axis, 50.0 + shift, sigma + 4.0)
    lut_highlights = gaussian_mask(axis, 78.0 + shift, sigma)
    index = np.clip((lstar * (1023.0 / 100.0)).astype(np.int32), 0, 1023)
    m_shadows = np.take(lut_shadows, index)
    m_midtones = np.take(lut_midtones, index)
    m_highlights = np.take(lut_highlights, index)
    total = np.maximum(m_shadows + m_midtones + m_highlights, 1e-6)
    m_shadows /= total
    m_midtones /= total
    m_highlights /= total

    result = gamma
    for mask, zone in (
        (m_shadows, grading.shadows),
        (m_midtones, grading.midtones),
        (m_highlights, grading.highlights),
    ):
        if zone.saturation:
            tint = hue_rgb(zone.hue, zone.saturation / 100.0)
            strength = zone.saturation / 100.0 * 0.35
            weight = (mask * strength)[..., None]
            result = result * (1.0 - weight) + tint * weight
        if zone.luminance:
            weight = (mask * (zone.luminance / 100.0 * 0.25))[..., None]
            result = result * (1.0 + weight)
    return np.clip(result, 0.0, 1.0)


def apply_color(
    rgb: np.ndarray,
    presence: Presence,
    mixer: ColorMixer,
    grading: ColorGrading,
) -> np.ndarray:
    if _color_identity(presence, mixer, grading):
        return rgb

    gamma = linear_to_srgb(rgb)
    lstar = rgb_to_lstar(rgb) if not _grading_identity(grading) else None
    hsv = rgb_to_hsv(gamma)
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    if not _hsl_identity(mixer):
        hue_shift, sat_factor, lum_factor = _band_tables(mixer)
        index = np.clip((hue / 360.0 * TABLE_SIZE).astype(np.int32), 0, TABLE_SIZE - 1)
        weight = smoothstep(0.04, 0.20, saturation)
        hue = (hue + np.take(hue_shift, index) * weight) % 360.0
        saturation = np.clip(
            saturation * (1.0 + (np.take(sat_factor, index) - 1.0) * weight),
            0.0,
            1.0,
        )
        value = np.clip(
            value * (1.0 + (np.take(lum_factor, index) - 1.0) * weight),
            0.0,
            1.0,
        )

    vibrance = (presence.vibrance + presence.brilliance * 0.25) / 100.0
    if vibrance > 0:
        saturation = saturation + vibrance * (1.0 - saturation) * 0.5
    elif vibrance < 0:
        saturation = saturation * (1.0 + vibrance * 0.5)
    if presence.saturation:
        saturation = saturation * (1.0 + presence.saturation / 100.0)
    saturation = np.clip(saturation, 0.0, 1.0)

    hsv[..., 0] = hue
    hsv[..., 1] = saturation
    hsv[..., 2] = value
    gamma = hsv_to_rgb(hsv)
    if lstar is not None:
        gamma = _apply_grading(gamma, grading, lstar)
    return np.clip(srgb_to_linear(gamma), 0.0, 1.0)
