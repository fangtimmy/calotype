from __future__ import annotations

import cv2
import numpy as np

from ..color import linear_to_srgb, rgb_to_lstar, scale_to_lstar, srgb_to_linear


def apply_dehaze(rgb: np.ndarray, amount: float) -> np.ndarray:
    if amount == 0:
        return rgb
    gamma = linear_to_srgb(rgb)
    height, width = gamma.shape[:2]
    dark = gamma.min(axis=2)
    kernel_size = max(5, min(21, int(min(height, width) / 250) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    dark_channel = cv2.erode(dark, kernel)
    sample_step = max(1, int(np.sqrt(height * width / 1_000_000)))
    sample = gamma[::sample_step, ::sample_step].reshape(-1, 3)
    atmosphere = np.percentile(sample, 99.5, axis=0).astype(np.float32)
    atmosphere = np.clip(atmosphere, 0.3, 1.0)

    if amount > 0:
        omega = min(0.95, amount / 100.0 * 0.95)
        transmission = 1.0 - omega * dark_channel / max(float(atmosphere.mean()), 1e-3)
        transmission = np.clip(transmission, 0.15, 1.0)
        gray = cv2.cvtColor(gamma, cv2.COLOR_RGB2GRAY)
        radius = max(6, min(height, width) // 250)
        transmission = cv2.ximgproc.guidedFilter(gray, transmission, radius, 1e-3)
        transmission = np.clip(transmission, 0.15, 1.0)
        recovered = (gamma - atmosphere) / transmission[..., None] + atmosphere
        return np.clip(srgb_to_linear(recovered), 0.0, 1.0)

    haze = min(1.0, -amount / 100.0 * 0.4)
    recovered = gamma * (1.0 - haze) + atmosphere * haze
    return np.clip(srgb_to_linear(recovered), 0.0, 1.0)


def apply_clarity_texture(rgb: np.ndarray, clarity: float, texture: float) -> np.ndarray:
    if clarity == 0 and texture == 0:
        return rgb
    lstar = rgb_to_lstar(rgb)
    height, width = lstar.shape
    min_dim = min(height, width)
    delta = np.zeros_like(lstar)
    if clarity:
        sigma = float(np.clip(min_dim * 0.008, 8.0, 60.0))
        base = cv2.GaussianBlur(lstar, (0, 0), sigma)
        midtone = np.clip(1.0 - np.abs(lstar - 50.0) / 50.0, 0.0, 1.0) ** 0.5
        delta += (lstar - base) * (clarity / 100.0 * 1.2) * midtone
    if texture:
        sigma = float(np.clip(min_dim * 0.002, 2.0, 15.0))
        base = cv2.GaussianBlur(lstar, (0, 0), sigma)
        delta += (lstar - base) * (texture / 100.0 * 0.9)
    mapped = np.clip(lstar + delta, 0.0, 100.0)
    return np.clip(scale_to_lstar(rgb, mapped), 0.0, None)


def apply_noise_reduction(rgb: np.ndarray, luma: float, chroma: float) -> np.ndarray:
    if luma == 0 and chroma == 0:
        return rgb
    gamma = linear_to_srgb(rgb)
    ycc = cv2.cvtColor(gamma, cv2.COLOR_RGB2YCrCb)
    if luma:
        y = ycc[..., 0]
        eps = (luma / 100.0) ** 2 * 0.02 + 1e-4
        ycc[..., 0] = cv2.ximgproc.guidedFilter(y, y, 3, eps)
    if chroma:
        sigma = 1.0 + chroma / 100.0 * 5.0
        ycc[..., 1] = cv2.GaussianBlur(ycc[..., 1], (0, 0), sigma)
        ycc[..., 2] = cv2.GaussianBlur(ycc[..., 2], (0, 0), sigma)
    result = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    return np.clip(srgb_to_linear(result), 0.0, 1.0)


def apply_sharpen(
    rgb: np.ndarray,
    amount: float,
    radius: float,
    detail: float,
    masking: float,
) -> np.ndarray:
    if amount == 0:
        return rgb
    lstar = rgb_to_lstar(rgb)
    height, width = lstar.shape
    radius_px = float(np.clip(radius * min(height, width) / 3000.0, 0.4, 4.0))
    base = cv2.GaussianBlur(lstar, (0, 0), radius_px)
    high = lstar - base
    detail_factor = 0.6 + detail / 100.0 * 0.8
    delta = high * (amount / 100.0 * 1.2 * detail_factor)
    if masking:
        gradient = cv2.magnitude(
            cv2.Sobel(lstar, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(lstar, cv2.CV_32F, 0, 1, ksize=3),
        )
        percentile = 30.0 + masking * 0.5
        threshold = float(np.percentile(gradient, percentile))
        edge_mask = np.clip(
            (gradient - threshold) / max(threshold * 2.0, 1e-6),
            0.0,
            1.0,
        )
        delta *= edge_mask
    mapped = np.clip(lstar + delta, 0.0, 100.0)
    return np.clip(scale_to_lstar(rgb, mapped), 0.0, None)
