from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

from .color import linear_to_srgb, luminance, srgb_to_linear


@dataclass(frozen=True)
class LoadedImage:
    rgb: np.ndarray
    source: Path
    exif: bytes | None
    icc_profile: bytes | None

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height


def _srgb_profile_bytes() -> bytes:
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    return profile.tobytes()


def _convert_to_srgb(image: Image.Image) -> Image.Image:
    icc = image.info.get("icc_profile")
    if not icc:
        return image
    try:
        source = ImageCms.ImageCmsProfile(BytesIO(icc))
        description = ImageCms.getProfileDescription(source).strip()
        if "srgb" in description.lower():
            return image
        target = ImageCms.createProfile("sRGB")
        return ImageCms.profileToProfile(image, source, target, outputMode="RGB")
    except Exception:
        return image


def load_image(path: str | Path) -> LoadedImage:
    path = Path(path).expanduser().resolve()
    with Image.open(path) as opened:
        opened.load()
        raw_exif = opened.info.get("exif")
        raw_icc = opened.info.get("icc_profile")
        orientation = opened.getexif().get(0x0112, 1)
        image = ImageOps.exif_transpose(opened)
        if raw_icc:
            image.info["icc_profile"] = raw_icc
        image = _convert_to_srgb(image)
        if image.mode != "RGB":
            image = image.convert("RGB")
        array = np.asarray(image, dtype=np.float32) / 255.0
        linear = srgb_to_linear(array)
        exif = raw_exif
        if orientation != 1:
            normalized = image.getexif()
            normalized[0x0112] = 1
            exif = normalized.tobytes()
        return LoadedImage(
            rgb=np.ascontiguousarray(linear),
            source=path,
            exif=exif,
            icc_profile=_srgb_profile_bytes(),
        )


def resize_linear(rgb: np.ndarray, long_edge: int) -> np.ndarray:
    height, width = rgb.shape[:2]
    if max(height, width) <= long_edge:
        return rgb
    scale = long_edge / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def to_gamma8(rgb: np.ndarray, *, dither: bool = True, seed: int = 42) -> np.ndarray:
    gamma = linear_to_srgb(rgb)
    if dither:
        rng = np.random.default_rng(seed)
        gamma = gamma + rng.uniform(-0.5 / 255.0, 0.5 / 255.0, gamma.shape).astype(np.float32)
    return np.clip(gamma * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _output_sharpen(gamma: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return gamma
    lum = (0.2126 * gamma[..., 0] + 0.7152 * gamma[..., 1] + 0.0722 * gamma[..., 2]).astype(
        np.float32
    )
    blurred = cv2.GaussianBlur(lum, (0, 0), 0.8)
    detail = lum - blurred
    return np.clip(gamma + (detail * (amount / 100.0) * 0.6)[..., None], 0.0, 1.0)


def encode_jpeg(
    rgb: np.ndarray,
    *,
    quality: int = 90,
    max_size: int | None = None,
    output_sharpen: float = 0.0,
    dither: bool = True,
) -> bytes:
    gamma = linear_to_srgb(rgb)
    if output_sharpen:
        gamma = _output_sharpen(gamma, output_sharpen)
    if max_size is not None:
        height, width = gamma.shape[:2]
        if max(height, width) > max_size:
            scale = max_size / max(height, width)
            gamma = cv2.resize(
                gamma,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
    if dither:
        rng = np.random.default_rng(42)
        gamma = gamma + rng.uniform(-0.5 / 255.0, 0.5 / 255.0, gamma.shape).astype(np.float32)
    array = np.clip(gamma * 255.0 + 0.5, 0, 255).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(array, "RGB").save(
        buffer,
        format="JPEG",
        quality=quality,
        subsampling=0,
        optimize=True,
    )
    return buffer.getvalue()


def save_image(
    rgb: np.ndarray,
    path: str | Path,
    *,
    quality: int = 95,
    max_size: int | None = None,
    output_sharpen: float = 0.0,
    exif: bytes | None = None,
    icc_profile: bytes | None = None,
    dither: bool = True,
) -> Path:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    gamma = linear_to_srgb(rgb)
    if output_sharpen:
        gamma = _output_sharpen(gamma, output_sharpen)
    if max_size is not None:
        height, width = gamma.shape[:2]
        if max(height, width) > max_size:
            scale = max_size / max(height, width)
            gamma = cv2.resize(
                gamma,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
    if dither:
        rng = np.random.default_rng(42)
        gamma = gamma + rng.uniform(-0.5 / 255.0, 0.5 / 255.0, gamma.shape).astype(np.float32)
    array = np.clip(gamma * 255.0 + 0.5, 0, 255).astype(np.uint8)
    image = Image.fromarray(array, "RGB")
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        kwargs: dict[str, object] = {
            "quality": quality,
            "subsampling": 0,
            "optimize": True,
        }
        if exif:
            kwargs["exif"] = exif
        if icc_profile:
            kwargs["icc_profile"] = icc_profile
        image.save(path, format="JPEG", **kwargs)
    elif suffix == ".png":
        image.save(path, format="PNG", optimize=True)
    else:
        raise ValueError(f"不支持的输出格式: {path.suffix}")
    return path


def save_proxy(
    loaded: LoadedImage,
    path: str | Path,
    *,
    long_edge: int = 1600,
    quality: int = 88,
) -> Path:
    proxy = resize_linear(loaded.rgb, long_edge)
    return save_image(proxy, path, quality=quality, dither=False)


def proxy_rgb(loaded: LoadedImage, *, long_edge: int = 1600) -> np.ndarray:
    return np.ascontiguousarray(resize_linear(loaded.rgb, long_edge))


def proxy_jpeg(loaded: LoadedImage, *, long_edge: int = 1600, quality: int = 88) -> bytes:
    return encode_jpeg(proxy_rgb(loaded, long_edge=long_edge), quality=quality, dither=False)


def make_before_after(
    before: LoadedImage,
    after_rgb: np.ndarray,
    path: str | Path,
    *,
    long_edge: int = 1800,
    gap: int = 12,
) -> Path:
    left = resize_linear(before.rgb, long_edge)
    right = resize_linear(after_rgb, long_edge)
    height = min(left.shape[0], right.shape[0])
    width = min(left.shape[1], right.shape[1])
    left = cv2.resize(left, (width, height), interpolation=cv2.INTER_AREA)
    right = cv2.resize(right, (width, height), interpolation=cv2.INTER_AREA)
    canvas = np.ones((height, width * 2 + gap, 3), dtype=np.float32) * 0.04
    canvas[:, :width] = left
    canvas[:, width + gap :] = right
    return save_image(canvas, path, quality=92, dither=False)


def image_stats(rgb: np.ndarray) -> dict[str, object]:
    gamma = linear_to_srgb(rgb)
    lum_linear = luminance(rgb)
    lum = luminance(gamma)
    height, width = gamma.shape[:2]
    stride = max(1, int(np.sqrt(height * width / 250_000)))
    sample = np.ascontiguousarray(gamma[::stride, ::stride])
    mx = sample.max(axis=2)
    mn = sample.min(axis=2)
    saturation = np.divide(
        mx - mn,
        np.maximum(mx, 1e-6),
        out=np.zeros_like(mx),
        where=mx > 0,
    )
    hsv = cv2.cvtColor(sample, cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0]
    saturated = (hsv[..., 1] > 0.15) & (hsv[..., 2] > 0.05)
    bins, _ = np.histogram(hue[saturated], bins=12, range=(0, 360))
    total = int(bins.sum())
    hue_hist = {
        f"{i * 30}-{i * 30 + 30}": round(float(bins[i]) / total * 100, 1) if total else 0.0
        for i in range(12)
    }
    gray = sample.mean(axis=2)
    shadow = sample[gray < np.percentile(gray, 20)]
    high = sample[gray > np.percentile(gray, 80)]
    return {
        "width": width,
        "height": height,
        "megapixels": round(width * height / 1_000_000, 1),
        "luminance": {
            "mean": round(float(lum_linear.mean()), 4),
            "median": round(float(np.median(lum_linear)), 4),
            "p1": round(float(np.percentile(lum_linear, 1)), 4),
            "p5": round(float(np.percentile(lum_linear, 5)), 4),
            "p95": round(float(np.percentile(lum_linear, 95)), 4),
            "p99": round(float(np.percentile(lum_linear, 99)), 4),
        },
        "channels": {
            name: {
                "mean": round(float(gamma[..., i].mean()), 4),
                "median": round(float(np.median(gamma[..., i])), 4),
                "clip_low_pct": round(float((gamma[..., i] < 0.004).mean() * 100), 2),
                "clip_high_pct": round(float((gamma[..., i] > 0.996).mean() * 100), 2),
            }
            for i, name in enumerate("RGB")
        },
        "saturation": {
            "mean": round(float(saturation.mean()), 4),
            "p50": round(float(np.percentile(saturation, 50)), 4),
            "p90": round(float(np.percentile(saturation, 90)), 4),
            "p99": round(float(np.percentile(saturation, 99)), 4),
        },
        "white_balance": {
            "gray_world_rgb": [round(float(v), 4) for v in sample.reshape(-1, 3).mean(axis=0)],
            "shadow_rgb": [round(float(v), 4) for v in shadow.mean(axis=0)]
            if len(shadow)
            else None,
            "highlight_rgb": [round(float(v), 4) for v in high.mean(axis=0)] if len(high) else None,
        },
        "hue_histogram_pct": hue_hist,
        "detail": {
            "mean_abs_gradient": round(
                float(
                    0.5
                    * (np.abs(np.diff(lum, axis=1)).mean() + np.abs(np.diff(lum, axis=0)).mean())
                ),
                5,
            )
        },
    }
