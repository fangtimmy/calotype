from pathlib import Path

import numpy as np

from photolab import Edit, image_stats, load_image, save_image
from photolab.presets import load_preset, save_preset


def smooth_image(height: int = 48, width: int = 64) -> np.ndarray:
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
    return np.concatenate(
        [
            0.1 + 0.7 * x * np.ones_like(y),
            0.1 + 0.7 * y * np.ones_like(x),
            0.1 + 0.7 * (1.0 - x) * np.ones_like(y),
        ],
        axis=2,
    ).astype(np.float32)


def test_jpeg_roundtrip(tmp_path: Path):
    image = smooth_image()
    path = save_image(image, tmp_path / "test.jpg", quality=95, dither=False)
    loaded = load_image(path)
    assert loaded.size == (image.shape[1], image.shape[0])
    assert loaded.icc_profile is not None
    assert np.mean(np.abs(loaded.rgb - image)) < 0.01


def test_stats_shape(tmp_path: Path):
    image = smooth_image()
    stats = image_stats(image)
    assert stats["width"] == 64
    assert stats["height"] == 48
    assert "luminance" in stats
    assert "hue_histogram_pct" in stats


def test_preset_roundtrip(tmp_path: Path):
    edit = Edit.model_validate(
        {
            "basic": {"exposure": 0.2, "shadows": 10},
            "presence": {"vibrance": 12},
            "color_mixer": {"orange": {"saturation": 8}},
        }
    )
    path = save_preset(edit, tmp_path / "preset.json")
    assert load_preset(path) == edit
