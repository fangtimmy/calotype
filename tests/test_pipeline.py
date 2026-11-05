import numpy as np

from photolab import Edit, render
from photolab.color import linear_to_srgb, luminance


def gradient_image(height: int = 64, width: int = 96) -> np.ndarray:
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
    return np.concatenate(
        [
            x * np.ones_like(y),
            y * np.ones_like(x),
            (1.0 - x) * np.ones_like(y),
        ],
        axis=2,
    ).astype(np.float32)


def test_identity_render_is_exact():
    image = gradient_image()
    assert np.array_equal(render(image, Edit()), image)


def test_exposure_is_linear():
    image = gradient_image() * 0.1
    edit = Edit.model_validate({"basic": {"exposure": 1.0}})
    result = render(image, edit)
    assert np.isclose(luminance(result).mean(), luminance(image).mean() * 2.0, rtol=0.01)


def test_hsl_does_not_tint_neutral_pixels():
    gray = np.full((32, 32, 3), 0.2, dtype=np.float32)
    edit = Edit.model_validate(
        {
            "color_mixer": {
                "green": {"hue": 50, "saturation": -50, "luminance": 50},
                "yellow": {"hue": -50, "saturation": 50, "luminance": -50},
            }
        }
    )
    result = render(gray, edit)
    assert np.max(np.abs(result - gray)) < 1e-3


def test_hsl_band_isolation():
    image = np.zeros((32, 64, 3), dtype=np.float32)
    image[:, :32] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    image[:, 32:] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    edit = Edit.model_validate(
        {"color_mixer": {"red": {"hue": 30, "saturation": -50, "luminance": 20}}}
    )
    result = render(image, edit)
    assert np.max(np.abs(result[:, 32:] - image[:, 32:])) < 1e-3
    assert np.max(np.abs(result[:, :32] - image[:, :32])) > 0.01


def test_crop_changes_dimensions():
    image = gradient_image(64, 96)
    edit = Edit.model_validate({"geometry": {"crop": [0.25, 0.25, 0.75, 0.75]}})
    result = render(image, edit)
    assert result.shape[:2] == (32, 48)


def test_extreme_parameters_remain_finite():
    image = gradient_image(48, 64)
    edit = Edit.model_validate(
        {
            "white_balance": {"temperature": 100, "tint": -100},
            "basic": {
                "exposure": 2,
                "brightness": 100,
                "contrast": 100,
                "highlights": -100,
                "shadows": 100,
                "whites": 100,
                "blacks": -100,
            },
            "presence": {
                "texture": 100,
                "clarity": 100,
                "dehaze": 100,
                "vibrance": 100,
                "saturation": 100,
                "brilliance": 100,
            },
            "color_grading": {
                "shadows": {"hue": 200, "saturation": 100},
                "highlights": {"hue": 40, "saturation": 100},
            },
            "detail": {
                "sharpen_amount": 150,
                "sharpen_masking": 100,
                "nr_luminance": 100,
                "nr_chroma": 100,
            },
            "effects": {
                "vignette_amount": -100,
                "grain_amount": 100,
            },
        }
    )
    result = render(image, edit)
    assert np.isfinite(result).all()
    assert result.min() >= 0.0 and result.max() <= 1.0


def test_output_stays_in_gamut_for_moderate_edits():
    image = gradient_image(64, 96)
    edit = Edit.model_validate(
        {
            "basic": {"exposure": 0.1, "contrast": 10, "highlights": -20, "shadows": 10},
            "presence": {"dehaze": 15, "clarity": 10, "texture": 5, "vibrance": 15},
            "detail": {"sharpen_amount": 40, "sharpen_masking": 40},
            "effects": {"vignette_amount": -10},
        }
    )
    result = render(image, edit)
    gamma = linear_to_srgb(result)
    assert np.isfinite(gamma).all()
    assert gamma.min() >= 0.0 and gamma.max() <= 1.0
