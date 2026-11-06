from pathlib import Path

import calotype as ct
import numpy as np
import pytest


def test_synthetic_render_and_save(tmp_path: Path) -> None:
    with ct.Engine() as engine:
        assert engine.adapter_info["backend"]
        assert engine.capabilities.max_texture_dimension_2d > 0

        graph = ct.Graph()
        source = graph.synthetic_pattern(width=320, height=200)
        exposed = graph.exposure(source, ev=0.5)
        output = graph.output(exposed, color_space="srgb")

        result = engine.render(output, long_edge=160)
        path = tmp_path / "preview.png"
        result.save(path)

        assert (result.width, result.height) == (160, 100)
        assert result.color_space == "srgb"
        assert result.render_time_ms >= 0
        diagnostics = result.diagnostics
        assert (diagnostics.definition_width, diagnostics.definition_height) == (320, 200)
        assert (diagnostics.execution_width, diagnostics.execution_height) == (160, 100)
        assert diagnostics.resampling_policy == "procedural"
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert b"iCCP" in path.read_bytes()


def test_render_diagnostics_identify_no_resampling_for_full_resolution() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=320, height=200)
        result = engine.render(graph.output(source))

        diagnostics = result.diagnostics
        assert (diagnostics.definition_width, diagnostics.definition_height) == (320, 200)
        assert (diagnostics.execution_width, diagnostics.execution_height) == (320, 200)
        assert diagnostics.resampling_policy == "none"


def test_image_beyond_adapter_texture_limit_is_a_typed_error() -> None:
    with ct.Engine() as engine:
        limit = engine.capabilities.max_texture_dimension_2d
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=limit + 1, height=2)
        output = graph.output(source)

        with pytest.raises(ct.ImageTooLargeError, match="maximum texture dimension"):
            engine.render(output)

        assert issubclass(ct.ImageTooLargeError, ct.CapabilityError)


def test_render_statistics_and_numpy_view() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        result = engine.render(graph.output(graph.synthetic_pattern(width=320, height=200)))

        stats = result.stats
        assert (stats.width, stats.height) == (320, 200)
        assert stats.color_space == "srgb"
        assert all(low <= high for low, high in zip(stats.channel_min, stats.channel_max))
        assert 0.0 < stats.mean_luminance < 10.0
        assert 0.0 <= stats.low_clipping_percent <= 100.0
        assert 0.0 <= stats.high_clipping_percent <= 100.0

        view = result.to_numpy(max_edge=160)
        assert view.shape == (100, 160, 3)
        assert view.dtype == np.uint8
        assert view.flags.writeable

        with pytest.raises(ValueError, match="max_edge"):
            result.to_numpy(max_edge=0)


def test_direct_output_branching_and_jpeg(tmp_path: Path) -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=240, height=160)

        direct = graph.output(source, color_space="srgb")
        dark = graph.output(graph.exposure(source, ev=-1.0), color_space="srgb")
        bright = graph.output(graph.exposure(source, ev=1.0), color_space="display-p3")

        direct_result = engine.render(direct)
        dark_result = engine.render(dark, long_edge=120)
        bright_result = engine.render(bright, long_edge=120)

        assert (direct_result.width, direct_result.height) == (240, 160)
        assert (dark_result.width, dark_result.height) == (120, 80)
        assert bright_result.color_space == "display-p3"

        dark_path = tmp_path / "dark.jpg"
        bright_path = tmp_path / "bright.jpg"
        dark_result.save(dark_path, quality=88)
        bright_result.save(bright_path, quality=88)
        assert dark_path.read_bytes().startswith(b"\xff\xd8\xff")
        assert b"ICC_PROFILE" in bright_path.read_bytes()
        assert bright_path.read_bytes() != dark_path.read_bytes()


def test_invalid_graph_inputs_fail_at_the_boundary() -> None:
    graph = ct.Graph()
    source = graph.synthetic_pattern(width=32, height=24)

    with pytest.raises(ValueError, match="unsupported output color space"):
        graph.output(source, color_space="adobe-rgb")

    other_graph = ct.Graph()
    other_source = other_graph.synthetic_pattern(width=32, height=24)
    with pytest.raises(ValueError, match="different graph"):
        graph.exposure(other_source, ev=0.0)

    with pytest.raises(ValueError, match="temperature"):
        graph.white_balance(source, temperature=1000.0)

    with pytest.raises(ValueError, match="saturation amount"):
        graph.saturation(source, amount=-0.1)

    with pytest.raises(ValueError, match="contrast amount"):
        graph.contrast(source, amount=1.1)

    with pytest.raises(ValueError, match="between 2 and 16"):
        graph.log_tone_curve(source, points=[(0.0, 0.0)])

    with pytest.raises(ValueError, match="strictly increasing"):
        graph.log_tone_curve(source, points=[(1.0, 1.0), (1.0, 2.0)])

    with pytest.raises(ValueError, match="black point"):
        graph.black_white_point(source, black_point=-0.1)

    with pytest.raises(ValueError, match="white point"):
        graph.black_white_point(source, black_point=0.5, white_point=0.5)

    with pytest.raises(ValueError, match="strength"):
        graph.three_way_grade(source, shadows_strength=1.1)

    with pytest.raises(ValueError, match="low_ev"):
        graph.luminance_range_mask(source, low_ev=1.0, high_ev=1.0)

    with pytest.raises(ValueError, match="feather_ev"):
        graph.luminance_range_mask(source, feather_ev=-0.1)

    with pytest.raises(ValueError, match="start and end"):
        graph.linear_gradient_mask(source, start_x=0.5, start_y=0.5, end_x=0.5, end_y=0.5)

    with pytest.raises(ValueError, match="radii"):
        graph.radial_mask(source, radius_x=0.0)

    with pytest.raises(ValueError, match="feather"):
        graph.radial_mask(source, feather=1.1)

    with pytest.raises(ValueError, match="hue_range"):
        graph.color_range_mask(source, hue=0.0, hue_range=361.0)

    with pytest.raises(ValueError, match="twice hue_feather"):
        graph.color_range_mask(source, hue=0.0, hue_range=180.0, hue_feather=100.0)

    with pytest.raises(ValueError, match="chroma_min"):
        graph.color_range_mask(source, hue=0.0, chroma_min=0.4)

    with pytest.raises(ValueError, match="chroma_feather"):
        graph.color_range_mask(source, hue=0.0, chroma_feather=-0.1)

    with pytest.raises(ValueError, match="at least one point"):
        graph.brush_mask(source, strokes=[ct.BrushStroke(points=[])])

    with pytest.raises(ValueError, match="radius"):
        graph.brush_mask(
            source,
            strokes=[ct.BrushStroke(points=[(0.5, 0.5)], radius=0.0)],
        )

    with pytest.raises(ValueError, match="hardness"):
        graph.brush_mask(
            source,
            strokes=[ct.BrushStroke(points=[(0.5, 0.5)], hardness=1.1)],
        )

    with pytest.raises(ValueError, match="flow"):
        graph.brush_mask(
            source,
            strokes=[ct.BrushStroke(points=[(0.5, 0.5)], flow=-0.1)],
        )

    mask = graph.luminance_range_mask(source)
    with pytest.raises(ValueError, match="sigma"):
        graph.blur_mask(mask, sigma=-0.01)

    with pytest.raises(ValueError, match="sigma"):
        graph.blur_mask(mask, sigma=0.021)

    with pytest.raises(ValueError, match="sigma"):
        graph.blur_mask(mask, sigma=float("nan"))

    mismatched = graph.synthetic_pattern(width=16, height=12)
    with pytest.raises(ValueError, match="dimensions"):
        graph.blend(source, mismatched, mask)

    other_dimensions = graph.radial_mask(mismatched)
    with pytest.raises(ValueError, match="matching dimensions"):
        graph.combine_masks(mask, other_dimensions)

    with pytest.raises(ValueError, match="unsupported mask combine"):
        graph.combine_masks(mask, mask, operation="screen")

    other_graph = ct.Graph()
    other_source = other_graph.synthetic_pattern(width=32, height=24)
    other_mask = other_graph.luminance_range_mask(other_source)
    with pytest.raises(ValueError, match="different graph"):
        graph.blend(source, source, other_mask)
    with pytest.raises(ValueError, match="different graph"):
        graph.combine_masks(mask, other_mask)
    with pytest.raises(ValueError, match="different graph"):
        graph.invert_mask(other_mask)

    with pytest.raises(ValueError, match="hue_range"):
        graph.selective_color(source, hue=120.0, hue_range=400.0)

    with pytest.raises(ValueError, match="twice feather"):
        graph.selective_color(source, hue=120.0, hue_range=180.0, feather=100.0)

    with pytest.raises(ValueError, match="saturation_shift"):
        graph.selective_color(source, hue=120.0, saturation_shift=-101.0)


def test_primary_color_nodes_render(tmp_path: Path) -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=240, height=160)
        neutral = graph.output(source)
        balanced = graph.white_balance(source, temperature=4000.0, tint=15.0)
        desaturated = graph.saturation(balanced, amount=0.0)
        desaturated = graph.contrast(desaturated, amount=0.6)
        result = engine.render(graph.output(desaturated), long_edge=120)

        neutral_path = tmp_path / "neutral.png"
        desaturated_path = tmp_path / "desaturated.png"
        engine.render(neutral, long_edge=120).save(neutral_path)
        result.save(desaturated_path)

        assert (result.width, result.height) == (120, 80)
        assert neutral_path.read_bytes() != desaturated_path.read_bytes()


def test_log_tone_curve_preserves_identity_and_alters_tonality(tmp_path: Path) -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=240, height=160)
        neutral = graph.output(source)
        identity = graph.log_tone_curve(source, points=[(-16.0, -16.0), (16.0, 16.0)])
        identity = graph.output(identity)
        curved = graph.log_tone_curve(
            source,
            points=[
                (-8.0, -9.0),
                (-2.0, -2.6),
                (0.0, 0.0),
                (2.0, 2.7),
                (8.0, 6.5),
            ],
        )
        curved = graph.output(curved)

        neutral_path = tmp_path / "neutral.png"
        identity_path = tmp_path / "identity.png"
        curved_path = tmp_path / "curved.png"
        engine.render(neutral, long_edge=120).save(neutral_path)
        engine.render(identity, long_edge=120).save(identity_path)
        engine.render(curved, long_edge=120).save(curved_path)

        assert identity_path.read_bytes() == neutral_path.read_bytes()
        assert curved_path.read_bytes() != neutral_path.read_bytes()


def test_black_white_point_identity_and_endpoint_mapping() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=320, height=200)
        neutral = engine.render(graph.output(source))
        identity = engine.render(graph.output(graph.black_white_point(source)))
        black_clipped = engine.render(
            graph.output(graph.black_white_point(source, black_point=0.08))
        )
        white_stretched = engine.render(
            graph.output(graph.black_white_point(source, white_point=0.8))
        )

        neutral_stats = neutral.stats
        assert np.array_equal(identity.to_numpy(), neutral.to_numpy())
        assert black_clipped.stats.mean_luminance < neutral_stats.mean_luminance
        assert black_clipped.stats.low_clipping_percent > neutral_stats.low_clipping_percent
        assert white_stretched.stats.mean_luminance > neutral_stats.mean_luminance
        assert white_stretched.stats.high_clipping_percent > neutral_stats.high_clipping_percent


def test_three_way_grade_identity_and_tonal_isolation() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=320, height=200)
        neutral = engine.render(graph.output(source))
        identity = engine.render(
            graph.output(
                graph.three_way_grade(
                    source,
                    shadows_hue=100.0,
                    midtones_hue=200.0,
                    highlights_hue=300.0,
                )
            )
        )
        shadow_grade = engine.render(
            graph.output(
                graph.three_way_grade(
                    source,
                    shadows_hue=270.0,
                    shadows_strength=0.8,
                )
            )
        )
        highlight_grade = engine.render(
            graph.output(
                graph.three_way_grade(
                    source,
                    highlights_hue=30.0,
                    highlights_strength=0.8,
                )
            )
        )
        midtone_grade = engine.render(
            graph.output(
                graph.three_way_grade(
                    source,
                    midtones_hue=120.0,
                    midtones_strength=0.8,
                )
            )
        )

        neutral_rgb = neutral.to_numpy()
        assert np.array_equal(identity.to_numpy(), neutral_rgb)

        shadow_rgb = shadow_grade.to_numpy()
        assert not np.array_equal(shadow_rgb[10, 32], neutral_rgb[10, 32])
        assert np.array_equal(shadow_rgb[10, 58], neutral_rgb[10, 58])
        assert np.array_equal(shadow_rgb[10, 256], neutral_rgb[10, 256])

        highlight_rgb = highlight_grade.to_numpy()
        assert np.array_equal(highlight_rgb[10, 32], neutral_rgb[10, 32])
        assert np.array_equal(highlight_rgb[10, 50], neutral_rgb[10, 50])
        assert not np.array_equal(highlight_rgb[10, 256], neutral_rgb[10, 256])

        midtone_rgb = midtone_grade.to_numpy()
        assert np.array_equal(midtone_rgb[10, 4], neutral_rgb[10, 4])
        assert not np.array_equal(midtone_rgb[10, 100], neutral_rgb[10, 100])
        assert np.array_equal(midtone_rgb[10, 315], neutral_rgb[10, 315])


def test_luminance_mask_blends_selected_tones() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=320, height=200)
        adjusted = graph.exposure(source, ev=1.0)
        full_mask = graph.luminance_range_mask(source, low_ev=-30.0, high_ev=30.0, feather_ev=0.0)
        empty_mask = graph.luminance_range_mask(source, low_ev=8.0, high_ev=9.0, feather_ev=0.0)
        selected_mask = graph.luminance_range_mask(
            source, low_ev=-2.5, high_ev=-0.5, feather_ev=0.25
        )

        neutral = engine.render(graph.output(source))
        bright = engine.render(graph.output(adjusted))
        full = engine.render(graph.output(graph.blend(source, adjusted, full_mask)))
        empty = engine.render(graph.output(graph.blend(source, adjusted, empty_mask)))
        selected = engine.render(graph.output(graph.blend(source, adjusted, selected_mask)))

        neutral_rgb = neutral.to_numpy()
        bright_rgb = bright.to_numpy()
        selected_rgb = selected.to_numpy()
        assert np.array_equal(full.to_numpy(), bright_rgb)
        assert np.array_equal(empty.to_numpy(), neutral_rgb)
        assert not np.array_equal(selected_rgb[10, 26], neutral_rgb[10, 26])
        assert np.array_equal(selected_rgb[10, 160], neutral_rgb[10, 160])
        assert repr(selected_mask) == "<calotype.Mask>"


def test_geometric_masks_and_combine_blend_selected_regions() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=320, height=200)
        adjusted = graph.exposure(source, ev=1.0)
        vertical = graph.linear_gradient_mask(
            source, start_x=0.5, start_y=0.0, end_x=0.5, end_y=0.4
        )
        radial = graph.radial_mask(
            source,
            center_x=0.5,
            center_y=0.5,
            radius_x=0.25,
            radius_y=0.25,
            feather=0.0,
        )
        feathered = graph.radial_mask(
            source,
            center_x=0.5,
            center_y=0.5,
            radius_x=0.25,
            radius_y=0.25,
            feather=0.5,
        )
        combined = graph.combine_masks(vertical, radial, operation="multiply")

        neutral = engine.render(graph.output(source)).to_numpy()
        bright = engine.render(graph.output(adjusted)).to_numpy()
        gradient = engine.render(graph.output(graph.blend(source, adjusted, vertical))).to_numpy()
        circular = engine.render(graph.output(graph.blend(source, adjusted, radial))).to_numpy()
        feathered_rgb = engine.render(
            graph.output(graph.blend(source, adjusted, feathered))
        ).to_numpy()
        multiplied = engine.render(graph.output(graph.blend(source, adjusted, combined))).to_numpy()

        assert np.array_equal(gradient[0, 160], neutral[0, 160])
        assert np.array_equal(gradient[199, 160], bright[199, 160])
        assert np.array_equal(circular[100, 160], bright[100, 160])
        assert np.array_equal(circular[5, 315], neutral[5, 315])
        assert not np.array_equal(feathered_rgb[100, 210], neutral[100, 210])
        assert not np.array_equal(feathered_rgb[100, 210], bright[100, 210])
        assert np.array_equal(multiplied[0, 160], neutral[0, 160])
        assert np.array_equal(multiplied[100, 160], bright[100, 160])
        assert np.array_equal(multiplied[5, 315], neutral[5, 315])
        assert repr(combined) == "<calotype.Mask>"


def test_brush_mask_paints_erases_and_composes() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=320, height=200)
        adjusted = graph.exposure(source, ev=1.0)
        paint = ct.BrushStroke(
            points=[(0.5, 0.5)],
            radius=0.25,
            hardness=1.0,
            flow=1.0,
        )
        erase = ct.BrushStroke(
            points=[(0.5, 0.5)],
            radius=0.1,
            hardness=1.0,
            flow=1.0,
            erase=True,
        )
        painted = graph.brush_mask(source, strokes=[paint])
        erased = graph.brush_mask(source, strokes=[paint, erase])
        radial = graph.radial_mask(
            source,
            center_x=0.5,
            center_y=0.5,
            radius_x=0.4,
            radius_y=0.4,
            feather=0.0,
        )
        combined = graph.combine_masks(painted, radial, operation="multiply")

        assert paint.points == [(0.5, 0.5)]
        assert paint.radius == 0.25
        assert paint.hardness == 1.0
        assert paint.flow == 1.0
        assert paint.erase is False
        assert repr(paint) == (
            "<calotype.BrushStroke points=1 radius=0.25 hardness=1 flow=1 erase=false>"
        )

        neutral = engine.render(graph.output(source)).to_numpy()
        bright = engine.render(graph.output(adjusted)).to_numpy()
        painted_rgb = engine.render(graph.output(graph.blend(source, adjusted, painted))).to_numpy()
        erased_rgb = engine.render(graph.output(graph.blend(source, adjusted, erased))).to_numpy()
        combined_rgb = engine.render(
            graph.output(graph.blend(source, adjusted, combined))
        ).to_numpy()

        assert np.array_equal(painted_rgb[100, 160], bright[100, 160])
        assert np.array_equal(painted_rgb[20, 20], neutral[20, 20])
        assert np.array_equal(erased_rgb[100, 160], neutral[100, 160])
        assert np.array_equal(erased_rgb[100, 190], bright[100, 190])
        assert np.array_equal(erased_rgb[20, 20], neutral[20, 20])
        assert np.array_equal(combined_rgb[100, 160], bright[100, 160])
        assert np.array_equal(combined_rgb[20, 20], neutral[20, 20])


def test_mask_blur_feathers_composes_and_has_exact_identity() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=320, height=200)
        adjusted = graph.exposure(source, ev=1.0)
        paint = ct.BrushStroke(points=[(0.5, 0.5)], radius=0.08, hardness=1.0)
        painted = graph.brush_mask(source, strokes=[paint])
        identity = graph.blur_mask(painted, sigma=0.0)
        blurred = graph.blur_mask(painted, sigma=0.02)
        radial = graph.radial_mask(
            source,
            center_x=0.5,
            center_y=0.5,
            radius_x=0.35,
            radius_y=0.35,
            feather=0.1,
        )
        composed = graph.combine_masks(blurred, radial, operation="multiply")

        neutral = engine.render(graph.output(source)).to_numpy()
        bright = engine.render(graph.output(adjusted)).to_numpy()
        painted_rgb = engine.render(graph.output(graph.blend(source, adjusted, painted))).to_numpy()
        identity_rgb = engine.render(
            graph.output(graph.blend(source, adjusted, identity))
        ).to_numpy()
        blurred_rgb = engine.render(graph.output(graph.blend(source, adjusted, blurred))).to_numpy()
        composed_rgb = engine.render(
            graph.output(graph.blend(source, adjusted, composed))
        ).to_numpy()

        assert np.array_equal(identity_rgb, painted_rgb)
        assert np.array_equal(blurred_rgb[100, 160], bright[100, 160])
        assert np.array_equal(painted_rgb[100, 180], neutral[100, 180])
        assert not np.array_equal(blurred_rgb[100, 180], neutral[100, 180])
        assert np.array_equal(composed_rgb[100, 160], bright[100, 160])
        assert np.array_equal(composed_rgb[20, 20], neutral[20, 20])


def test_selective_color_preserves_identity_and_alters_selected_hue(tmp_path: Path) -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=240, height=160)
        neutral = graph.output(source)
        identity = graph.selective_color(source, hue=153.0)
        identity = graph.output(identity)
        adjusted = graph.selective_color(
            source,
            hue=153.0,
            hue_range=50.0,
            feather=12.0,
            hue_shift=-14.0,
            saturation_shift=35.0,
            lightness_shift=-8.0,
        )
        adjusted = graph.output(adjusted)

        neutral_path = tmp_path / "neutral.png"
        identity_path = tmp_path / "identity.png"
        adjusted_path = tmp_path / "adjusted.png"
        engine.render(neutral, long_edge=120).save(neutral_path)
        engine.render(identity, long_edge=120).save(identity_path)
        engine.render(adjusted, long_edge=120).save(adjusted_path)

        assert identity_path.read_bytes() == neutral_path.read_bytes()
        assert adjusted_path.read_bytes() != neutral_path.read_bytes()


def test_color_range_mask_and_inversion_blend_selected_colors() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=600, height=400)
        adjusted = graph.exposure(source, ev=1.0)
        selected = graph.color_range_mask(
            source,
            hue=0.0,
            hue_range=100.0,
            hue_feather=20.0,
            low_ev=-10.0,
            high_ev=10.0,
            feather_ev=0.1,
        )
        inverted = graph.invert_mask(selected)
        complementary = graph.combine_masks(selected, inverted, operation="add")

        neutral = engine.render(graph.output(source)).to_numpy()
        bright = engine.render(graph.output(adjusted)).to_numpy()
        selected_rgb = engine.render(
            graph.output(graph.blend(source, adjusted, selected))
        ).to_numpy()
        inverted_rgb = engine.render(
            graph.output(graph.blend(source, adjusted, inverted))
        ).to_numpy()
        complementary_rgb = engine.render(
            graph.output(graph.blend(source, adjusted, complementary))
        ).to_numpy()

        assert np.array_equal(selected_rgb[130, 50], bright[130, 50])
        assert np.array_equal(selected_rgb[130, 450], bright[130, 450])
        assert np.array_equal(selected_rgb[130, 150], neutral[130, 150])
        assert np.array_equal(selected_rgb[10, 100], neutral[10, 100])
        assert np.array_equal(inverted_rgb[130, 50], neutral[130, 50])
        assert np.array_equal(inverted_rgb[130, 450], neutral[130, 450])
        assert np.array_equal(inverted_rgb[130, 150], bright[130, 150])
        assert np.array_equal(complementary_rgb[130, 50], bright[130, 50])
        assert np.array_equal(complementary_rgb[130, 150], bright[130, 150])
        assert repr(inverted) == "<calotype.Mask>"


def test_numpy_analysis_observes_identity_and_selective_mask() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=600, height=400)
        neutral = engine.render(graph.output(source))
        identity = engine.render(
            graph.output(graph.selective_color(source, hue=153.0, saturation_shift=0.0))
        )
        selected = engine.render(
            graph.output(
                graph.selective_color(
                    source,
                    hue=21.6,
                    hue_range=30.0,
                    feather=10.0,
                    saturation_shift=-100.0,
                )
            )
        )

        neutral_rgb = neutral.to_numpy()
        identity_rgb = identity.to_numpy()
        selected_rgb = selected.to_numpy()

        assert np.array_equal(identity_rgb, neutral_rgb)
        assert not np.array_equal(selected_rgb, neutral_rgb)
        assert np.array_equal(selected_rgb[120, 150], neutral_rgb[120, 150])
        assert np.array_equal(selected_rgb[120, 250], neutral_rgb[120, 250])
        assert not np.array_equal(selected_rgb[120, 40], neutral_rgb[120, 40])


def test_closed_engine_cannot_render() -> None:
    engine = ct.Engine()
    graph = ct.Graph()
    output = graph.output(graph.synthetic_pattern(width=32, height=24))
    engine.close()

    with pytest.raises(RuntimeError, match="closed"):
        engine.render(output)


def test_open_missing_file_reports_decode_error(tmp_path: Path) -> None:
    with (
        ct.Engine() as engine,
        pytest.raises(RuntimeError, match="failed to open RAW file"),
    ):
        engine.open(tmp_path / "missing.arw")
