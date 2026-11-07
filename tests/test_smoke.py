import copy
import importlib.util
import json
import math
import struct
import zlib
from pathlib import Path

import calotype as ct
import numpy as np
import pytest


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def _png(
    width: int,
    height: int,
    rows: list[bytes],
    *,
    bit_depth: int = 8,
    color_type: int = 6,
    icc: bytes | None = None,
    chromaticities: tuple[int, ...] | None = None,
) -> bytes:
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    row_size = width * channels * (bit_depth // 8)
    assert len(rows) == height and all(len(row) == row_size for row in rows)
    payload = b"".join(b"\0" + row for row in rows)
    chunks = [
        b"\x89PNG\r\n\x1a\n",
        _png_chunk(
            b"IHDR",
            struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0),
        ),
    ]
    if icc is not None:
        chunks.append(_png_chunk(b"iCCP", b"profile\0\0" + zlib.compress(icc)))
    if chromaticities is not None:
        chunks.append(_png_chunk(b"cHRM", struct.pack(">8I", *chromaticities)))
    chunks.extend([_png_chunk(b"IDAT", zlib.compress(payload)), _png_chunk(b"IEND", b"")])
    return b"".join(chunks)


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
        assert diagnostics.execution_mode == "full-frame"
        assert (diagnostics.tile_width, diagnostics.tile_height) == (160, 100)
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert b"iCCP" in path.read_bytes()


def test_encoded_png_is_detected_by_content_and_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "renamed.ARW"
    path.write_bytes(
        _png(
            2,
            1,
            [bytes([12, 40, 120, 255, 240, 180, 20, 96])],
        )
    )

    with ct.Engine(memory_budget_mb=4) as engine:
        photo = engine.open(path)
        assert (photo.width, photo.height) == (2, 1)
        assert photo.format == "PNG"
        assert photo.decoder == "image 0.25.10"
        assert photo.color_profile == "srgb"
        assert photo.camera_profile is None
        assert photo.camera_make is None
        assert photo.camera_model is None
        assert photo.orientation is None
        assert photo.source_hash.startswith("sha256:")
        assert path.name not in photo.metadata.values()

        graph = ct.Graph()
        output = graph.output(graph.source(photo))
        result = engine.render(output)
        pixels = result.to_numpy()
        assert pixels.shape == (1, 2, 3)
        assert np.max(np.abs(pixels.astype(int) - np.array([[[12, 40, 120], [240, 180, 20]]]))) <= 1

        reopened = ct.Graph.from_json(graph.to_json(), sources=[photo])
        assert np.array_equal(engine.render(reopened.output_handle("main")).to_numpy(), pixels)


def test_encoded_grayscale_and_unsupported_profiles_are_typed(tmp_path: Path) -> None:
    gray_path = tmp_path / "gray.png"
    gray_path.write_bytes(_png(1, 1, [bytes([128])], color_type=0))
    with ct.Engine() as engine:
        photo = engine.open(gray_path)
        assert photo.color_profile == "srgb"
        graph = ct.Graph()
        result = engine.render(graph.output(graph.source(photo)))
        assert np.max(np.abs(result.to_numpy().astype(int) - 128)) <= 1

    bad_profile = tmp_path / "bad-profile.png"
    bad_profile.write_bytes(_png(1, 1, [bytes([1, 2, 3, 255])], icc=b"not-an-icc"))
    with (
        ct.Engine() as engine,
        pytest.raises(ct.UnsupportedProfileError, match="invalid ICC profile"),
    ):
        engine.open(bad_profile)

    p3_chromaticities = (31_270, 32_900, 68_000, 32_000, 26_500, 69_000, 15_000, 6_000)
    chromaticity_only_p3 = tmp_path / "chromaticity-only-p3.png"
    chromaticity_only_p3.write_bytes(
        _png(1, 1, [bytes([1, 2, 3, 255])], chromaticities=p3_chromaticities)
    )
    with (
        ct.Engine() as engine,
        pytest.raises(ct.UnsupportedProfileError, match="non-sRGB chromaticities"),
    ):
        engine.open(chromaticity_only_p3)

    unsupported = tmp_path / "photo.heic"
    unsupported.write_bytes(b"\0\0\0\x18ftypheic\0\0\0\0mif1heic" + b"\0" * 12)
    with ct.Engine() as engine, pytest.raises(ct.UnsupportedFormatError, match="HEIF"):
        engine.open(unsupported)


def test_render_diagnostics_identify_no_resampling_for_full_resolution() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=320, height=200)
        result = engine.render(graph.output(source))

        diagnostics = result.diagnostics
        assert (diagnostics.definition_width, diagnostics.definition_height) == (320, 200)
        assert (diagnostics.execution_width, diagnostics.execution_height) == (320, 200)
        assert diagnostics.resampling_policy == "none"


def test_render_cache_diagnostics_reuse_and_bypass() -> None:
    with ct.Engine(memory_budget_mb=16) as engine:
        assert engine.memory_budget_bytes == 16 * 1024 * 1024

        graph = ct.Graph()
        source = graph.synthetic_pattern(width=96, height=64)
        base = graph.saturation(source, amount=0.8)
        first_branch = graph.exposure(base, ev=0.25)
        second_branch = graph.exposure(base, ev=0.9)
        first_output = graph.output(first_branch)
        second_output = graph.output(second_branch)

        cold = engine.render(first_output)
        assert cold.diagnostics.cache_hits == 0
        assert cold.diagnostics.cache_misses == 4
        assert not cold.diagnostics.cache_bypassed

        warm = engine.render(first_output)
        assert warm.diagnostics.cache_hits == 1
        assert warm.diagnostics.cache_misses == 0
        assert np.array_equal(warm.to_numpy(), cold.to_numpy())

        sibling = engine.render(second_output)
        assert sibling.diagnostics.cache_hits == 1
        assert sibling.diagnostics.cache_misses == 2
        assert not np.array_equal(sibling.to_numpy(), cold.to_numpy())

        bypassed = engine.render(second_output, cache=False)
        assert bypassed.diagnostics.cache_bypassed
        assert bypassed.diagnostics.cache_hits == 0
        assert bypassed.diagnostics.cache_misses == 0
        assert np.array_equal(bypassed.to_numpy(), sibling.to_numpy())
        assert 0 < engine.cache_used_bytes <= engine.memory_budget_bytes
        assert sibling.diagnostics.cache_used_bytes <= sibling.diagnostics.cache_budget_bytes


def test_engine_rejects_a_zero_memory_budget() -> None:
    with pytest.raises(ValueError, match="memory_budget_mb must be positive"):
        ct.Engine(memory_budget_mb=0)


def test_cache_eviction_is_reported_and_does_not_change_output() -> None:
    with ct.Engine(memory_budget_mb=1) as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=512, height=512)
        srgb = graph.output(source, color_space="srgb")
        p3 = graph.output(source, color_space="display-p3")

        first = engine.render(srgb)
        assert first.diagnostics.execution_mode == "tiled"
        assert first.diagnostics.cache_used_bytes <= engine.memory_budget_bytes

        second = engine.render(p3)
        assert second.diagnostics.cache_evictions > 0
        assert second.diagnostics.cache_used_bytes <= engine.memory_budget_bytes

        bypassed = engine.render(p3, cache=False)
        assert np.array_equal(second.to_numpy(), bypassed.to_numpy())
        assert engine.cache_used_bytes <= engine.memory_budget_bytes


def test_image_beyond_adapter_texture_limit_renders_in_tiles() -> None:
    with ct.Engine() as engine:
        limit = engine.capabilities.max_texture_dimension_2d
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=limit + 1, height=2)
        output = graph.output(source)

        result = engine.render(output)
        assert (result.width, result.height) == (limit + 1, 2)
        assert result.diagnostics.execution_mode == "tiled"
        assert result.diagnostics.tile_width <= limit
        assert result.diagnostics.tile_height <= 2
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


def test_analysis_inspects_upstream_nodes_and_outputs_with_bounded_arrays() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=64, height=48)
        adjusted = graph.exposure(source, ev=0.5)
        output = graph.output(adjusted, color_space="display-p3")
        patch = (0.25, 0.25, 0.5, 0.5)

        image_analysis = engine.analyze(
            adjusted,
            bins=8,
            waveform_width=16,
            waveform_levels=12,
            vectorscope_size=12,
            patches=[patch],
        )

        assert isinstance(image_analysis, ct.ImageAnalysis)
        assert image_analysis.target_kind == "image"
        assert image_analysis.diagnostics.analysis_space == "rec2020-linear"
        assert image_analysis.diagnostics.execution_width == 64
        assert image_analysis.diagnostics.execution_height == 48
        assert image_analysis.diagnostics.resampling_policy == "none"
        assert image_analysis.rgb_histogram.shape == (3, 8)
        assert image_analysis.rgb_histogram.dtype == np.uint64
        assert image_analysis.luminance_histogram.shape == (8,)
        assert image_analysis.luminance_histogram.sum() == 64 * 48
        assert image_analysis.rgb_histogram.sum() == 3 * 64 * 48
        assert image_analysis.waveform.shape == (12, 16)
        assert image_analysis.waveform.dtype == np.uint64
        assert image_analysis.waveform.sum() == 64 * 48
        assert image_analysis.vectorscope.shape == (12, 12)
        assert image_analysis.vectorscope.sum() == 64 * 48
        assert image_analysis.low_clipping_counts.shape == (3,)
        assert image_analysis.low_clipping_percent.dtype == np.float64
        assert image_analysis.percentile_levels == (0.01, 0.5, 0.99)
        assert image_analysis.rgb_percentiles.shape == (3, 3)
        assert image_analysis.luminance_percentiles.shape == (3,)
        assert len(image_analysis.patches) == 1
        assert image_analysis.patches[0].pixel_count == 32 * 24

        output_analysis = engine.analyze(
            output,
            bins=8,
            waveform_width=8,
            waveform_levels=8,
            vectorscope_size=8,
            patches=[patch],
        )
        assert output_analysis.target_kind == "output"
        assert output_analysis.diagnostics.analysis_space == "display-p3-encoded"
        assert not np.array_equal(
            output_analysis.patches[0].rgb_mean,
            image_analysis.patches[0].rgb_mean,
        )

        converted = graph.convert_color_space(adjusted, "srgb")
        converted_analysis = engine.analyze(
            converted,
            bins=8,
            waveform_width=8,
            waveform_levels=8,
            vectorscope_size=8,
            patches=[patch],
        )
        assert converted_analysis.target_kind == "image"
        assert converted_analysis.diagnostics.analysis_space == "srgb-encoded"


def test_analysis_uses_preview_execution_size_and_does_not_require_an_output() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=80, height=48)
        adjusted = graph.exposure(source, ev=-0.5)
        graph.output(graph.contrast(adjusted, amount=0.2), color_space="srgb")

        analysis = engine.analyze(
            adjusted,
            bins=8,
            waveform_width=8,
            waveform_levels=8,
            vectorscope_size=8,
            long_edge=40,
        )

        assert analysis.diagnostics.definition_width == 80
        assert analysis.diagnostics.definition_height == 48
        assert analysis.diagnostics.execution_width == 40
        assert analysis.diagnostics.execution_height == 24
        assert analysis.diagnostics.resampling_policy == "procedural"
        assert analysis.pixel_count == 40 * 24
        assert analysis.luminance_histogram.sum() == 40 * 24


def test_analysis_repeatability_uses_exact_counts_and_bounded_scalar_tolerance() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=96, height=64)
        output = graph.output(
            graph.selective_color(source, hue=30.0, saturation_shift=8.0),
            color_space="display-p3",
        )
        kwargs = {
            "bins": 16,
            "waveform_width": 16,
            "waveform_levels": 12,
            "vectorscope_size": 12,
            "patches": [(0.2, 0.2, 0.4, 0.3)],
        }

        first = engine.analyze(output, **kwargs)
        second = engine.analyze(output, **kwargs)

        assert np.array_equal(first.rgb_histogram, second.rgb_histogram)
        assert np.array_equal(first.luminance_histogram, second.luminance_histogram)
        assert np.array_equal(first.waveform, second.waveform)
        assert np.array_equal(first.vectorscope, second.vectorscope)
        assert np.array_equal(first.low_clipping_counts, second.low_clipping_counts)
        assert np.array_equal(first.high_clipping_counts, second.high_clipping_counts)
        assert np.allclose(
            first.patches[0].rgb_mean,
            second.patches[0].rgb_mean,
            rtol=0.0,
            atol=2.0e-5,
        )


def test_mask_analysis_is_typed_and_reports_coverage() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=64, height=48)
        mask = graph.radial_mask(
            source,
            center_x=0.5,
            center_y=0.5,
            radius_x=0.25,
            radius_y=0.25,
            feather=0.5,
        )

        analysis = engine.analyze(mask, bins=8)

        assert isinstance(analysis, ct.MaskAnalysis)
        assert analysis.diagnostics.analysis_space == "mask-coverage"
        assert analysis.bins == 8
        assert analysis.pixel_count == 64 * 48
        assert analysis.coverage_histogram.shape == (8,)
        assert analysis.coverage_histogram.dtype == np.uint64
        assert analysis.coverage_histogram.sum() == 64 * 48
        assert 0.0 <= analysis.coverage_min <= analysis.coverage_mean
        assert analysis.coverage_mean <= analysis.coverage_max <= 1.0
        assert repr(analysis).startswith("<calotype.MaskAnalysis")


def test_analysis_rejects_invalid_targets_limits_and_patches() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=32, height=24)
        mask = graph.radial_mask(source, feather=0.2)

        for kwargs, message in [
            ({"bins": -1}, "bins"),
            ({"bins": 3}, "bins"),
            ({"waveform_width": 1}, "waveform_width"),
            ({"waveform_levels": 1025}, "waveform_levels"),
            ({"vectorscope_size": 1025}, "vectorscope_size"),
            (
                {
                    "waveform_width": 1024,
                    "waveform_levels": 1024,
                    "vectorscope_size": 1024,
                },
                "element limit",
            ),
            ({"patches": [(0.0, 0.0, 0.0, 0.2)]}, "positive"),
            ({"patches": [(float("nan"), 0.0, 0.2, 0.2)]}, "finite"),
            ({"patches": [(0.8, 0.0, 0.4, 0.2)]}, "inside"),
            ({"patches": [(0.0, 0.0, 0.1, 0.1)] * 33}, "at most"),
            ({"long_edge": -1}, "long_edge"),
            ({"long_edge": 0}, "long_edge"),
        ]:
            with pytest.raises(ct.AnalysisError, match=message):
                engine.analyze(source, **kwargs)

        assert isinstance(engine.analyze(mask, patches=[]), ct.MaskAnalysis)
        with pytest.raises(ct.AnalysisError, match="patch analysis"):
            engine.analyze(mask, patches=[(0.0, 0.0, 1.0, 1.0)])
        with pytest.raises(TypeError, match="Node or calotype.Mask"):
            engine.analyze("not a target")  # type: ignore[arg-type]


def test_analysis_non_finite_semantics_are_typed_and_match_output_storage() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=32, height=24)
        non_finite = graph.exposure(source, ev=300.0)

        with pytest.raises(ct.AnalysisError, match="non-finite"):
            engine.analyze(non_finite)

        output = graph.output(non_finite, color_space="srgb")
        frame = engine.render(output)
        actual = frame.to_numpy()
        analysis = engine.analyze(
            output,
            bins=256,
            waveform_width=8,
            waveform_levels=8,
            vectorscope_size=8,
            patches=[(0.0, 0.0, 1.0, 1.0)],
        )

        expected_histogram = np.zeros((3, 256), dtype=np.uint64)
        for channel in range(3):
            indices = np.minimum(
                actual[:, :, channel].astype(np.uint64) * 256 // 255,
                255,
            )
            expected_histogram[channel] = np.bincount(indices.ravel(), minlength=256).astype(
                np.uint64
            )
        assert np.array_equal(analysis.rgb_histogram, expected_histogram)
        expected_patch = actual.astype(np.float64) / 255.0
        assert np.allclose(
            analysis.patches[0].rgb_mean,
            expected_patch.mean(axis=(0, 1)),
            rtol=0.0,
            atol=2.0e-5,
        )
        assert np.array_equal(
            analysis.patches[0].rgb_max,
            expected_patch.max(axis=(0, 1)),
        )


def test_analysis_matches_same_build_output_at_a_quantization_boundary() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=97, height=61)
        output = graph.output(graph.exposure(source, ev=-0.5), color_space="srgb")

        actual = engine.render(output).to_numpy()
        analysis = engine.analyze(
            output,
            bins=256,
            waveform_width=8,
            waveform_levels=8,
            vectorscope_size=8,
            patches=[(76.01 / 97.0, 55.01 / 61.0, 0.99 / 97.0, 0.99 / 61.0)],
        )

        expected_histogram = np.zeros((3, 256), dtype=np.uint64)
        for channel in range(3):
            indices = np.minimum(
                actual[:, :, channel].astype(np.uint64) * 256 // 255,
                255,
            )
            expected_histogram[channel] = np.bincount(indices.ravel(), minlength=256).astype(
                np.uint64
            )
        assert np.array_equal(analysis.rgb_histogram, expected_histogram)
        assert analysis.patches[0].pixel_count == 1
        assert np.array_equal(
            np.rint(np.asarray(analysis.patches[0].rgb_mean) * 255.0).astype(np.int64),
            actual[55, 76, :3].astype(np.int64),
        )


def test_analysis_patch_at_right_and_bottom_edge_selects_one_pixel() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=2, height=2)
        analysis = engine.analyze(
            source,
            patches=[
                (0.99999999, 0.0, 1.0e-8, 0.5),
                (0.0, 0.99999999, 0.5, 1.0e-8),
            ],
        )

        assert [patch.pixel_count for patch in analysis.patches] == [1, 1]


def test_conformance_close_rejects_unexpected_non_finite_values() -> None:
    compare_path = Path(__file__).parent / "conformance" / "compare.py"
    spec = importlib.util.spec_from_file_location("calotype_conformance_compare", compare_path)
    assert spec is not None and spec.loader is not None
    compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)

    compare.require_close("same infinity", [math.inf], [math.inf], 0.0)
    compare.require_close("same negative infinity", -math.inf, -math.inf, 0.0)
    compare.require_close("same nan", math.nan, math.nan, 0.0)
    for reference, candidate in [
        (math.nan, 0.0),
        (math.inf, -math.inf),
        (1.0, math.nan),
    ]:
        with pytest.raises(SystemExit):
            compare.require_close("mismatch", reference, candidate, 1.0)


def test_conformance_compare_rejects_swapped_waveform_dimensions() -> None:
    compare_path = Path(__file__).parent / "conformance" / "compare.py"
    spec = importlib.util.spec_from_file_location("calotype_conformance_compare", compare_path)
    assert spec is not None and spec.loader is not None
    compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)

    analysis = {
        "target_kind": "output",
        "diagnostics": {},
        "bins": 4,
        "pixel_count": 4,
        "waveform_width": 4,
        "waveform_levels": 2,
        "vectorscope_size": 4,
        "rgb_histogram": [[4, 0, 0, 0]] * 3,
        "luminance_histogram": [4, 0, 0, 0],
        "low_clipping_counts": [0, 0, 0],
        "high_clipping_counts": [0, 0, 0],
        "percentile_levels": [0.01, 0.5, 0.99],
        "rgb_percentiles": [[0.125, 0.125, 0.125]] * 3,
        "luminance_percentiles": [0.125, 0.125, 0.125],
        "waveform": [[4, 0, 0, 0], [0, 0, 0, 0]],
        "vectorscope": [[4, 0, 0, 0]] + [[0, 0, 0, 0]] * 3,
        "patches": [],
    }
    candidate = copy.deepcopy(analysis)
    candidate["waveform_width"], candidate["waveform_levels"] = (2, 4)

    with pytest.raises(SystemExit, match="waveform"):
        compare.compare_image_analysis("swapped", analysis, candidate)

    bounded = copy.deepcopy(analysis)
    bounded["rgb_histogram"] = [row[:] for row in analysis["rgb_histogram"]]
    bounded["rgb_histogram"][0][0] -= 1
    bounded["rgb_histogram"][0][1] += 1
    compare.compare_image_analysis("bounded", analysis, bounded, count_bound=2)
    with pytest.raises(SystemExit, match="rgb_histogram"):
        compare.compare_image_analysis("strict", analysis, bounded)

    bounded["rgb_histogram"][0][0] -= 1
    bounded["rgb_histogram"][0][1] += 1
    with pytest.raises(SystemExit, match="L1 distance"):
        compare.compare_image_analysis("too-many", analysis, bounded, count_bound=2)


def test_conformance_oracle_rejects_analysis_that_disagrees_with_real_bytes() -> None:
    fixture_path = Path(__file__).parent / "conformance" / "render_fixture.py"
    spec = importlib.util.spec_from_file_location("calotype_conformance_fixture", fixture_path)
    assert spec is not None and spec.loader is not None
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)

    pixels = np.array(
        [
            [[0, 153, 159], [1, 2, 3]],
            [[254, 255, 128], [64, 65, 66]],
        ],
        dtype=np.uint8,
    )
    patches = [(0.0, 0.0, 1.0, 1.0)]
    oracle = fixture.output_analysis_oracle(
        pixels,
        "srgb",
        8,
        patches,
        waveform_width=4,
        waveform_levels=4,
        vectorscope_size=4,
    )
    analysis_fields = (
        "bins",
        "pixel_count",
        "percentile_levels",
        "waveform_width",
        "waveform_levels",
        "vectorscope_size",
        "rgb_histogram",
        "luminance_histogram",
        "low_clipping_counts",
        "high_clipping_counts",
        "rgb_percentiles",
        "luminance_percentiles",
        "waveform",
        "vectorscope",
        "patches",
    )
    analysis = {field: copy.deepcopy(oracle[field]) for field in analysis_fields}
    fixture.validate_output_analysis("matching", analysis, oracle, strict_luma=True)

    wrong_histogram = copy.deepcopy(analysis)
    wrong_histogram["rgb_histogram"][1][0] += 1
    with pytest.raises(ValueError, match="rgb_histogram"):
        fixture.validate_output_analysis(
            "wrong-histogram", wrong_histogram, oracle, strict_luma=True
        )

    wrong_waveform = copy.deepcopy(analysis)
    wrong_waveform["waveform"][0][0] += 1
    wrong_waveform["waveform"][0][1] -= 1
    with pytest.raises(ValueError, match="waveform"):
        fixture.validate_output_analysis("wrong-waveform", wrong_waveform, oracle, strict_luma=True)

    wrong_luminance_percentiles = copy.deepcopy(analysis)
    wrong_luminance_percentiles["luminance_percentiles"][0] += 1.0 / 8.0
    with pytest.raises(ValueError, match="luminance_percentiles"):
        fixture.validate_output_analysis(
            "wrong-luminance-percentiles",
            wrong_luminance_percentiles,
            oracle,
            strict_luma=True,
        )

    wrong_patch = copy.deepcopy(analysis)
    wrong_patch["patches"][0]["rgb_min"][1] += 1.0 / 255.0
    with pytest.raises(ValueError, match="rgb_min"):
        fixture.validate_output_analysis("wrong-patch", wrong_patch, oracle, strict_luma=True)

    wrong_dimensions = copy.deepcopy(analysis)
    wrong_dimensions["waveform_width"] += 1
    with pytest.raises(ValueError, match="waveform"):
        fixture.validate_output_analysis(
            "wrong-dimensions", wrong_dimensions, oracle, strict_luma=True
        )

    fixture.validate_output_analysis("bounded-matching", analysis, oracle, strict_luma=False)


def test_closed_engine_cannot_analyze() -> None:
    engine = ct.Engine()
    graph = ct.Graph()
    source = graph.synthetic_pattern(width=32, height=24)
    engine.close()

    with pytest.raises(RuntimeError, match="closed"):
        engine.analyze(source)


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

    for method in (graph.shadows, graph.highlights, graph.whites, graph.blacks):
        with pytest.raises(ValueError, match="tone-zone amount"):
            method(source, amount=1.01)
        with pytest.raises(ValueError, match="tone-zone amount"):
            method(source, amount=float("nan"))

    identity_curve = [(0.0, 0.0), (1.0, 1.0)]
    with pytest.raises(ValueError, match="between 2 and 32"):
        graph.rgb_curve(
            source,
            red=[(0.0, 0.0)],
            green=identity_curve,
            blue=identity_curve,
        )
    with pytest.raises(ValueError, match="between 0 and 1"):
        graph.rgb_curve(
            source,
            red=[(-0.1, 0.0), (1.0, 1.0)],
            green=identity_curve,
            blue=identity_curve,
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        graph.rgb_curve(
            source,
            red=[(0.5, 0.5), (0.5, 0.6)],
            green=identity_curve,
            blue=identity_curve,
        )
    with pytest.raises(ValueError, match="finite"):
        graph.rgb_curve(
            source,
            red=[(0.0, 0.0), (1.0, float("nan"))],
            green=identity_curve,
            blue=identity_curve,
        )

    with pytest.raises(ValueError, match="hue_shift"):
        graph.oklch_adjust(source, hue_shift=181.0)
    with pytest.raises(ValueError, match="chroma_scale"):
        graph.oklch_adjust(source, chroma_scale=4.1)
    with pytest.raises(ValueError, match="lightness_offset"):
        graph.oklch_adjust(source, lightness_offset=float("inf"))

    with pytest.raises(ValueError, match="exactly 8"):
        graph.hue_bands(source, bands=[(0.0, 1.0, 0.0)] * 7)
    invalid_bands = [(0.0, 1.0, 0.0)] * 8
    invalid_bands[2] = (0.0, -0.1, 0.0)
    with pytest.raises(ValueError, match="chroma_scale"):
        graph.hue_bands(source, bands=invalid_bands)

    with pytest.raises(ValueError, match="exactly 3"):
        graph.black_white_mix(source, weights=[0.5, 0.5])
    with pytest.raises(ValueError, match="all be zero"):
        graph.black_white_mix(source, weights=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="nonnegative"):
        graph.black_white_mix(source, weights=[0.5, -0.1, 0.6])
    with pytest.raises(ValueError, match="finite"):
        graph.black_white_mix(source, weights=[0.5, float("nan"), 0.5])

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

        neutral_pixels = engine.render(neutral, long_edge=120).to_numpy(max_edge=120)
        identity_pixels = engine.render(identity, long_edge=120).to_numpy(max_edge=120)
        curved_pixels = engine.render(curved, long_edge=120).to_numpy(max_edge=120)

        assert np.array_equal(identity_pixels, neutral_pixels)
        assert not np.array_equal(curved_pixels, neutral_pixels)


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


def test_tone_zone_identity_rendering_and_serialization() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=320, height=200)
        neutral = engine.render(graph.output(source))

        identity_node = graph.blacks(source, amount=0.0)
        identity_node = graph.shadows(identity_node, amount=0.0)
        identity_node = graph.highlights(identity_node, amount=0.0)
        identity_node = graph.whites(identity_node, amount=0.0)
        identity = engine.render(graph.output(identity_node))
        assert np.array_equal(identity.to_numpy(), neutral.to_numpy())

        graded_node = graph.blacks(source, amount=-0.35)
        graded_node = graph.shadows(graded_node, amount=0.45)
        graded_node = graph.highlights(graded_node, amount=-0.25)
        graded_node = graph.whites(graded_node, amount=0.2)
        graded = engine.render(graph.output(graded_node))
        assert not np.array_equal(graded.to_numpy(), neutral.to_numpy())

        document = graph.to_json()
        loaded = ct.Graph.from_json(document)
        assert loaded.to_json() == document
        assert '"type":"tone.shadows"' in document
        assert '"type":"tone.highlights"' in document
        assert '"type":"tone.whites"' in document
        assert '"type":"tone.blacks"' in document


def test_rgb_curve_and_oklch_controls_render_serialize_and_cache() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=320, height=200)
        neutral_output = graph.output(source, name="neutral")
        neutral = engine.render(neutral_output)

        identity = graph.rgb_curve(
            source,
            red=[(0.0, 0.0), (1.0, 1.0)],
            green=[(0.0, 0.0), (1.0, 1.0)],
            blue=[(0.0, 0.0), (1.0, 1.0)],
        )
        identity = graph.oklch_adjust(identity)
        identity = graph.hue_bands(identity, bands=[(0.0, 1.0, 0.0)] * 8)
        identity_output = graph.output(identity, name="identity")
        identity_result = engine.render(identity_output)
        assert np.array_equal(identity_result.to_numpy(), neutral.to_numpy())

        curved = graph.rgb_curve(
            source,
            red=[(0.0, 0.0), (0.35, 0.42), (1.0, 1.12)],
            green=[(0.0, 0.0), (1.0, 1.0)],
            blue=[(0.0, 0.04), (0.5, 0.44), (1.0, 0.9)],
        )
        shifted = graph.oklch_adjust(
            curved,
            hue_shift=18.0,
            chroma_scale=1.12,
            lightness_offset=-0.015,
        )
        bands = [(0.0, 1.0, 0.0)] * 8
        bands[0] = (8.0, 1.18, 0.02)
        bands[4] = (-6.0, 0.88, -0.01)
        graded = graph.hue_bands(shifted, bands=bands)
        graded_output = graph.output(graded, name="graded")
        graded_result = engine.render(graded_output)
        repeated = engine.render(graded_output)
        assert not np.array_equal(graded_result.to_numpy(), neutral.to_numpy())
        assert repeated.diagnostics.cache_hits > 0
        assert np.array_equal(graded_result.to_numpy(), repeated.to_numpy())

        document = graph.to_json()
        loaded = ct.Graph.from_json(document)
        assert loaded.to_json() == document
        assert '"type":"tone.rgb_curve"' in document
        assert '"type":"color.oklch_adjust"' in document
        assert '"type":"color.hue_bands"' in document


def test_black_white_mix_normalizes_preserves_alpha_and_serializes() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=320, height=200)
        mixed = graph.black_white_mix(source)
        output = graph.output(mixed, name="mixed")
        analysis = engine.analyze(mixed, patches=[(0.0, 0.0, 1.0, 1.0)])
        means = analysis.patches[0].rgb_mean
        assert np.allclose(means, means[0], rtol=0.0, atol=2.0e-6)
        frame = engine.render(output)

        custom = graph.black_white_mix(
            source,
            weights=[2.0e38, 2.0e38, 1.0e38],
        )
        custom_output = graph.output(custom, name="custom")
        custom_analysis = engine.analyze(custom, patches=[(0.0, 0.0, 1.0, 1.0)])
        custom_means = custom_analysis.patches[0].rgb_mean
        assert np.allclose(custom_means, custom_means[0], rtol=0.0, atol=2.0e-6)
        custom_frame = engine.render(custom_output)
        assert not np.array_equal(frame.to_numpy(), custom_frame.to_numpy())

        document = graph.to_json()
        loaded = ct.Graph.from_json(document)
        assert loaded.to_json() == document
        assert '"type":"color.black_white_mix"' in document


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

        neutral_pixels = engine.render(neutral, long_edge=120).to_numpy(max_edge=120)
        identity_pixels = engine.render(identity, long_edge=120).to_numpy(max_edge=120)
        adjusted_pixels = engine.render(adjusted, long_edge=120).to_numpy(max_edge=120)

        assert np.array_equal(identity_pixels, neutral_pixels)
        assert not np.array_equal(adjusted_pixels, neutral_pixels)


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
        pytest.raises(ct.DecodeError, match="failed to read image file"),
    ):
        engine.open(tmp_path / "missing.arw")


def build_persistable_graph() -> tuple[ct.Graph, ct.Node, ct.Node]:
    graph = ct.Graph()
    source = graph.synthetic_pattern(width=96, height=64)

    image = graph.white_balance(source, temperature=5100.0, tint=8.0)
    image = graph.saturation(image, amount=1.1)
    image = graph.exposure(image, ev=0.3)
    image = graph.contrast(image, amount=0.15)
    image = graph.log_tone_curve(
        image,
        points=[(-8.0, -8.0), (-2.0, -2.2), (0.0, 0.0), (8.0, 7.0)],
    )
    image = graph.black_white_point(image, black_point=0.005, white_point=0.96)
    image = graph.three_way_grade(
        image,
        shadows_hue=220.0,
        shadows_strength=0.12,
        highlights_hue=45.0,
        highlights_strength=0.1,
    )
    image = graph.selective_color(
        image,
        hue=25.0,
        hue_range=40.0,
        feather=10.0,
        saturation_shift=8.0,
    )

    adjusted = graph.exposure(image, ev=-0.5)
    luminance = graph.luminance_range_mask(image, low_ev=-1.0, high_ev=3.0, feather_ev=0.4)
    gradient = graph.linear_gradient_mask(source, start_x=0.1, start_y=0.2, end_x=0.9, end_y=0.8)
    radial = graph.radial_mask(source, center_x=0.5, center_y=0.5, radius_x=0.3, radius_y=0.2)
    color = graph.color_range_mask(
        image,
        hue=25.0,
        hue_range=40.0,
        hue_feather=10.0,
        low_ev=-4.0,
        high_ev=2.0,
        feather_ev=0.5,
        chroma_min=0.01,
        chroma_max=0.4,
        chroma_feather=0.02,
    )
    brush = graph.brush_mask(
        image,
        strokes=[
            ct.BrushStroke(
                points=[(0.2, 0.3), (0.7, 0.6)],
                radius=0.08,
                hardness=0.5,
                flow=0.8,
            )
        ],
    )
    combined = graph.combine_masks(luminance, gradient, operation="multiply")
    combined = graph.combine_masks(combined, radial, operation="add")
    combined = graph.combine_masks(combined, color, operation="subtract")
    combined = graph.combine_masks(combined, brush, operation="multiply")
    combined = graph.invert_mask(combined)
    combined = graph.blur_mask(combined, sigma=0.01)
    localized = graph.blend(image, adjusted, combined)

    return (
        graph,
        graph.output(localized, color_space="srgb"),
        graph.output(localized, color_space="display-p3", name="proof-p3"),
    )


def test_graph_json_round_trip_is_stable_and_renders_identically(tmp_path: Path) -> None:
    graph, srgb_output, p3_output = build_persistable_graph()
    assert graph.output_names == ["main", "proof-p3"]
    assert repr(graph.output_handle("main")).startswith("<calotype.Node")

    first = graph.to_json()
    assert first == graph.to_json()
    saved_before = tmp_path / "before.json"
    graph.save(saved_before)
    assert saved_before.read_text() == first

    loaded = ct.Graph.from_json(first)
    assert loaded.to_json() == first
    round_trip_path = tmp_path / "round-trip.json"
    loaded.save(round_trip_path)
    assert round_trip_path.read_bytes() == saved_before.read_bytes()

    with ct.Engine() as engine:
        for name, expected_pixels in [
            ("main", engine.render(srgb_output, long_edge=48).to_numpy()),
            ("proof-p3", engine.render(p3_output, long_edge=48).to_numpy()),
        ]:
            loaded_result = engine.render(loaded.output_handle(name), long_edge=48)
            assert loaded_result.color_space == ("display-p3" if name == "proof-p3" else "srgb")
            assert np.array_equal(loaded_result.to_numpy(), expected_pixels)

    unchanged = saved_before.read_bytes()
    appended_source = loaded.synthetic_pattern(width=16, height=12)
    appended = loaded.exposure(appended_source, ev=0.2)
    loaded.output(appended, name="later")
    assert saved_before.read_bytes() == unchanged
    assert loaded.to_json() != first

    appended_path = tmp_path / "appended.json"
    loaded.save(appended_path)
    reloaded = ct.Graph.load(appended_path)
    assert reloaded.output_names == ["later", "main", "proof-p3"]
    with ct.Engine() as engine:
        expected = engine.render(loaded.output_handle("later"), long_edge=24).to_numpy()
        actual = engine.render(reloaded.output_handle("later"), long_edge=24).to_numpy()
    assert np.array_equal(actual, expected)


def test_lut_color_conversion_compositing_and_output_policy(tmp_path: Path) -> None:
    cube_path = tmp_path / "identity.cube"
    cube_path.write_text(
        'TITLE "identity"\nLUT_1D_SIZE 3\n0 0 0\n0.5 0.5 0.5\n1 1 1\n',
        encoding="utf-8",
    )
    lut1d = ct.Lut.from_cube(cube_path, color_space="srgb")
    lut3d = ct.Lut.identity_3d(5, color_space="rec2020-linear")
    assert lut1d.format_version == 1
    assert lut1d.color_space == "srgb"
    assert (lut1d.dimension, lut1d.size) == ("1d", 3)
    assert lut1d.id.startswith("sha256:")
    assert lut3d.dimension == "3d"

    graph = ct.Graph()
    source = graph.synthetic_pattern(width=96, height=64)
    mapped3d = graph.lut3d(source, lut3d)
    encoded = graph.convert_color_space(mapped3d, "srgb")
    mapped1d = graph.lut1d(encoded, lut1d)
    working = graph.convert_color_space(mapped1d, "rec2020-linear")
    top = graph.opacity(working, 0.5)
    composed = graph.composite(source, top, mode="screen", opacity=0.7)
    output = graph.output(
        composed,
        color_space="display-p3",
        gamut_mapping="compress",
        dither="ordered-8x8",
    )

    with ct.Engine(memory_budget_mb=8) as engine:
        result = engine.render(output, long_edge=48)
        assert result.color_space == "display-p3"
        pixels = result.to_numpy()
        assert pixels.shape == (32, 48, 3)

        document = graph.to_json()
        assert '"type":"resource.lut"' in document
        assert '"profile_version":1' in document
        assert '"gamut_mapping":"compress"' in document
        assert '"dither":"ordered-8x8"' in document
        loaded = ct.Graph.from_json(document, luts=[lut1d, lut3d])
        assert loaded.to_json() == document
        assert np.array_equal(
            engine.render(loaded.output_handle("main"), long_edge=48).to_numpy(),
            pixels,
        )
        with pytest.raises(ct.GraphError, match="missing LUT binding"):
            ct.Graph.from_json(document)

    bad_cube = tmp_path / "bad.cube"
    bad_cube.write_text("LUT_1D_SIZE 2\n0 0 0\n", encoding="utf-8")
    with pytest.raises(ct.LutError, match="declares 2 entries"):
        ct.Lut.from_cube(bad_cube, color_space="srgb")


def _trilinear_reference(
    table: list[list[list[tuple[float, float, float]]]],
    rgb: tuple[float, float, float],
) -> tuple[float, float, float]:
    size = len(table)
    position = [value * (size - 1) for value in rgb]
    lower = [min(math.floor(value), size - 2) for value in position]
    fraction = [position[index] - lower[index] for index in range(3)]
    result = [0.0, 0.0, 0.0]
    for blue in (0, 1):
        for green in (0, 1):
            for red in (0, 1):
                weight = (
                    (fraction[0] if red else 1.0 - fraction[0])
                    * (fraction[1] if green else 1.0 - fraction[1])
                    * (fraction[2] if blue else 1.0 - fraction[2])
                )
                entry = table[lower[2] + blue][lower[1] + green][lower[0] + red]
                for channel in range(3):
                    result[channel] += weight * entry[channel]
    return result[0], result[1], result[2]


def _patch_gray_values(width: int, patch: tuple[float, float, float, float]) -> list[float]:
    min_x = math.floor(patch[0] * width)
    max_x = math.ceil((patch[0] + patch[2]) * width)
    return [
        math.floor(((pixel + 0.5) / width) * 65535.0 + 0.5) / 65535.0
        for pixel in range(min_x, max_x)
    ]


def test_lut_interpolation_matches_cpu_reference(tmp_path: Path) -> None:
    curve_path = tmp_path / "curve.cube"
    curve_path.write_text(
        "LUT_1D_SIZE 3\n0 0 0\n0.25 0.25 0.25\n1 1 1\n",
        encoding="utf-8",
    )
    curve = ct.Lut.from_cube(curve_path)

    size = 3
    three_d_path = tmp_path / "square.cube"
    lines = [f"LUT_3D_SIZE {size}"]
    table = []
    for blue in range(size):
        plane = []
        for green in range(size):
            row = []
            for red in range(size):
                value = tuple((axis / (size - 1)) ** 2 for axis in (red, green, blue))
                row.append(value)
                lines.append(" ".join(str(channel) for channel in value))
            plane.append(row)
        table.append(plane)
    three_d_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    three_d = ct.Lut.from_cube(three_d_path)

    graph = ct.Graph()
    source = graph.synthetic_pattern(width=1024, height=5)
    one_d_image = graph.lut1d(source, curve)
    three_d_image = graph.lut3d(source, three_d)

    patch = (0.25, 0.0, 0.25, 0.2)
    values = _patch_gray_values(1024, patch)

    def curve_reference(value: float) -> float:
        if value <= 0.5:
            return value * 0.5
        return 0.25 + (value - 0.5) * 1.5

    expected_one_d = np.mean([curve_reference(value) for value in values])
    expected_three_d = np.mean(
        [_trilinear_reference(table, (value, value, value))[0] for value in values]
    )

    with ct.Engine() as engine:
        one_d_analysis = engine.analyze(
            one_d_image,
            bins=8,
            waveform_width=8,
            waveform_levels=8,
            vectorscope_size=8,
            patches=[patch],
        )
        three_d_analysis = engine.analyze(
            three_d_image,
            bins=8,
            waveform_width=8,
            waveform_levels=8,
            vectorscope_size=8,
            patches=[patch],
        )

    np.testing.assert_allclose(
        one_d_analysis.patches[0].rgb_mean,
        np.full(3, expected_one_d),
        rtol=0.0,
        atol=5e-5,
    )
    np.testing.assert_allclose(
        three_d_analysis.patches[0].rgb_mean,
        np.full(3, expected_three_d),
        rtol=0.0,
        atol=5e-5,
    )

    identity = ct.Lut.identity_1d(7)
    identity_image = graph.lut1d(source, identity)
    with ct.Engine() as engine:
        identity_analysis = engine.analyze(
            identity_image,
            bins=8,
            waveform_width=8,
            waveform_levels=8,
            vectorscope_size=8,
            patches=[patch],
        )
    np.testing.assert_allclose(
        identity_analysis.patches[0].rgb_mean,
        np.mean(values),
        rtol=0.0,
        atol=2e-5,
    )

    mismatched = ct.Lut.identity_1d(3, color_space="srgb")
    with pytest.raises(ValueError, match="LUT color space"):
        graph.lut1d(source, mismatched)


def test_lut_identity_changes_cache_and_serialized_binding(tmp_path: Path) -> None:
    graph_a = ct.Graph()
    source_a = graph_a.synthetic_pattern(width=64, height=48)
    lut_a = graph_a.lut1d(source_a, ct.Lut.identity_1d(3))
    output_a = graph_a.output(lut_a)

    graph_b = ct.Graph()
    source_b = graph_b.synthetic_pattern(width=64, height=48)
    curve_path = tmp_path / "cache.cube"
    curve_path.write_text(
        "LUT_1D_SIZE 2\n0 0 0\n0.5 0.5 0.5\n",
        encoding="utf-8",
    )
    curve = ct.Lut.from_cube(curve_path)
    lut_b = graph_b.lut1d(source_b, curve)
    output_b = graph_b.output(lut_b)

    with ct.Engine(memory_budget_mb=16) as engine:
        render_a = engine.render(output_a)
        render_b = engine.render(output_b)
    assert not np.array_equal(render_a.to_numpy(), render_b.to_numpy())
    assert graph_a.to_json() != graph_b.to_json()
    assert '"profile_version":1' in graph_a.to_json()

    loaded = ct.Graph.from_json(graph_a.to_json(), luts=[ct.Lut.identity_1d(3)])
    assert loaded.to_json() == graph_a.to_json()
    with pytest.raises(ct.GraphError, match="missing LUT binding"):
        ct.Graph.from_json(graph_a.to_json())


def test_compositing_alpha_policies_are_tile_safe_and_deterministic() -> None:
    graph = ct.Graph()
    source = graph.synthetic_pattern(width=512, height=256)
    saturated = graph.saturation(source, amount=1.8)
    transparent = graph.opacity(saturated, 0.0)
    transparent_composite = graph.composite(source, transparent, mode="normal")
    opaque_composite = graph.composite(source, saturated, mode="normal", opacity=1.0)

    outputs = [
        graph.output(source),
        graph.output(transparent_composite),
        graph.output(saturated),
        graph.output(opaque_composite),
        graph.output(saturated, gamut_mapping="clip", dither="none"),
        graph.output(saturated, gamut_mapping="compress", dither="none"),
        graph.output(saturated, gamut_mapping="compress", dither="ordered-8x8"),
    ]

    with ct.Engine() as full_engine, ct.Engine(memory_budget_mb=1) as tiled_engine:
        full = [full_engine.render(output) for output in outputs]
        tiled = [tiled_engine.render(output) for output in outputs]

    assert all(result.diagnostics.execution_mode == "full-frame" for result in full)
    assert all(result.diagnostics.execution_mode == "tiled" for result in tiled)
    for full_result, tiled_result in zip(full, tiled):
        assert np.array_equal(full_result.to_numpy(), tiled_result.to_numpy())

    assert np.array_equal(full[0].to_numpy(), full[1].to_numpy())
    assert np.array_equal(full[2].to_numpy(), full[3].to_numpy())
    assert not np.array_equal(full[4].to_numpy(), full[5].to_numpy())
    assert not np.array_equal(full[5].to_numpy(), full[6].to_numpy())

    modes = ["normal", "multiply", "screen", "overlay", "darken", "lighten", "add", "difference"]
    with ct.Engine() as engine:
        for mode in modes:
            first = engine.render(
                graph.output(graph.composite(source, saturated, mode=mode, opacity=0.6))
            ).to_numpy()
            second = engine.render(
                graph.output(graph.composite(source, saturated, mode=mode, opacity=0.6))
            ).to_numpy()
            assert np.array_equal(first, second)

    with pytest.raises(ValueError, match="blend mode"):
        graph.composite(source, saturated, mode="unknown")
    with pytest.raises(ValueError, match="opacity"):
        graph.composite(source, saturated, opacity=1.1)


def test_default_output_names_are_predictable_and_unique() -> None:
    graph = ct.Graph()
    source = graph.synthetic_pattern(width=16, height=12)
    graph.output(source)
    graph.output(source)
    graph.output(source, name="proof")

    assert graph.output_names == ["main", "output-2", "proof"]
    with pytest.raises(ValueError, match="already exists"):
        graph.output(source, name="main")
    with pytest.raises(ValueError, match="does not exist"):
        graph.output_handle("missing")


def test_graph_document_validation_rejects_unknown_data() -> None:
    graph = ct.Graph()
    source = graph.synthetic_pattern(width=16, height=12)
    graph.output(source)
    document = json.loads(graph.to_json())

    def load_with(edit: object) -> ct.Graph:
        candidate = copy.deepcopy(document)
        assert callable(edit)
        edit(candidate)
        return ct.Graph.from_json(json.dumps(candidate, separators=(",", ":")))

    cases = [
        (lambda value: value.__setitem__("schema", "other"), "unsupported graph schema"),
        (lambda value: value.__setitem__("schema_version", 2), "schema version"),
        (lambda value: value.__setitem__("extra", True), "unknown field"),
        (
            lambda value: value["nodes"][0].__setitem__("type", "tone.unknown"),
            "unsupported graph node type",
        ),
        (
            lambda value: value["nodes"][0].__setitem__("version", 2),
            "unsupported version",
        ),
        (
            lambda value: value["nodes"][1]["inputs"][0].__setitem__("kind", "audio"),
            "unknown variant",
        ),
        (
            lambda value: value["nodes"][1]["inputs"][0].__setitem__("node", "n1"),
            "earlier node",
        ),
        (
            lambda value: value["nodes"][0]["params"].__setitem__("extra", 1),
            "unknown field",
        ),
    ]
    for edit, message in cases:
        with pytest.raises(ct.GraphError, match=message):
            load_with(edit)

    with pytest.raises(ct.GraphError, match="invalid graph JSON"):
        ct.Graph.from_json("{")
    with pytest.raises(ct.GraphError, match="missing source binding"):
        ct.Graph.from_json(
            json.dumps(
                {
                    "schema": "calotype.graph",
                    "schema_version": 1,
                    "nodes": [
                        {
                            "id": "n0",
                            "type": "source.photo",
                            "version": 1,
                            "inputs": [],
                            "outputs": [{"name": "image", "kind": "image"}],
                            "params": {
                                "content_hash": "sha256:" + "0" * 64,
                                "decoder": "rawler",
                                "decoder_version": "0.8.0",
                                "format": "ARW",
                                "profile": {
                                    "kind": "rawler-camera-matrix",
                                    "camera_make": "TEST",
                                    "camera_model": "TEST",
                                },
                            },
                        }
                    ],
                    "outputs": [],
                },
                separators=(",", ":"),
            )
        )


def test_spatial_filters_and_imported_raster_masks_round_trip(tmp_path: Path) -> None:
    gray_png = _png(
        4,
        3,
        [
            bytes([0, 0, 255, 255]),
            bytes([0, 0, 255, 255]),
            bytes([0, 0, 255, 255]),
        ],
        color_type=0,
    )
    mask_path = tmp_path / "selection.png"
    mask_path.write_bytes(gray_png)
    mask = ct.RasterMask.from_file(mask_path)
    assert ct.RasterMask.from_bytes(gray_png).id == mask.id
    assert (mask.width, mask.height) == (4, 3)
    assert mask.interpretation == "grayscale"
    assert mask.format == "PNG"
    assert mask.format_version == 1
    assert mask.id.startswith("sha256:")

    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=4, height=3)
        direct = engine.render(graph.output(source))

        identity = graph.gaussian_blur(source, sigma=0.0)
        identity = graph.local_contrast(identity, amount=0.0, sigma=0.01)
        identity = graph.edge_aware_denoise(identity, amount=0.0, sigma=0.0005)
        identity_frame = engine.render(graph.output(identity))
        assert np.array_equal(direct.to_numpy(), identity_frame.to_numpy())

        adjusted = graph.exposure(source, ev=0.5)
        imported = graph.import_mask(source, mask)
        blended = graph.blend(source, adjusted, imported)
        result = engine.render(graph.output(blended))
        assert result.to_numpy().shape == (3, 4, 3)

        document = graph.to_json()
        loaded = ct.Graph.from_json(document, masks=[mask])
        assert set(loaded.output_names) == set(graph.output_names)
        with pytest.raises(ct.GraphError, match="missing raster mask binding"):
            ct.Graph.from_json(document)

    with pytest.raises(ct.MaskError, match="alpha"):
        ct.RasterMask.from_bytes(_png(1, 1, [bytes([1, 2, 3])], color_type=2))
    invalid_graph = ct.Graph()
    invalid_source = invalid_graph.synthetic_pattern()
    with pytest.raises(ValueError):
        invalid_graph.gaussian_blur(invalid_source, sigma=0.1)


def test_raster_mask_alpha_coverage_and_mismatch_errors() -> None:
    alpha_png = _png(
        2,
        1,
        [bytes([200, 10, 10, 0, 10, 200, 10, 255])],
        color_type=6,
    )
    mask = ct.RasterMask.from_bytes(alpha_png)
    assert mask.interpretation == "alpha"
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=4, height=3)
        with pytest.raises(ValueError, match="dimensions"):
            graph.import_mask(source, mask)
        engine.render(graph.output(source))


def test_geometry_nodes_and_explicit_mask_transform() -> None:
    with ct.Engine() as engine:
        graph = ct.Graph()
        source = graph.synthetic_pattern(width=64, height=48)
        cropped = graph.crop(source, x=0.25, y=0.0, width=0.5, height=1.0)
        rotated = graph.rotate(cropped, degrees=90.0)
        scaled = graph.scale(rotated, width=18, height=14)
        source_mask = graph.radial_mask(
            source,
            center_x=0.5,
            center_y=0.5,
            radius_x=0.4,
            radius_y=0.3,
            feather=0.2,
        )
        adjusted = graph.exposure(scaled, ev=1.0)
        with pytest.raises(ValueError, match="mask dimensions|coordinate frame"):
            graph.blend(scaled, adjusted, source_mask)
        transformed = graph.transform_mask(source_mask, scaled)
        blended = graph.blend(scaled, adjusted, transformed)
        result = engine.render(graph.output(blended))
        assert (result.width, result.height) == (18, 14)

        document = graph.to_json()
        loaded = ct.Graph.from_json(document)
        restored = loaded.output_handle("main")
        restored_result = engine.render(restored)
        assert restored_result.to_numpy().shape == (14, 18, 3)

        with pytest.raises(ValueError, match="crop"):
            graph.crop(source, x=0.9, y=0.0, width=0.2, height=1.0)
        with pytest.raises(ValueError, match="rotation"):
            graph.rotate(source, degrees=181.0)
        with pytest.raises(ValueError, match="scale"):
            graph.scale(source, width=0, height=10)
