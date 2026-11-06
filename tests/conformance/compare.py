from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

MAX_CHANNEL_DELTA = 3
MAX_NORMALIZED_RMSE = 0.003
MIN_PSNR_DB = 40.0
MAX_CHANNEL_STAT_DELTA = 1
MAX_MEAN_LUMINANCE_DELTA = 1.0 / 255.0
MAX_CLIPPING_PERCENT_DELTA = 0.1
MAX_ANALYSIS_SCALAR_DELTA = 2.0e-5
MAX_UPSTREAM_ANALYSIS_COUNT_DELTA = 2


def load_manifest(root: Path) -> dict[str, Any]:
    return json.loads((root / "manifest.json").read_text())


def require_equal(label: str, reference: Any, candidate: Any) -> None:
    if reference != candidate:
        raise SystemExit(f"{label}: reference={reference!r}, candidate={candidate!r}")


def require_close(label: str, reference: Any, candidate: Any, tolerance: float) -> None:
    if isinstance(reference, list):
        if not isinstance(candidate, list) or len(reference) != len(candidate):
            raise SystemExit(f"{label}: reference={reference!r}, candidate={candidate!r}")
        for index, (expected, actual) in enumerate(zip(reference, candidate, strict=True)):
            require_close(f"{label}[{index}]", expected, actual, tolerance)
        return
    if not math.isfinite(reference) or not math.isfinite(candidate):
        same_nan = math.isnan(reference) and math.isnan(candidate)
        same_infinity = math.isinf(reference) and reference == candidate
        if not (same_nan or same_infinity):
            raise SystemExit(
                f"{label}: non-finite mismatch (reference={reference!r}, candidate={candidate!r})"
            )
        return
    delta = abs(reference - candidate)
    if delta > tolerance:
        raise SystemExit(
            f"{label}: delta {delta:.10f} exceeds {tolerance:.10f} "
            f"(reference={reference!r}, candidate={candidate!r})"
        )


def compare_image_analysis(
    name: str,
    reference: dict[str, Any],
    candidate: dict[str, Any],
    *,
    count_bound: int | None = None,
) -> None:
    validate_scope_shapes(f"{name}.reference", reference)
    validate_scope_shapes(f"{name}.candidate", candidate)
    for field in (
        "target_kind",
        "diagnostics",
        "bins",
        "pixel_count",
        "waveform_width",
        "waveform_levels",
        "vectorscope_size",
        "percentile_levels",
    ):
        require_equal(f"{name}.analysis.{field}", reference[field], candidate[field])
    if not count_bound:
        for field in (
            "rgb_histogram",
            "luminance_histogram",
            "low_clipping_counts",
            "high_clipping_counts",
            "rgb_percentiles",
            "luminance_percentiles",
            "waveform",
            "vectorscope",
        ):
            require_equal(f"{name}.analysis.{field}", reference[field], candidate[field])
    else:
        for field in (
            "rgb_histogram",
            "luminance_histogram",
            "waveform",
            "vectorscope",
        ):
            bounded_l1(
                f"{name}.analysis.{field}",
                candidate[field],
                reference[field],
                count_bound,
            )
        for field in ("low_clipping_counts", "high_clipping_counts"):
            bounded_delta(
                f"{name}.analysis.{field}",
                candidate[field],
                reference[field],
                count_bound,
            )
        percentile_tolerance = 1.0 / reference["bins"]
        require_close(
            f"{name}.analysis.rgb_percentiles",
            reference["rgb_percentiles"],
            candidate["rgb_percentiles"],
            percentile_tolerance,
        )
        require_close(
            f"{name}.analysis.luminance_percentiles",
            reference["luminance_percentiles"],
            candidate["luminance_percentiles"],
            percentile_tolerance,
        )

    reference_patches = reference["patches"]
    candidate_patches = candidate["patches"]
    require_equal(
        f"{name}.analysis.patch_count",
        len(reference_patches),
        len(candidate_patches),
    )
    for index, (expected, actual) in enumerate(
        zip(reference_patches, candidate_patches, strict=True)
    ):
        for field in ("x", "y", "width", "height", "pixel_count"):
            require_equal(
                f"{name}.analysis.patches[{index}].{field}",
                expected[field],
                actual[field],
            )
        for field in (
            "rgb_mean",
            "rgb_min",
            "rgb_max",
            "luminance_mean",
            "luminance_min",
            "luminance_max",
        ):
            require_close(
                f"{name}.analysis.patches[{index}].{field}",
                expected[field],
                actual[field],
                MAX_ANALYSIS_SCALAR_DELTA,
            )


def compare_mask_analysis(reference: dict[str, Any], candidate: dict[str, Any]) -> None:
    for field in (
        "diagnostics",
        "bins",
        "pixel_count",
        "coverage_histogram",
    ):
        require_equal(f"mask_analysis.{field}", reference[field], candidate[field])
    for field in ("coverage_min", "coverage_max", "coverage_mean"):
        require_close(
            f"mask_analysis.{field}",
            reference[field],
            candidate[field],
            MAX_ANALYSIS_SCALAR_DELTA,
        )


def compare_analysis_to_output_oracle(
    name: str,
    analysis: dict[str, Any],
    oracle: dict[str, Any],
    *,
    strict_luma: bool,
) -> None:
    validate_scope_shapes(name, analysis)
    for field in (
        "bins",
        "pixel_count",
        "percentile_levels",
        "waveform_width",
        "waveform_levels",
        "vectorscope_size",
        "rgb_histogram",
        "low_clipping_counts",
        "high_clipping_counts",
        "rgb_percentiles",
    ):
        require_equal(f"{name}.analysis_vs_output.{field}", analysis[field], oracle[field])
    if strict_luma:
        for field in (
            "luminance_histogram",
            "luminance_percentiles",
            "waveform",
            "vectorscope",
        ):
            require_equal(
                f"{name}.analysis_vs_output.{field}",
                analysis[field],
                oracle[field],
            )
    else:
        compare_bounded_luma_to_output_oracle(name, analysis, oracle)
    require_equal(
        f"{name}.analysis_vs_output.patch_count",
        len(analysis["patches"]),
        len(oracle["patches"]),
    )
    for index, (patch, expected) in enumerate(
        zip(analysis["patches"], oracle["patches"], strict=True)
    ):
        require_equal(
            f"{name}.analysis_vs_output.patches[{index}].pixel_count",
            patch["pixel_count"],
            expected["pixel_count"],
        )
        for field, level_field in (
            ("rgb_min", "rgb_min_levels"),
            ("rgb_max", "rgb_max_levels"),
        ):
            levels = [round(value * 255.0) for value in patch[field]]
            require_equal(
                f"{name}.analysis_vs_output.patches[{index}].{field}_levels",
                expected[level_field],
                levels,
            )
        for field in (
            "rgb_mean",
            "luminance_mean",
            "luminance_min",
            "luminance_max",
        ):
            require_close(
                f"{name}.analysis_vs_output.patches[{index}].{field}",
                expected[field],
                patch[field],
                MAX_ANALYSIS_SCALAR_DELTA,
            )


def validate_scope_shapes(name: str, analysis: dict[str, Any]) -> None:
    expected_waveform = (analysis["waveform_levels"], analysis["waveform_width"])
    if stacked_shape(analysis["waveform"]) != expected_waveform:
        raise SystemExit(
            f"{name}.analysis waveform shape does not match waveform_levels x waveform_width"
        )
    expected_vectorscope = (analysis["vectorscope_size"], analysis["vectorscope_size"])
    if stacked_shape(analysis["vectorscope"]) != expected_vectorscope:
        raise SystemExit(f"{name}.analysis vectorscope shape does not match vectorscope_size")


def stacked_shape(value: Any) -> tuple[int, ...]:
    shape = []
    while isinstance(value, list):
        shape.append(len(value))
        if not value:
            break
        value = value[0]
    return tuple(shape)


def compare_bounded_luma_to_output_oracle(
    name: str, analysis: dict[str, Any], oracle: dict[str, Any]
) -> None:
    pixel_count = oracle["pixel_count"]
    for field in ("luminance_histogram", "waveform", "vectorscope"):
        if sum(flatten_counts(analysis[field])) != pixel_count:
            raise SystemExit(f"{name}.analysis_vs_output.{field}: total does not cover every pixel")
        bounded_l1(
            f"{name}.analysis_vs_output.{field}",
            analysis[field],
            oracle[field],
            oracle["luma_bounds"][f"{field}_l1"],
        )

    expected_percentiles = percentile_values(
        analysis["luminance_histogram"],
        oracle["percentile_levels"],
    )
    require_equal(
        f"{name}.analysis_vs_output.luminance_percentiles",
        expected_percentiles,
        analysis["luminance_percentiles"],
    )


def flatten_counts(value: Any) -> list[int]:
    if isinstance(value, list):
        return [item for child in value for item in flatten_counts(child)]
    return [value]


def bounded_l1(label: str, actual: Any, expected: Any, bound: int) -> None:
    actual_values = flatten_counts(actual)
    expected_values = flatten_counts(expected)
    require_equal(f"{label}.shape", len(actual_values), len(expected_values))
    require_equal(f"{label}.total", sum(actual_values), sum(expected_values))
    distance = sum(
        abs(actual_value - expected_value)
        for actual_value, expected_value in zip(actual_values, expected_values, strict=True)
    )
    if distance > bound:
        raise SystemExit(f"{label}: L1 distance {distance} exceeds safe bound {bound}")


def bounded_delta(label: str, actual: Any, expected: Any, bound: int) -> None:
    actual_values = flatten_counts(actual)
    expected_values = flatten_counts(expected)
    require_equal(f"{label}.shape", len(actual_values), len(expected_values))
    distance = max(
        (
            abs(actual_value - expected_value)
            for actual_value, expected_value in zip(actual_values, expected_values, strict=True)
        ),
        default=0,
    )
    if distance > bound:
        raise SystemExit(f"{label}: maximum count delta {distance} exceeds safe bound {bound}")


def percentile_values(histogram: list[int], levels: list[float]) -> list[float]:
    values = flatten_counts(histogram)
    total = sum(values)
    result = []
    for percentile in levels:
        target = percentile * total
        cumulative = 0
        for index, count in enumerate(values):
            cumulative += count
            if cumulative >= target:
                result.append((index + 0.5) / len(values))
                break
        else:
            result.append(1.0 - 0.5 / len(values))
    return result


def compare_analysis_structure(
    name: str, reference: dict[str, Any], candidate: dict[str, Any]
) -> None:
    for field in (
        "target_kind",
        "diagnostics",
        "bins",
        "pixel_count",
        "waveform_width",
        "waveform_levels",
        "vectorscope_size",
        "percentile_levels",
    ):
        require_equal(f"{name}.analysis.{field}", reference[field], candidate[field])
    require_equal(
        f"{name}.analysis.patch_count",
        len(reference["patches"]),
        len(candidate["patches"]),
    )
    for index, (expected, actual) in enumerate(
        zip(reference["patches"], candidate["patches"], strict=True)
    ):
        require_equal(
            f"{name}.analysis.patches[{index}].pixel_count",
            expected["pixel_count"],
            actual["pixel_count"],
        )


def compare_output(
    name: str,
    reference_root: Path,
    candidate_root: Path,
    reference: dict[str, Any],
    candidate: dict[str, Any],
    require_identical_pixels: bool,
) -> None:
    for field in (
        "width",
        "height",
        "color_space",
        "diagnostics",
        "icc",
        "cross_platform_analysis",
    ):
        require_equal(f"{name}.{field}", reference[field], candidate[field])

    expected = (reference_root / reference["pixels"]["file"]).read_bytes()
    actual = (candidate_root / candidate["pixels"]["file"]).read_bytes()
    if len(expected) != len(actual):
        raise SystemExit(f"{name}: pixel byte lengths differ")
    require_equal(f"{name}.alpha", reference["alpha"], candidate["alpha"])
    expected_alpha = (reference_root / reference["alpha"]["file"]).read_bytes()
    actual_alpha = (candidate_root / candidate["alpha"]["file"]).read_bytes()
    require_equal(f"{name}.alpha.pixels", expected_alpha, actual_alpha)

    differing_pixels = 0
    max_delta = 0
    squared_sum = 0
    for pixel in range(0, len(expected), 3):
        pixel_delta = 0
        for channel in range(3):
            delta = abs(expected[pixel + channel] - actual[pixel + channel])
            squared_sum += delta * delta
            pixel_delta = max(pixel_delta, delta)
        max_delta = max(max_delta, pixel_delta)
        differing_pixels += pixel_delta > 0

    rmse = math.sqrt(squared_sum / len(expected))
    normalized_rmse = rmse / 255.0
    psnr = math.inf if rmse == 0 else 20.0 * math.log10(255.0 / rmse)
    total_pixels = len(expected) // 3
    differing_percent = 100.0 * differing_pixels / total_pixels
    if require_identical_pixels:
        require_equal(f"{name}.pixels", expected, actual)
    else:
        if max_delta > MAX_CHANNEL_DELTA:
            raise SystemExit(f"{name}: max channel delta {max_delta} exceeds {MAX_CHANNEL_DELTA}")
        if normalized_rmse > MAX_NORMALIZED_RMSE:
            raise SystemExit(
                f"{name}: normalized RMSE {normalized_rmse:.8f} exceeds {MAX_NORMALIZED_RMSE:.8f}"
            )
        if psnr < MIN_PSNR_DB:
            raise SystemExit(f"{name}: PSNR {psnr:.2f} dB is below {MIN_PSNR_DB:.2f} dB")

    if reference["cross_platform_analysis"]:
        compare_image_analysis(
            name,
            reference["analysis"],
            candidate["analysis"],
            count_bound=None if require_identical_pixels else 2 * differing_pixels,
        )
    else:
        compare_analysis_structure(name, reference["analysis"], candidate["analysis"])
    compare_analysis_to_output_oracle(
        f"{name}.reference",
        reference["analysis"],
        reference["analysis_oracle"],
        strict_luma=reference["cross_platform_analysis"],
    )
    compare_analysis_to_output_oracle(
        f"{name}.candidate",
        candidate["analysis"],
        candidate["analysis_oracle"],
        strict_luma=candidate["cross_platform_analysis"],
    )

    reference_stats = reference["stats"]
    candidate_stats = candidate["stats"]
    for field in ("width", "height", "color_space"):
        require_equal(
            f"{name}.stats.{field}",
            reference_stats[field],
            candidate_stats[field],
        )
    for field in ("channel_min", "channel_max"):
        for channel, (expected, actual) in enumerate(
            zip(reference_stats[field], candidate_stats[field], strict=True)
        ):
            if abs(expected - actual) > MAX_CHANNEL_STAT_DELTA:
                raise SystemExit(
                    f"{name}.stats.{field}[{channel}]: {actual} differs from {expected}"
                )
    for field, tolerance in (
        ("mean_luminance", MAX_MEAN_LUMINANCE_DELTA),
        ("low_clipping_percent", MAX_CLIPPING_PERCENT_DELTA),
        ("high_clipping_percent", MAX_CLIPPING_PERCENT_DELTA),
    ):
        delta = abs(reference_stats[field] - candidate_stats[field])
        if delta > tolerance:
            raise SystemExit(f"{name}.stats.{field}: delta {delta:.8f} exceeds {tolerance:.8f}")

    print(
        f"{name}: max_delta={max_delta} rmse={rmse:.6f} "
        f"normalized_rmse={normalized_rmse:.8f} psnr={psnr:.2f}dB "
        f"changed={differing_percent:.3f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--require-identical-pixels", action="store_true")
    args = parser.parse_args()

    reference = load_manifest(args.reference)
    candidate = load_manifest(args.candidate)
    for field in ("schema_version", "fixture"):
        require_equal(field, reference[field], candidate[field])
    require_equal(
        "output names",
        sorted(reference["outputs"]),
        sorted(candidate["outputs"]),
    )

    for name in reference["outputs"]:
        compare_output(
            name,
            args.reference,
            args.candidate,
            reference["outputs"][name],
            candidate["outputs"][name],
            args.require_identical_pixels,
        )
    compare_image_analysis(
        "upstream",
        reference["upstream_image_analysis"],
        candidate["upstream_image_analysis"],
        count_bound=(None if args.require_identical_pixels else MAX_UPSTREAM_ANALYSIS_COUNT_DELTA),
    )
    compare_mask_analysis(reference["mask_analysis"], candidate["mask_analysis"])

    print(
        f"conformance passed: {reference['platform']} vs {candidate['platform']} "
        f"({reference['adapter']['name']} / {candidate['adapter']['name']})"
    )


if __name__ == "__main__":
    main()
