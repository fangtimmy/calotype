from __future__ import annotations

import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any

import calotype as ct
import numpy as np

FIXTURE_NAME = "grading-mask-chain-v3"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
ANALYSIS_PERCENTILES = (0.01, 0.50, 0.99)
LUMA_ORACLE_EPSILON = 4.0e-6
ENCODED_LUMA_WEIGHTS = {
    "srgb": np.array((0.212673, 0.715152, 0.072175), dtype=np.float32),
    "display-p3": np.array((0.228975, 0.691739, 0.079287), dtype=np.float32),
}


def build_graph() -> tuple[ct.Node, ct.Node, ct.Node, ct.Node, ct.Node, ct.Mask]:
    graph = ct.Graph()
    source = graph.synthetic_pattern(width=320, height=200)

    image = graph.white_balance(source, temperature=5200.0, tint=8.0)
    image = graph.exposure(image, ev=0.35)
    image = graph.contrast(image, amount=0.18)
    image = graph.shadows(image, amount=0.22)
    image = graph.highlights(image, amount=-0.16)
    image = graph.whites(image, amount=0.08)
    image = graph.blacks(image, amount=-0.12)
    image = graph.rgb_curve(
        image,
        red=[(0.0, -0.04), (0.3, 0.22), (1.0, 1.07)],
        green=[(0.0, 0.0), (1.0, 1.02)],
        blue=[(0.0, 0.02), (0.5, 0.46), (1.0, 0.95)],
    )
    image = graph.oklch_adjust(
        image,
        hue_shift=7.0,
        chroma_scale=1.06,
        lightness_offset=-0.008,
    )
    bands = [(0.0, 1.0, 0.0)] * 8
    bands[0] = (4.0, 1.1, 0.01)
    bands[4] = (-5.0, 0.92, -0.01)
    image = graph.hue_bands(image, bands=bands)
    image = graph.three_way_grade(
        image,
        shadows_hue=215.0,
        shadows_strength=0.18,
        highlights_hue=42.0,
        highlights_strength=0.15,
    )
    image = graph.selective_color(
        image,
        hue=22.0,
        hue_range=38.0,
        feather=12.0,
        saturation_shift=12.0,
        lightness_shift=-3.0,
    )

    adjusted = graph.exposure(image, ev=0.8)
    brush = graph.brush_mask(
        source,
        strokes=[
            ct.BrushStroke(
                points=[(0.18, 0.35), (0.42, 0.58), (0.72, 0.42)],
                radius=0.08,
                hardness=0.6,
                flow=0.85,
            )
        ],
    )
    radial = graph.radial_mask(
        source,
        center_x=0.58,
        center_y=0.48,
        radius_x=0.3,
        radius_y=0.24,
        feather=0.3,
    )
    mask = graph.combine_masks(brush, radial, operation="multiply")
    mask = graph.blur_mask(mask, sigma=0.012)
    localized = graph.blend(image, adjusted, mask)
    transparent_highlight = graph.opacity(graph.exposure(image, ev=1.4), 0.45)
    monochrome = graph.black_white_mix(
        transparent_highlight,
        weights=[0.2, 0.65, 0.15],
    )

    quantization_source = graph.synthetic_pattern(width=97, height=61)
    quantization = graph.output(graph.exposure(quantization_source, ev=-0.5))

    return (
        graph.output(localized, color_space="srgb"),
        graph.output(localized, color_space="display-p3"),
        quantization,
        graph.output(monochrome, color_space="srgb"),
        localized,
        mask,
    )


def png_icc_profile(path: Path) -> bytes:
    data = path.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"{path} is not a PNG")

    offset = len(PNG_SIGNATURE)
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + length]
        offset += 12 + length
        if chunk_type != b"iCCP":
            continue
        _name, compressed = payload.split(b"\0", 1)
        if compressed[0] != 0:
            raise ValueError("unsupported PNG ICC compression method")
        return zlib.decompress(compressed[1:])

    raise ValueError(f"{path} has no iCCP profile")


def png_alpha_channel(path: Path) -> bytes:
    data = path.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"{path} is not a PNG")

    width = height = 0
    bit_depth = color_type = interlace = -1
    compressed = bytearray()
    offset = len(PNG_SIGNATURE)
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + length]
        offset += 12 + length
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
        elif chunk_type == b"IDAT":
            compressed.extend(payload)
    if (bit_depth, color_type, interlace) != (8, 6, 0):
        raise ValueError(
            f"{path} must be an 8-bit non-interlaced RGBA PNG, "
            f"got depth={bit_depth}, color_type={color_type}, interlace={interlace}"
        )

    bytes_per_pixel = 4
    row_bytes = width * bytes_per_pixel
    raw = zlib.decompress(compressed)
    if len(raw) != height * (row_bytes + 1):
        raise ValueError(f"{path} has an unexpected decompressed byte count")
    previous = bytearray(row_bytes)
    alpha = bytearray(width * height)
    for y in range(height):
        row_offset = y * (row_bytes + 1)
        filter_type = raw[row_offset]
        row = bytearray(raw[row_offset + 1 : row_offset + 1 + row_bytes])
        for index in range(row_bytes):
            left = row[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            above = previous[index]
            upper_left = previous[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            if filter_type == 1:
                predictor = left
            elif filter_type == 2:
                predictor = above
            elif filter_type == 3:
                predictor = (left + above) // 2
            elif filter_type == 4:
                estimate = left + above - upper_left
                left_distance = abs(estimate - left)
                above_distance = abs(estimate - above)
                upper_left_distance = abs(estimate - upper_left)
                if left_distance <= above_distance and left_distance <= upper_left_distance:
                    predictor = left
                elif above_distance <= upper_left_distance:
                    predictor = above
                else:
                    predictor = upper_left
            elif filter_type == 0:
                predictor = 0
            else:
                raise ValueError(f"{path} uses unsupported PNG filter {filter_type}")
            row[index] = (row[index] + predictor) & 0xFF
        alpha[y * width : (y + 1) * width] = row[3::bytes_per_pixel]
        previous = row
    return bytes(alpha)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def semantic_icc_sha256(profile: bytes) -> str:
    if len(profile) < 36:
        raise ValueError("ICC profile is shorter than its header")
    normalized = bytearray(profile)
    normalized[24:36] = b"\0" * 12
    return sha256(normalized)


def analysis_manifest(analysis: ct.ImageAnalysis) -> dict[str, Any]:
    diagnostics = analysis.diagnostics
    return {
        "target_kind": analysis.target_kind,
        "diagnostics": {
            "definition_width": diagnostics.definition_width,
            "definition_height": diagnostics.definition_height,
            "execution_width": diagnostics.execution_width,
            "execution_height": diagnostics.execution_height,
            "resampling_policy": diagnostics.resampling_policy,
            "analysis_space": diagnostics.analysis_space,
        },
        "bins": analysis.bins,
        "pixel_count": analysis.pixel_count,
        "waveform_width": analysis.waveform_width,
        "waveform_levels": analysis.waveform_levels,
        "vectorscope_size": analysis.vectorscope_size,
        "rgb_histogram": analysis.rgb_histogram.tolist(),
        "luminance_histogram": analysis.luminance_histogram.tolist(),
        "low_clipping_counts": analysis.low_clipping_counts.tolist(),
        "high_clipping_counts": analysis.high_clipping_counts.tolist(),
        "percentile_levels": list(analysis.percentile_levels),
        "rgb_percentiles": analysis.rgb_percentiles.tolist(),
        "luminance_percentiles": analysis.luminance_percentiles.tolist(),
        "waveform": analysis.waveform.tolist(),
        "vectorscope": analysis.vectorscope.tolist(),
        "patches": [
            {
                "x": patch.x,
                "y": patch.y,
                "width": patch.width,
                "height": patch.height,
                "pixel_count": patch.pixel_count,
                "rgb_mean": list(patch.rgb_mean),
                "rgb_min": list(patch.rgb_min),
                "rgb_max": list(patch.rgb_max),
                "luminance_mean": patch.luminance_mean,
                "luminance_min": patch.luminance_min,
                "luminance_max": patch.luminance_max,
            }
            for patch in analysis.patches
        ],
    }


def mask_analysis_manifest(analysis: ct.MaskAnalysis) -> dict[str, Any]:
    diagnostics = analysis.diagnostics
    return {
        "diagnostics": {
            "definition_width": diagnostics.definition_width,
            "definition_height": diagnostics.definition_height,
            "execution_width": diagnostics.execution_width,
            "execution_height": diagnostics.execution_height,
            "resampling_policy": diagnostics.resampling_policy,
            "analysis_space": diagnostics.analysis_space,
        },
        "bins": analysis.bins,
        "pixel_count": analysis.pixel_count,
        "coverage_min": analysis.coverage_min,
        "coverage_max": analysis.coverage_max,
        "coverage_mean": analysis.coverage_mean,
        "coverage_histogram": analysis.coverage_histogram.tolist(),
    }


def histogram(values: np.ndarray, bins: int) -> np.ndarray:
    indices = histogram_indices(values, bins)
    return np.bincount(indices.ravel(), minlength=bins).astype(np.uint64)


def histogram_indices(values: np.ndarray, bins: int) -> np.ndarray:
    return np.minimum(
        np.floor(np.clip(values, 0.0, 1.0) * np.float32(bins)).astype(np.int64),
        bins - 1,
    )


def histogram_percentiles(counts: np.ndarray, bins: int) -> list[float]:
    total = int(counts.sum())
    result = []
    for percentile in ANALYSIS_PERCENTILES:
        target = percentile * total
        index = int(np.flatnonzero(np.cumsum(counts) >= target)[0])
        result.append((index + 0.5) / bins)
    return result


def encoded_luminance(rgb: np.ndarray, color_space: str) -> np.ndarray:
    weights = ENCODED_LUMA_WEIGHTS[color_space]
    luminance = rgb[..., 0] * weights[0] + rgb[..., 1] * weights[1] + rgb[..., 2] * weights[2]
    return luminance.astype(np.float32)


def waveform_oracle(luminance: np.ndarray, waveform_width: int, waveform_levels: int) -> np.ndarray:
    _height, width = luminance.shape
    x_bins = np.minimum(
        np.arange(width, dtype=np.int64) * waveform_width // width,
        waveform_width - 1,
    )
    level_bins = histogram_indices(luminance, waveform_levels)
    indices = level_bins * waveform_width + x_bins[None, :]
    counts = np.bincount(indices.ravel(), minlength=waveform_levels * waveform_width)
    return counts.astype(np.uint64).reshape(waveform_levels, waveform_width)


def vectorscope_oracle(
    rgb: np.ndarray,
    luminance: np.ndarray,
    color_space: str,
    vectorscope_size: int,
) -> np.ndarray:
    weights = ENCODED_LUMA_WEIGHTS[color_space]
    cb_scale = np.float32(1.0) / (np.float32(2.0) * (np.float32(1.0) - weights[2]))
    cr_scale = np.float32(1.0) / (np.float32(2.0) * (np.float32(1.0) - weights[0]))
    cb = ((rgb[..., 2] - luminance) * cb_scale).astype(np.float32)
    cr = ((rgb[..., 0] - luminance) * cr_scale).astype(np.float32)
    cb_bins = histogram_indices(cb + np.float32(0.5), vectorscope_size)
    cr_bins = histogram_indices(cr + np.float32(0.5), vectorscope_size)
    indices = cr_bins * vectorscope_size + cb_bins
    counts = np.bincount(indices.ravel(), minlength=vectorscope_size**2)
    return counts.astype(np.uint64).reshape(vectorscope_size, vectorscope_size)


def near_bin_boundary(values: np.ndarray, bins: int) -> np.ndarray:
    scaled = np.clip(values, 0.0, 1.0) * np.float32(bins)
    distance = np.minimum(scaled - np.floor(scaled), np.ceil(scaled) - scaled)
    return distance <= np.float32(LUMA_ORACLE_EPSILON * bins)


def luma_sensitivity_bounds(
    rgb: np.ndarray,
    luminance: np.ndarray,
    color_space: str,
    bins: int,
    waveform_levels: int,
    vectorscope_size: int,
) -> dict[str, int]:
    weights = ENCODED_LUMA_WEIGHTS[color_space]
    cb_scale = np.float32(1.0) / (np.float32(2.0) * (np.float32(1.0) - weights[2]))
    cr_scale = np.float32(1.0) / (np.float32(2.0) * (np.float32(1.0) - weights[0]))
    cb = ((rgb[..., 2] - luminance) * cb_scale).astype(np.float32)
    cr = ((rgb[..., 0] - luminance) * cr_scale).astype(np.float32)
    histogram_uncertain = near_bin_boundary(luminance, bins)
    waveform_uncertain = near_bin_boundary(luminance, waveform_levels)
    vector_uncertain = near_bin_boundary(
        cb + np.float32(0.5), vectorscope_size
    ) | near_bin_boundary(cr + np.float32(0.5), vectorscope_size)
    return {
        "luminance_histogram_l1": int(histogram_uncertain.sum()),
        "waveform_l1": int((histogram_uncertain | waveform_uncertain).sum()),
        "vectorscope_l1": 2 * int(vector_uncertain.sum()),
    }


def patch_bounds(
    patch: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int]:
    x, y, patch_width, patch_height = patch
    min_x = min(max(int(np.floor(np.float32(x) * np.float32(width))), 0), width - 1)
    min_y = min(max(int(np.floor(np.float32(y) * np.float32(height))), 0), height - 1)
    max_x = min(
        max(
            int(np.ceil(np.float32(np.float32(x) + np.float32(patch_width)) * np.float32(width))),
            min_x + 1,
        ),
        width,
    )
    max_y = min(
        max(
            int(np.ceil(np.float32(np.float32(y) + np.float32(patch_height)) * np.float32(height))),
            min_y + 1,
        ),
        height,
    )
    return min_x, min_y, max_x, max_y


def output_analysis_oracle(
    pixels: np.ndarray,
    color_space: str,
    bins: int,
    patches: list[tuple[float, float, float, float]],
    waveform_width: int,
    waveform_levels: int,
    vectorscope_size: int,
) -> dict[str, Any]:
    rgb = pixels.astype(np.float32) / np.float32(255.0)
    luminance = encoded_luminance(rgb, color_space)
    rgb_histogram = [histogram(rgb[..., channel], bins).tolist() for channel in range(3)]
    luminance_counts = histogram(luminance, bins)
    waveform = waveform_oracle(luminance, waveform_width, waveform_levels)
    vectorscope = vectorscope_oracle(rgb, luminance, color_space, vectorscope_size)

    patch_oracles = []
    for x, y, width, height in patches:
        min_x, min_y, max_x, max_y = patch_bounds(
            (x, y, width, height), pixels.shape[1], pixels.shape[0]
        )
        rgb_patch = rgb[min_y:max_y, min_x:max_x]
        encoded_patch = pixels[min_y:max_y, min_x:max_x]
        luminance_patch = luminance[min_y:max_y, min_x:max_x]
        rgb_levels = encoded_patch.astype(np.uint64)
        count = int(rgb_patch.shape[0] * rgb_patch.shape[1])
        rgb_sums = rgb_levels.sum(axis=(0, 1), dtype=np.uint64)
        patch_oracles.append(
            {
                "pixel_count": count,
                "rgb_mean": (rgb_sums.astype(np.float64) / count / 255.0).tolist(),
                "rgb_min": rgb_patch.min(axis=(0, 1)).astype(np.float64).tolist(),
                "rgb_max": rgb_patch.max(axis=(0, 1)).astype(np.float64).tolist(),
                "rgb_min_levels": encoded_patch.min(axis=(0, 1)).tolist(),
                "rgb_max_levels": encoded_patch.max(axis=(0, 1)).tolist(),
                "luminance_mean": float(luminance_patch.astype(np.float64).mean()),
                "luminance_min": float(luminance_patch.min()),
                "luminance_max": float(luminance_patch.max()),
            }
        )

    return {
        "bins": bins,
        "pixel_count": int(pixels.shape[0] * pixels.shape[1]),
        "percentile_levels": list(ANALYSIS_PERCENTILES),
        "waveform_width": waveform_width,
        "waveform_levels": waveform_levels,
        "vectorscope_size": vectorscope_size,
        "rgb_histogram": rgb_histogram,
        "luminance_histogram": luminance_counts.tolist(),
        "low_clipping_counts": (pixels == 0).sum(axis=(0, 1)).astype(np.uint64).tolist(),
        "high_clipping_counts": (pixels == 255).sum(axis=(0, 1)).astype(np.uint64).tolist(),
        "rgb_percentiles": [
            histogram_percentiles(histogram(rgb[..., channel], bins), bins) for channel in range(3)
        ],
        "luminance_percentiles": histogram_percentiles(luminance_counts, bins),
        "waveform": waveform.tolist(),
        "vectorscope": vectorscope.tolist(),
        "luma_bounds": luma_sensitivity_bounds(
            rgb,
            luminance,
            color_space,
            bins,
            waveform_levels,
            vectorscope_size,
        ),
        "patches": patch_oracles,
    }


def validate_output_analysis(
    name: str,
    actual: dict[str, Any],
    oracle: dict[str, Any],
    *,
    strict_luma: bool,
) -> None:
    validate_scope_shapes(name, actual)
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
        if actual[field] != oracle[field]:
            raise ValueError(f"{name} analysis {field} does not match the real output")

    if strict_luma:
        for field in (
            "luminance_histogram",
            "luminance_percentiles",
            "waveform",
            "vectorscope",
        ):
            if actual[field] != oracle[field]:
                raise ValueError(f"{name} analysis {field} does not match the real output")
    else:
        validate_bounded_luma(name, actual, oracle)

    if len(actual["patches"]) != len(oracle["patches"]):
        raise ValueError(f"{name} analysis patch count does not match the real output")
    for index, (patch, expected) in enumerate(
        zip(actual["patches"], oracle["patches"], strict=True)
    ):
        if patch["pixel_count"] != expected["pixel_count"]:
            raise ValueError(f"{name} patch {index} selected different pixels")
        for field, level_field in (
            ("rgb_min", "rgb_min_levels"),
            ("rgb_max", "rgb_max_levels"),
        ):
            levels = np.rint(np.asarray(patch[field]) * 255.0).astype(np.int64).tolist()
            if levels != expected[level_field]:
                raise ValueError(
                    f"{name} patch {index} {field} quantizes to {levels}, "
                    f"but the real output has {expected[level_field]}"
                )
        for field in (
            "rgb_mean",
            "luminance_mean",
            "luminance_min",
            "luminance_max",
        ):
            actual_values = np.asarray(patch[field], dtype=np.float64)
            expected_values = np.asarray(expected[field], dtype=np.float64)
            if np.any(np.abs(actual_values - expected_values) > 2.0e-5):
                raise ValueError(f"{name} patch {index} {field} does not match the real output")


def validate_scope_shapes(name: str, analysis: dict[str, Any]) -> None:
    expected_waveform = (analysis["waveform_levels"], analysis["waveform_width"])
    if np.asarray(analysis["waveform"]).shape != expected_waveform:
        raise ValueError(f"{name} waveform shape does not match waveform_levels x waveform_width")
    expected_vectorscope = (analysis["vectorscope_size"], analysis["vectorscope_size"])
    if np.asarray(analysis["vectorscope"]).shape != expected_vectorscope:
        raise ValueError(f"{name} vectorscope shape does not match vectorscope_size")


def bounded_l1(label: str, actual: list[int], expected: list[int], bound: int) -> None:
    actual_array = np.asarray(actual, dtype=np.int64)
    expected_array = np.asarray(expected, dtype=np.int64)
    if actual_array.shape != expected_array.shape:
        raise ValueError(f"{label} shape does not match the real output")
    if int(actual_array.sum()) != int(expected_array.sum()):
        raise ValueError(f"{label} total does not match the real output")
    l1 = int(np.abs(actual_array - expected_array).sum())
    if l1 > bound:
        raise ValueError(f"{label} L1 distance {l1} exceeds the safe bound {bound}")


def validate_bounded_luma(
    name: str,
    actual: dict[str, Any],
    oracle: dict[str, Any],
) -> None:
    pixel_count = oracle["pixel_count"]
    for field in ("luminance_histogram", "waveform", "vectorscope"):
        if int(np.asarray(actual[field], dtype=np.int64).sum()) != pixel_count:
            raise ValueError(f"{name} analysis {field} total does not cover every pixel")

    bounds = oracle["luma_bounds"]
    bounded_l1(
        f"{name} analysis luminance_histogram",
        actual["luminance_histogram"],
        oracle["luminance_histogram"],
        bounds["luminance_histogram_l1"],
    )
    bounded_l1(
        f"{name} analysis waveform",
        actual["waveform"],
        oracle["waveform"],
        bounds["waveform_l1"],
    )
    bounded_l1(
        f"{name} analysis vectorscope",
        actual["vectorscope"],
        oracle["vectorscope"],
        bounds["vectorscope_l1"],
    )

    expected_percentiles = histogram_percentiles(
        np.asarray(actual["luminance_histogram"], dtype=np.uint64),
        actual["bins"],
    )
    if actual["luminance_percentiles"] != expected_percentiles:
        raise ValueError(
            f"{name} analysis luminance_percentiles do not match its luminance histogram"
        )


def render_output(
    engine: ct.Engine,
    output: ct.Node,
    name: str,
    output_dir: Path,
    patches: list[tuple[float, float, float, float]] | None = None,
    cross_platform_analysis: bool = True,
    expected_alpha: int | None = None,
) -> dict[str, Any]:
    if patches is None:
        patches = [
            (0.10, 0.10, 0.20, 0.20),
            (0.55, 0.35, 0.30, 0.30),
        ]
    result = engine.render(output, long_edge=160)
    png_path = output_dir / f"{name}.png"
    rgb_path = output_dir / f"{name}.rgb"
    alpha_path = output_dir / f"{name}.alpha"
    result.save(png_path)
    pixels = result.to_numpy(max_edge=160)
    pixel_bytes = pixels.tobytes(order="C")
    rgb_path.write_bytes(pixel_bytes)
    alpha = png_alpha_channel(png_path)
    if expected_alpha is not None and any(value != expected_alpha for value in alpha):
        raise ValueError(f"{name} alpha channel does not equal {expected_alpha}")
    alpha_path.write_bytes(alpha)
    analysis = engine.analyze(
        output,
        bins=64,
        waveform_width=32,
        waveform_levels=16,
        vectorscope_size=32,
        patches=list(patches),
        long_edge=160,
    )
    analysis_data = analysis_manifest(analysis)
    oracle = output_analysis_oracle(
        pixels,
        result.color_space,
        64,
        patches,
        waveform_width=32,
        waveform_levels=16,
        vectorscope_size=32,
    )
    validate_output_analysis(
        name,
        analysis_data,
        oracle,
        strict_luma=cross_platform_analysis,
    )

    stats = result.stats
    icc = png_icc_profile(png_path)
    diagnostics = result.diagnostics
    return {
        "width": result.width,
        "height": result.height,
        "color_space": result.color_space,
        "diagnostics": {
            "definition_width": diagnostics.definition_width,
            "definition_height": diagnostics.definition_height,
            "execution_width": diagnostics.execution_width,
            "execution_height": diagnostics.execution_height,
            "resampling_policy": diagnostics.resampling_policy,
        },
        "stats": {
            "width": stats.width,
            "height": stats.height,
            "color_space": stats.color_space,
            "channel_min": list(stats.channel_min),
            "channel_max": list(stats.channel_max),
            "mean_luminance": stats.mean_luminance,
            "low_clipping_percent": stats.low_clipping_percent,
            "high_clipping_percent": stats.high_clipping_percent,
        },
        "png": {
            "bytes": png_path.stat().st_size,
            "sha256": sha256(png_path.read_bytes()),
        },
        "icc": {
            "bytes": len(icc),
            "semantic_sha256": semantic_icc_sha256(icc),
            "description": "Display P3" if name == "display-p3" else "sRGB",
        },
        "pixels": {
            "file": rgb_path.name,
            "bytes": len(pixel_bytes),
            "sha256": sha256(pixel_bytes),
        },
        "alpha": {
            "file": alpha_path.name,
            "bytes": len(alpha),
            "sha256": sha256(alpha),
            "minimum": min(alpha),
            "maximum": max(alpha),
            "distinct": len(set(alpha)),
        },
        "cross_platform_analysis": cross_platform_analysis,
        "analysis": analysis_data,
        "analysis_oracle": oracle,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    (
        srgb_output,
        p3_output,
        quantization_output,
        monochrome_output,
        upstream_image,
        mask,
    ) = build_graph()

    geometry_graph = ct.Graph()
    geometry_source = geometry_graph.synthetic_pattern(width=320, height=200)
    cropped = geometry_graph.crop(
        geometry_source,
        x=0.08,
        y=0.10,
        width=0.84,
        height=0.80,
    )
    rotated = geometry_graph.rotate(cropped, degrees=-3.0)
    scaled = geometry_graph.scale(rotated, width=310, height=230)
    geometry_mask = geometry_graph.radial_mask(
        geometry_source,
        center_x=0.5,
        center_y=0.5,
        radius_x=0.4,
        radius_y=0.3,
        feather=0.2,
    )
    aligned_mask = geometry_graph.transform_mask(geometry_mask, scaled)
    adjusted = geometry_graph.exposure(scaled, ev=0.35)
    geometry_blend = geometry_graph.blend(scaled, adjusted, aligned_mask)
    geometry_output = geometry_graph.output(geometry_blend, color_space="srgb")

    with ct.Engine() as engine:
        manifest = {
            "schema_version": 3,
            "fixture": FIXTURE_NAME,
            "platform": args.platform,
            "adapter": engine.adapter_info,
            "capabilities": {
                "max_texture_dimension_2d": engine.capabilities.max_texture_dimension_2d,
                "max_storage_buffer_binding_size": (
                    engine.capabilities.max_storage_buffer_binding_size
                ),
                "max_compute_workgroup_size_x": (engine.capabilities.max_compute_workgroup_size_x),
                "max_compute_workgroup_size_y": (engine.capabilities.max_compute_workgroup_size_y),
                "max_compute_workgroup_size_z": (engine.capabilities.max_compute_workgroup_size_z),
                "max_compute_invocations_per_workgroup": (
                    engine.capabilities.max_compute_invocations_per_workgroup
                ),
                "max_compute_workgroups_per_dimension": (
                    engine.capabilities.max_compute_workgroups_per_dimension
                ),
                "rgba32float_storage": engine.capabilities.rgba32float_storage,
                "r32float_storage": engine.capabilities.r32float_storage,
                "rgba8unorm_storage": engine.capabilities.rgba8unorm_storage,
                "rgba32float_filterable": engine.capabilities.rgba32float_filterable,
            },
            "outputs": {
                "srgb": render_output(engine, srgb_output, "srgb", args.output),
                "display-p3": render_output(engine, p3_output, "display-p3", args.output),
                "quantization-boundary": render_output(
                    engine,
                    quantization_output,
                    "quantization-boundary",
                    args.output,
                    patches=[(76.01 / 97.0, 55.01 / 61.0, 0.99 / 97.0, 0.99 / 61.0)],
                    cross_platform_analysis=False,
                ),
                "monochrome-alpha": render_output(
                    engine,
                    monochrome_output,
                    "monochrome-alpha",
                    args.output,
                    cross_platform_analysis=False,
                    expected_alpha=115,
                ),
                "geometry": render_output(
                    engine,
                    geometry_output,
                    "geometry",
                    args.output,
                    cross_platform_analysis=False,
                ),
            },
            "upstream_image_analysis": analysis_manifest(
                engine.analyze(
                    upstream_image,
                    bins=64,
                    waveform_width=32,
                    waveform_levels=16,
                    vectorscope_size=32,
                    patches=[
                        (0.10, 0.10, 0.20, 0.20),
                        (0.55, 0.35, 0.30, 0.30),
                    ],
                    long_edge=160,
                )
            ),
            "mask_analysis": mask_analysis_manifest(engine.analyze(mask, bins=64, long_edge=160)),
        }

    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
