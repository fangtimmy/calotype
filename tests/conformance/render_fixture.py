from __future__ import annotations

import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any

import calotype as ct

FIXTURE_NAME = "grading-mask-chain-v1"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def build_graph() -> tuple[ct.Node, ct.Node]:
    graph = ct.Graph()
    source = graph.synthetic_pattern(width=320, height=200)

    image = graph.white_balance(source, temperature=5200.0, tint=8.0)
    image = graph.exposure(image, ev=0.35)
    image = graph.contrast(image, amount=0.18)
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

    return (
        graph.output(localized, color_space="srgb"),
        graph.output(localized, color_space="display-p3"),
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


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def semantic_icc_sha256(profile: bytes) -> str:
    if len(profile) < 36:
        raise ValueError("ICC profile is shorter than its header")
    normalized = bytearray(profile)
    normalized[24:36] = b"\0" * 12
    return sha256(normalized)


def render_output(
    engine: ct.Engine,
    output: ct.Node,
    name: str,
    output_dir: Path,
) -> dict[str, Any]:
    result = engine.render(output, long_edge=160)
    png_path = output_dir / f"{name}.png"
    rgb_path = output_dir / f"{name}.rgb"
    result.save(png_path)
    pixels = result.to_numpy(max_edge=160)
    pixel_bytes = pixels.tobytes(order="C")
    rgb_path.write_bytes(pixel_bytes)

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
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    srgb_output, p3_output = build_graph()

    with ct.Engine() as engine:
        manifest = {
            "schema_version": 1,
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
            },
        }

    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
