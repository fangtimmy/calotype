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


def load_manifest(root: Path) -> dict[str, Any]:
    return json.loads((root / "manifest.json").read_text())


def require_equal(label: str, reference: Any, candidate: Any) -> None:
    if reference != candidate:
        raise SystemExit(f"{label}: reference={reference!r}, candidate={candidate!r}")


def compare_output(
    name: str,
    reference_root: Path,
    candidate_root: Path,
    reference: dict[str, Any],
    candidate: dict[str, Any],
    require_identical_pixels: bool,
) -> None:
    for field in ("width", "height", "color_space", "diagnostics", "icc"):
        require_equal(f"{name}.{field}", reference[field], candidate[field])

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

    expected = (reference_root / reference["pixels"]["file"]).read_bytes()
    actual = (candidate_root / candidate["pixels"]["file"]).read_bytes()
    if len(expected) != len(actual):
        raise SystemExit(f"{name}: pixel byte lengths differ")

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

    print(
        f"{name}: max_delta={max_delta} rmse={rmse:.6f} "
        f"normalized_rmse={normalized_rmse:.8f} psnr={psnr:.2f}dB "
        f"changed={differing_percent:.3f}%"
    )

    if require_identical_pixels:
        require_equal(f"{name}.pixels", expected, actual)
        return
    if max_delta > MAX_CHANNEL_DELTA:
        raise SystemExit(f"{name}: max channel delta {max_delta} exceeds {MAX_CHANNEL_DELTA}")
    if normalized_rmse > MAX_NORMALIZED_RMSE:
        raise SystemExit(
            f"{name}: normalized RMSE {normalized_rmse:.8f} exceeds {MAX_NORMALIZED_RMSE:.8f}"
        )
    if psnr < MIN_PSNR_DB:
        raise SystemExit(f"{name}: PSNR {psnr:.2f} dB is below {MIN_PSNR_DB:.2f} dB")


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

    print(
        f"conformance passed: {reference['platform']} vs {candidate['platform']} "
        f"({reference['adapter']['name']} / {candidate['adapter']['name']})"
    )


if __name__ == "__main__":
    main()
