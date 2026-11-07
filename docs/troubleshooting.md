# Troubleshooting

## `UnsupportedProfileError`

The embedded ICC profile is invalid or outside the supported subset. Re-export
the image with an sRGB or Display P3 profile, or strip the profile so the
documented untagged convention applies. calotype does not silently substitute a
profile.

## `UnsupportedFormatError`

The container, layout, or a feature such as HEIF/AVIF or a floating-point
encoded image is not supported. Convert to 8-bit or 16-bit JPEG, PNG, or TIFF.

## `DecodeError` / `DecodeLimitError`

The file could not be decoded or exceeded the decoder allocation limit. Check
that the file is intact and its content matches its extension. RAW coverage is
bounded by the pinned rawler version.

## No usable GPU adapter

`Engine()` fails when no adapter can execute the compute path. On Linux, install
a Vulkan driver (a discrete GPU driver, or Mesa lavapipe for correctness-only
runs). macOS uses Metal. See [GPU model](gpu.md#3-adapter-selection).

## `ImageTooLargeError`

The requested dimensions cannot fit an execution plan under the adapter and
memory limits. Render a smaller `long_edge`, or check the adapter limits with
`engine.capabilities`.

## Wrong wheel for this Python or platform

The wheel is `cp310-abi3` for macOS Metal and Linux Vulkan. Install it with the
Python interpreter of a clean environment; a wheel built for another OS or
architecture cannot be imported. Build from source when the matrix does not
cover the target.
