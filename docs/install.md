# Installation

calotype is distributed as a Python wheel with a compiled Rust extension. The
wheel is built with `pyo3` abi3, so one wheel per platform serves every
supported Python.

## Supported matrix

| Platform | Backend | Wheel tag |
| --- | --- | --- |
| macOS | Metal | `macos_*_arm64` / `macos_*_x86_64` |
| Linux | Vulkan | `manylinux_2_35_x86_64` |

- Python `>=3.10`, `cp310-abi3`.
- `numpy >=2.0` is the only runtime dependency.
- No other operating system or architecture is claimed as supported.

## Install from a wheel

```bash
uv pip install --python <venv-python> calotype-0.1.0-cp310-abi3-<platform>.whl "numpy>=2.0"
```

Use the Python from a clean virtual environment so the native extension links
the same interpreter `abi3` was built against.

## Install from source

```bash
uv sync
uv run maturin develop --release
```

The source build needs Rust 1.89 or later and the same system GPU dependencies
as any `wgpu` application. On Linux CI, Mesa lavapipe provides a CPU Vulkan
driver for correctness-only runs.

## Verify the install

```python
import calotype as ct

print(ct.__version__)
with ct.Engine() as engine:
    print(engine.adapter_info)
```

The first released SDK version is `0.1.0`. `ct.__version__` must match the
wheel filename. See [Formats](formats.md), [Color policy](color-policy.md), and
[Troubleshooting](troubleshooting.md).
