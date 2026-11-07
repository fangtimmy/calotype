#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "usage: scripts/test-installed-wheel.sh WHEEL PLATFORM OUTPUT_DIR" >&2
    exit 2
fi

wheel="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
platform="$2"
output="$3"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-python3}"
venv="$(mktemp -d)"

cleanup() {
    rm -rf "$venv"
}
trap cleanup EXIT

uv venv --python "$python_bin" "$venv"
uv pip install --python "$venv/bin/python" "$wheel" "numpy>=2.0"

mkdir -p "$output"
cd "$venv"
"$venv/bin/python" "$root/tests/conformance/render_fixture.py" \
    --platform "$platform-wheel" \
    --output "$output"

# Validate the documented examples against the installed wheel in a clean
# environment. The encoded fixture is generated with the standard library so
# this step has no dependency on the repository's test helpers.
fixture_dir="$(mktemp -d)"
"$venv/bin/python" - "$fixture_dir/encoded.png" <<'PY'
import struct
import sys
import zlib


def chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


width = height = 8
row = bytes(value * 36 for value in range(width)) * 3
raw = b"".join(b"\x00" + row for _ in range(height))
png = (
    b"\x89PNG\r\n\x1a\n"
    + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    + chunk(b"IDAT", zlib.compress(raw))
    + chunk(b"IEND", b"")
)
with open(sys.argv[1], "wb") as handle:
    handle.write(png)
PY

"$venv/bin/python" "$root/examples/synthetic_preview.py"
"$venv/bin/python" "$root/examples/encoded_preview.py" "$fixture_dir/encoded.png"

