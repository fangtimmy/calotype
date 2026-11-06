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

