#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: scripts/verify.sh PLATFORM ARTIFACTS_DIR" >&2
    exit 2
fi

platform="$1"
artifacts="$2"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mkdir -p "$artifacts/dist"
cd "$root"

uv sync --frozen --no-install-project

cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

uv run --no-sync ruff check python tests examples
uv run --no-sync ruff format --check python tests examples
uv run --no-sync maturin develop --release
uv run --no-sync pytest -q

uv run --no-sync python tests/conformance/render_fixture.py \
    --platform "$platform" \
    --output "$artifacts/conformance"

uv run --no-sync maturin build --release --out "$artifacts/dist"
wheel="$(find "$artifacts/dist" -maxdepth 1 -name '*.whl' -print -quit)"
if [[ -z "$wheel" ]]; then
    echo "maturin did not produce a wheel" >&2
    exit 1
fi

python_bin="$(uv run --no-sync python -c 'import sys; print(sys.executable)')"
PYTHON_BIN="$python_bin" ./scripts/test-installed-wheel.sh \
    "$wheel" "$platform" "$artifacts/wheel-conformance"

uv run --no-sync python tests/conformance/compare.py \
    --reference "$artifacts/conformance" \
    --candidate "$artifacts/wheel-conformance" \
    --require-identical-pixels

echo "verification passed for $platform"
echo "wheel: $wheel"
echo "conformance: $artifacts/conformance"

