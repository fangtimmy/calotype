#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image="${CALOTYPE_LINUX_IMAGE:-calotype-linux-ci:local}"
artifacts="${CALOTYPE_LINUX_ARTIFACTS:-}"
cleanup_dir=""

if [[ -z "$artifacts" ]]; then
    artifacts="$(mktemp -d)"
    cleanup_dir="$artifacts"
fi

cleanup() {
    if [[ -n "$cleanup_dir" ]]; then
        rm -rf "$cleanup_dir"
    fi
}
trap cleanup EXIT

mkdir -p "$artifacts"
artifacts="$(cd "$artifacts" && pwd)"

docker build -f "$root/ci/linux/Dockerfile" -t "$image" "$root"
docker run --rm \
    -e CALOTYPE_ARTIFACTS_DIR=/artifacts \
    -v "$artifacts:/artifacts" \
    "$image"

echo "Linux artifacts: $artifacts"

