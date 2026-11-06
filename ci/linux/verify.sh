#!/usr/bin/env bash
set -euo pipefail

cd /workspace

icd_file="$(find /usr/share/vulkan/icd.d -name 'lvp_icd.*.json' -print -quit)"
if [[ -z "$icd_file" ]]; then
    echo "Mesa lavapipe ICD not found" >&2
    exit 1
fi

export VK_DRIVER_FILES="$icd_file"
export VK_ICD_FILENAMES="$icd_file"

echo "Linux conformance profile:"
vulkaninfo --summary

./scripts/verify.sh linux "${CALOTYPE_ARTIFACTS_DIR:-/tmp/calotype-artifacts}"

python3 - "$CALOTYPE_ARTIFACTS_DIR" <<'PY'
import json
import pathlib
import sys

manifest = json.loads(
    (pathlib.Path(sys.argv[1]) / "conformance" / "manifest.json").read_text()
)
adapter = manifest["adapter"]
name = adapter["name"].lower()
if adapter["backend"].lower() != "vulkan":
    raise SystemExit(f"expected Vulkan backend, got {adapter['backend']!r}")
if "llvmpipe" not in name and "lavapipe" not in name:
    raise SystemExit(f"expected Mesa lavapipe adapter, got {adapter['name']!r}")
print(f"validated Linux adapter: {adapter['name']} via {adapter['backend']}")
PY

