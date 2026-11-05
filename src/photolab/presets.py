from __future__ import annotations

import json
from pathlib import Path

from .edit import Edit


def load_preset(path: str | Path) -> Edit:
    path = Path(path).expanduser()
    data = json.loads(path.read_text(encoding="utf-8"))
    return Edit.model_validate(data)


def save_preset(edit: Edit, path: str | Path) -> Path:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(edit.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_presets(directory: str | Path) -> dict[str, Edit]:
    directory = Path(directory).expanduser()
    if not directory.is_dir():
        return {}
    presets: dict[str, Edit] = {}
    for path in sorted(directory.glob("*.json")):
        try:
            presets[path.stem] = load_preset(path)
        except Exception:
            continue
    return presets
