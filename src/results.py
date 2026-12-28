"""Result files: JSON with one key per line."""

import json
from pathlib import Path


def save_json(path: Path, results: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f' "{key}": {json.dumps(value)}' for key, value in results.items()]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())
