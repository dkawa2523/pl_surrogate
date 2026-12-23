"""Artifact persistence for json/csv/npz and plots."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def _json_value(value: Any) -> Any:
    """Represent unavailable numeric measurements as JSON null, without mutation."""
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def dumps_json(payload: Any, **options: Any) -> str:
    """Encode result JSON; numerical APIs retain their own NaN/Inf semantics."""
    return json.dumps(_json_value(payload), allow_nan=False, **options)


class ArtifactStore:
    """Thin wrapper around output directory writes/reads."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, rel_path: str | Path) -> Path:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def save_json(self, rel_path: str | Path, payload: Any) -> Path:
        encoded = dumps_json(payload, indent=2, sort_keys=True)
        path = self._path(rel_path)
        path.write_text(encoded, encoding="utf-8")
        return path

    def load_json(self, rel_path: str | Path) -> Any:
        with (self.root / rel_path).open("r", encoding="utf-8") as f:
            return json.load(f)

    def save_csv(self, rel_path: str | Path, header: list[str], rows: list[list[Any]]) -> Path:
        path = self._path(rel_path)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        return path

    def save_npz(self, rel_path: str | Path, **arrays: np.ndarray) -> Path:
        path = self._path(rel_path)
        np.savez_compressed(path, **arrays)
        return path

    def load_npz(self, rel_path: str | Path) -> dict[str, np.ndarray]:
        data = np.load(self.root / rel_path)
        return {k: data[k] for k in data.files}
