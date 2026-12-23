"""Benchmark metric table writers."""

from __future__ import annotations

from typing import Any

from plasma_surrogate.core.artifact_store import ArtifactStore


def write_leaderboard(store: ArtifactStore, rows: list[dict[str, Any]]):
    """Keep one comparison table, with optional diagnostics separate."""
    core, diagnostics = [], []
    for row in rows:
        item = row.copy()
        details = item.pop("_diagnostics", None)
        if details:
            diagnostics.append({"model_id": item["model_id"], **details})
        core.append(item)

    def save(name, records):
        header = list(dict.fromkeys(key for item in records for key in item))
        return store.save_csv(name, header, [[item.get(k, "") for k in header] for item in records])

    if diagnostics:
        save("diagnostics/diagnostics.csv", diagnostics)
    return save("leaderboard.csv", core)
