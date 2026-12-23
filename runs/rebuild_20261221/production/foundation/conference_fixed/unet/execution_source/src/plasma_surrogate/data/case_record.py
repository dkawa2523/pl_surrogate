"""Case-level metadata contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class GridDataset:
    """Cases and ordered metadata for a fixed two-dimensional grid."""

    cases: list[dict[str, Any]]
    cond_order: list[str]
    geometry_root: Path
    shape: tuple[int, int]
    structure_root: Path | None = None
    target_metadata: list[dict[str, Any]] = field(default_factory=list)


def split_case_indices(
    split: dict[str, list[str]], case_to_idx: dict[str, int], *, split_name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Locate the cases in a validated split without changing membership order."""
    unknown = {case_id for case_ids in split.values() for case_id in case_ids} - case_to_idx.keys()
    if unknown:
        raise ValueError(f"Split {split_name!r} references unknown cases: {sorted(unknown)}")
    train, val, test = (
        np.asarray([case_to_idx[case_id] for case_id in split[partition]], dtype=np.int64)
        for partition in ("train", "val", "test")
    )
    return train, val, test
