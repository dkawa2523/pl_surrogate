from __future__ import annotations

import csv
from typing import Any
from pathlib import Path

import numpy as np
import pytest

from plasma_surrogate.core.input_modes import input_mode_metadata_keys


@pytest.fixture
def assert_input_mode_metadata_keys():
    """Return assertion helper that verifies canonical input-mode metadata keys."""

    def _assert(payload: dict[str, Any]) -> None:
        missing = [key for key in input_mode_metadata_keys() if key not in payload]
        assert not missing, f"missing input-mode metadata keys: {missing}"

    return _assert


@pytest.fixture
def geometry_root(tmp_path: Path) -> Path:
    """Create minimal geometry dataset root used by infer unit tests."""

    root = tmp_path / "dataset"
    geom = root / "geometry"
    geom.mkdir(parents=True, exist_ok=True)
    mask = np.ones((8, 8), dtype=np.float32)
    mask[0, :] = 0.0
    np.save(geom / "mask_plasma.npy", mask)
    np.save(geom / "eps.npy", np.ones_like(mask, dtype=np.float32))
    np.save(geom / "wafer_mask.npy", np.zeros_like(mask, dtype=np.float32))
    return root


@pytest.fixture
def case_structure_dataset(tmp_path: Path) -> tuple[Path, list[str], dict[str, float]]:
    dataset = tmp_path / "dataset"
    geometry = dataset / "geometry"
    geometry.mkdir(parents=True)
    y, x = np.indices((8, 8), dtype=np.float32)
    plasma = (y > 0).astype(np.float32)
    np.save(geometry / "mask_plasma.npy", plasma)
    np.save(geometry / "eps.npy", np.ones_like(plasma))
    np.save(geometry / "wafer_mask.npy", (y == 7).astype(np.float32))
    case_ids = [f"case_{i:03d}" for i in range(10)]
    held_out_cond = {"power": 2.5}
    with (dataset / "index.csv").open("w", newline="", encoding="utf-8") as f:
        index = csv.writer(f)
        index.writerow(["case_id", "axis", "power", "fields_npz", "structure_npz"])
        for i, case_id in enumerate(case_ids):
            coil_col = 1 + i % 6
            coil = ((x == coil_col) & (y >= 1) & (y <= 4)).astype(np.float32)
            power = float(i) if i < 8 else held_out_cond["power"]
            fields_file, structure_file = f"{case_id}-fields.npz", f"{case_id}-structure.npz"
            np.savez(
                dataset / fields_file,
                potential_v=8.0 + 2.0 * power + 0.3 * y - np.abs(x - coil_col),
                density_m3=(1.0 + 0.2 * power + y / 8.0 + coil) * 1e17,
            )
            np.savez(
                dataset / structure_file,
                mask_plasma=plasma,
                mask_coil=coil,
                valid_field_mask=np.ones_like(plasma),
                outside_mask=1.0 - plasma,
                part_mask_stack=coil[None],
            )
            index.writerow([case_id, 0.0, power, fields_file, structure_file])
    return dataset, case_ids, held_out_cond
