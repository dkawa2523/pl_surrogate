"""Plot physical-part and computational-region SDF maps for one ICP case.

The stored ICP part SDFs use raster-cell (Manhattan-distance) units.  This
script validates the case-level part contract, converts the maps to
centimeters using the isotropic grid spacing, and derives the fixed non-coil
components with exactly the same distance convention.  Inactive coil slots
contain a constant sentinel and are recorded instead of being rendered.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402


DEFAULT_DATASET_ROOT = Path(
    "data/outputs_icp_stage4_enriched_360_csv_npz_core4_part_lite_v2"
)
DEFAULT_INDEX_FILE = Path("index.csv")
DEFAULT_CASE_ID = "case_g005_op06"
DEFAULT_OUT_ROOT = Path("reports/icp_stage4_part_sdf")
FORMATS = ("png", "pdf", "svg")
COMPONENT_SCOPES = ("coils", "noncoil", "physical", "regions", "all")
CANONICAL_PART_IDS = tuple(f"coil_{index:02d}" for index in range(1, 7))
SOLID_COMPONENT_IDS = ("substrate", "dielectric_block", "dielectric_window")
REGION_COMPONENT_IDS = ("plasma_domain", "upper_em_domain")
NONCOIL_COMPONENT_IDS = (*SOLID_COMPONENT_IDS, *REGION_COMPONENT_IDS)

FIXED_GEOMETRY_CM = {
    "chamber_width": 30.0,
    "chamber_height": 22.0,
    "substrate_width": 15.0,
    "substrate_height": 2.0,
    "dielectric_block_right": 20.0,
    "plasma_top": 12.0,
    "dielectric_window_top": 14.0,
}
COMPONENT_CATEGORY = {
    "substrate": "physical_solid",
    "dielectric_block": "physical_solid",
    "dielectric_window": "physical_solid",
    "plasma_domain": "computational_region",
    "upper_em_domain": "computational_region",
}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10.0,
    "axes.labelsize": 10.0,
    "axes.titlesize": 11.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.edgecolor": "#98A2B3",
    "axes.linewidth": 0.8,
    "xtick.color": "#475467",
    "ytick.color": "#475467",
    "text.color": "#1F2937",
    "axes.labelcolor": "#1F2937",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


@dataclass(frozen=True)
class PartSdfCase:
    """Validated SDF payload for one ICP case."""

    case_id: str
    dataset_root: Path
    index_path: Path
    structure_path: Path
    index_row: dict[str, str]
    r_coords: np.ndarray
    z_coords: np.ndarray
    grid_spacing_cm: float
    part_ids: tuple[str, ...]
    active_part_ids: tuple[str, ...]
    inactive_part_ids: tuple[str, ...]
    part_ids_source: str
    active_part_ids_source: str
    part_mask_stack: np.ndarray
    sdf_px: dict[str, np.ndarray]
    noncoil_masks: dict[str, np.ndarray]
    noncoil_sdf_px: dict[str, np.ndarray]
    strict_sign_contradictions: dict[str, int]
    partition_cell_counts: dict[str, int]

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.z_coords.size), int(self.r_coords.size))

    def sdf_cm(self, part_id: str) -> np.ndarray:
        return self.component_sdf_px(part_id) * self.grid_spacing_cm

    def component_sdf_px(self, component_id: str) -> np.ndarray:
        if component_id in self.sdf_px:
            return np.asarray(self.sdf_px[component_id], dtype=np.float64)
        if component_id in self.noncoil_sdf_px:
            return np.asarray(self.noncoil_sdf_px[component_id], dtype=np.float64)
        raise KeyError(f"unknown ICP component: {component_id}")

    def component_mask(self, component_id: str) -> np.ndarray:
        if component_id in self.part_ids:
            return np.asarray(
                self.part_mask_stack[self.part_ids.index(component_id)] > 0.5,
                dtype=bool,
            )
        if component_id in self.noncoil_masks:
            return np.asarray(self.noncoil_masks[component_id], dtype=bool)
        raise KeyError(f"unknown ICP component: {component_id}")

    def component_ids(self, scope: str) -> tuple[str, ...]:
        if scope == "coils":
            return self.active_part_ids
        if scope == "noncoil":
            return SOLID_COMPONENT_IDS
        if scope == "physical":
            return (*SOLID_COMPONENT_IDS, *self.active_part_ids)
        if scope == "regions":
            return REGION_COMPONENT_IDS
        if scope == "all":
            return (*SOLID_COMPONENT_IDS, *self.active_part_ids, *REGION_COMPONENT_IDS)
        raise ValueError(
            f"component_scope must be one of {COMPONENT_SCOPES}, got {scope!r}"
        )


def _read_index_row(index_path: Path, case_id: str) -> dict[str, str]:
    if not index_path.exists():
        raise FileNotFoundError(f"ICP dataset index not found: {index_path}")
    with index_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [
            dict(row)
            for row in csv.DictReader(handle)
            if str(row.get("case_id", "")).strip() == case_id
        ]
    if len(rows) != 1:
        raise ValueError(
            f"expected exactly one index row for case_id={case_id!r}, found {len(rows)}: "
            f"{index_path}"
        )
    return rows[0]


def _read_string_ids(values: np.ndarray, *, name: str) -> tuple[str, ...]:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional string array")
    identifiers = tuple(str(value).strip() for value in array.tolist())
    if any(not identifier for identifier in identifiers):
        raise ValueError(f"{name} must not contain empty identifiers")
    return identifiers


def _uniform_spacing(values: np.ndarray, *, name: str) -> float:
    coords = np.asarray(values, dtype=np.float64)
    if coords.ndim != 1 or coords.size < 2:
        raise ValueError(
            f"{name} must be a one-dimensional coordinate array with at least two cells"
        )
    steps = np.diff(coords)
    if np.any(~np.isfinite(steps)) or np.any(steps <= 0.0):
        raise ValueError(f"{name} must be finite and strictly increasing")
    spacing = float(np.median(steps))
    if not np.allclose(steps, spacing, rtol=1.0e-3, atol=1.0e-6):
        raise ValueError(
            f"{name} must be uniformly spaced to convert pixel SDF values to centimeters"
        )
    return spacing


def _integer_count(raw: str, *, name: str) -> int:
    value = float(raw)
    if not np.isfinite(value) or not value.is_integer():
        raise ValueError(f"{name} must be an integer, got {raw!r}")
    return int(value)


def _boundary_mask(mask: np.ndarray) -> np.ndarray:
    active = np.asarray(mask > 0.5, dtype=bool)
    padded = np.pad(active, 1, mode="constant", constant_values=False)
    up = padded[:-2, 1:-1]
    down = padded[2:, 1:-1]
    left = padded[1:-1, :-2]
    right = padded[1:-1, 2:]
    return (active & (~up | ~down | ~left | ~right)).astype(np.uint8)


def _outside_boundary_mask(mask: np.ndarray) -> np.ndarray:
    active = np.asarray(mask > 0.5, dtype=bool)
    padded = np.pad(active, 1, mode="constant", constant_values=False)
    up = padded[:-2, 1:-1]
    down = padded[2:, 1:-1]
    left = padded[1:-1, :-2]
    right = padded[1:-1, 2:]
    return (~active & (up | down | left | right)).astype(np.uint8)


def _distance_from_seeds(mask: np.ndarray, seed_mask: np.ndarray) -> np.ndarray:
    """Return four-neighbor Manhattan distance within an active mask."""

    active = np.asarray(mask > 0, dtype=bool)
    seeds = np.asarray(seed_mask > 0, dtype=bool) & active
    height, width = active.shape
    if not np.any(seeds):
        return np.zeros((height, width), dtype=np.float32)
    infinity = np.float32(height + width + 1)
    distance = np.where(seeds, np.float32(0.0), infinity).astype(np.float32)
    for column in range(1, width):
        distance[:, column] = np.minimum(
            distance[:, column], distance[:, column - 1] + np.float32(1.0)
        )
    for column in range(width - 2, -1, -1):
        distance[:, column] = np.minimum(
            distance[:, column], distance[:, column + 1] + np.float32(1.0)
        )
    for row in range(1, height):
        distance[row, :] = np.minimum(
            distance[row, :], distance[row - 1, :] + np.float32(1.0)
        )
    for row in range(height - 2, -1, -1):
        distance[row, :] = np.minimum(
            distance[row, :], distance[row + 1, :] + np.float32(1.0)
        )
    distance[~active] = 0.0
    distance[distance >= infinity] = 0.0
    return distance.astype(np.float32)


def signed_manhattan_sdf_px(mask: np.ndarray) -> np.ndarray:
    """Match the stored ICP coil SDF convention for any non-empty 2D mask."""

    active = (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.uint8)
    if not np.any(active):
        raise ValueError("cannot build a signed SDF for an empty component mask")
    inside = _distance_from_seeds(active, _boundary_mask(active))
    outside = _distance_from_seeds(
        (1 - active).astype(np.uint8),
        _outside_boundary_mask(active),
    )
    return np.where(active > 0, -inside, outside).astype(np.float32)


def _strict_sign_contradictions(values: np.ndarray, mask: np.ndarray) -> int:
    active = np.asarray(mask, dtype=bool)
    sdf = np.asarray(values, dtype=np.float64)
    return int(
        np.count_nonzero((sdf < 0.0) & (~active))
        + np.count_nonzero((sdf > 0.0) & active)
    )


def load_case_sdf(
    *,
    dataset_root: Path,
    case_id: str,
    index_file: Path | str = DEFAULT_INDEX_FILE,
) -> PartSdfCase:
    """Load and validate one case from a canonical ICP structure dataset."""

    root = Path(dataset_root)
    requested_index = Path(index_file)
    index_path = (
        requested_index if requested_index.is_absolute() else root / requested_index
    )
    row = _read_index_row(index_path, case_id)
    rel_structure = str(row.get("structure_npz", "")).strip()
    if not rel_structure:
        raise ValueError(
            f"structure_npz is missing for case_id={case_id!r}: {index_path}"
        )
    structure_path = root / rel_structure
    if not structure_path.exists():
        raise FileNotFoundError(f"case structure NPZ not found: {structure_path}")

    with np.load(structure_path, allow_pickle=False) as data:
        required = {
            "r_coords",
            "z_coords",
            "mask_plasma",
            "mask_coil",
            "valid_field_mask",
            "outside_mask",
            "part_mask_stack",
        }
        missing = sorted(required - set(data.files))
        if missing:
            raise ValueError(
                f"case structure NPZ is missing {missing}: {structure_path}"
            )
        r_coords = np.asarray(data["r_coords"], dtype=np.float64)
        z_coords = np.asarray(data["z_coords"], dtype=np.float64)
        case_masks = {
            name: np.asarray(data[name], dtype=np.float32)
            for name in (
                "mask_plasma",
                "mask_coil",
                "valid_field_mask",
                "outside_mask",
            )
        }
        part_mask_stack = np.asarray(data["part_mask_stack"], dtype=np.float32)
        if "part_ids" in data.files:
            part_ids = _read_string_ids(data["part_ids"], name="part_ids")
            part_ids_source = "stored_in_structure_npz"
        else:
            if part_mask_stack.ndim != 3 or part_mask_stack.shape[0] != len(
                CANONICAL_PART_IDS
            ):
                raise ValueError(
                    "cannot infer missing part_ids unless part_mask_stack has exactly "
                    f"{len(CANONICAL_PART_IDS)} canonical coil slots: {structure_path}"
                )
            missing_sdf_keys = sorted(
                f"sdf_{part_id}"
                for part_id in CANONICAL_PART_IDS
                if f"sdf_{part_id}" not in data.files
            )
            if missing_sdf_keys:
                raise ValueError(
                    "cannot infer missing part_ids because canonical coil SDF fields "
                    f"are missing {missing_sdf_keys}: {structure_path}"
                )
            part_ids = CANONICAL_PART_IDS
            part_ids_source = "inferred_from_canonical_six_slot_contract"

        if "active_part_ids" in data.files:
            active_part_ids = _read_string_ids(
                data["active_part_ids"], name="active_part_ids"
            )
            active_part_ids_source = "stored_in_structure_npz"
        else:
            if part_mask_stack.ndim != 3 or part_mask_stack.shape[0] != len(part_ids):
                raise ValueError(
                    "cannot infer missing active_part_ids from malformed "
                    f"part_mask_stack shape {part_mask_stack.shape}: {structure_path}"
                )
            active_part_ids = tuple(
                part_id
                for index, part_id in enumerate(part_ids)
                if np.any(part_mask_stack[index] > 0.5)
            )
            active_part_ids_source = "inferred_from_nonempty_part_masks"

        sdf_px: dict[str, np.ndarray] = {}
        for part_id in part_ids:
            key = f"sdf_{part_id}"
            if key not in data.files:
                raise ValueError(
                    f"case structure NPZ is missing {key!r}: {structure_path}"
                )
            sdf_px[part_id] = np.asarray(data[key], dtype=np.float64)

    if not part_ids or len(set(part_ids)) != len(part_ids):
        raise ValueError(f"part_ids must be non-empty and unique: {part_ids}")
    if not active_part_ids or len(set(active_part_ids)) != len(active_part_ids):
        raise ValueError(
            f"active_part_ids must be non-empty and unique: {active_part_ids}"
        )
    unknown_active = sorted(set(active_part_ids) - set(part_ids))
    if unknown_active:
        raise ValueError(f"active_part_ids are absent from part_ids: {unknown_active}")

    expected_shape = (int(z_coords.size), int(r_coords.size))
    if part_mask_stack.shape != (len(part_ids), *expected_shape):
        raise ValueError(
            "part_mask_stack shape mismatch: "
            f"{part_mask_stack.shape} != {(len(part_ids), *expected_shape)}"
        )
    if np.any(~np.isfinite(part_mask_stack)):
        raise ValueError(
            f"part_mask_stack contains non-finite values: {structure_path}"
        )
    if np.any((part_mask_stack != 0.0) & (part_mask_stack != 1.0)):
        raise ValueError(f"part_mask_stack must be binary: {structure_path}")
    for name, mask in case_masks.items():
        if mask.shape != expected_shape:
            raise ValueError(f"{name} shape mismatch: {mask.shape} != {expected_shape}")
        if np.any(~np.isfinite(mask)):
            raise ValueError(f"{name} contains non-finite values: {structure_path}")
        if np.any((mask != 0.0) & (mask != 1.0)):
            raise ValueError(f"{name} must be binary: {structure_path}")
    for part_id, values in sdf_px.items():
        if values.shape != expected_shape:
            raise ValueError(
                f"sdf_{part_id} shape mismatch: {values.shape} != {expected_shape}"
            )
        if np.any(~np.isfinite(values)):
            raise ValueError(
                f"sdf_{part_id} contains non-finite values: {structure_path}"
            )
        if not np.allclose(values, np.rint(values), rtol=0.0, atol=1.0e-6):
            raise ValueError(
                f"sdf_{part_id} must contain integer-valued grid-cell distances: "
                f"{structure_path}"
            )

    dr = _uniform_spacing(r_coords, name="r_coords")
    dz = _uniform_spacing(z_coords, name="z_coords")
    if not np.isclose(dr, dz, rtol=1.0e-3, atol=1.0e-6):
        raise ValueError(
            "ICP SDF conversion to centimeters requires an isotropic grid: "
            f"dr={dr}, dz={dz}"
        )
    # The coordinates are stored as float32, so remove representation noise
    # from the nominal 0.05 cm grid before converting integer-valued SDFs.
    spacing = float(round(0.5 * (dr + dz), 6))
    grid_edges = (
        float(r_coords[0] - spacing / 2.0),
        float(r_coords[-1] + spacing / 2.0),
        float(z_coords[0] - spacing / 2.0),
        float(z_coords[-1] + spacing / 2.0),
    )
    expected_edges = (
        0.0,
        FIXED_GEOMETRY_CM["chamber_width"],
        0.0,
        FIXED_GEOMETRY_CM["chamber_height"],
    )
    if not np.allclose(grid_edges, expected_edges, rtol=0.0, atol=1.0e-5):
        raise ValueError(
            "ICP grid edges disagree with the verified 30 cm x 22 cm chamber: "
            f"actual={grid_edges}, expected={expected_edges}"
        )

    mask_active = tuple(
        part_id
        for index, part_id in enumerate(part_ids)
        if np.any(part_mask_stack[index] > 0.5)
    )
    if mask_active != active_part_ids:
        raise ValueError(
            "active_part_ids disagree with part_mask_stack: "
            f"declared={active_part_ids}, masks={mask_active}"
        )
    if "nncoil" in row and str(row["nncoil"]).strip():
        expected_active = _integer_count(row["nncoil"], name="index.nncoil")
        if expected_active != len(active_part_ids):
            raise ValueError(
                "index.nncoil disagrees with active_part_ids: "
                f"index={expected_active}, active={len(active_part_ids)}"
            )

    active_set = set(active_part_ids)
    inactive_part_ids = tuple(
        part_id for part_id in part_ids if part_id not in active_set
    )
    inactive_sentinel_px = float(max(expected_shape))
    strict_sign_contradictions: dict[str, int] = {}
    for index, part_id in enumerate(part_ids):
        mask = part_mask_stack[index] > 0.5
        values = sdf_px[part_id]
        if part_id in active_set:
            contradictions = _strict_sign_contradictions(values, mask)
            if contradictions:
                raise ValueError(
                    f"sdf_{part_id} strict sign contradicts its part mask at "
                    f"{contradictions} cells"
                )
            if np.ptp(values) <= 0.0:
                raise ValueError(f"active sdf_{part_id} is constant")
            rebuilt = signed_manhattan_sdf_px(mask)
            if not np.array_equal(values, rebuilt):
                mismatch = int(np.count_nonzero(values != rebuilt))
                raise ValueError(
                    f"sdf_{part_id} disagrees with the stored ICP Manhattan-distance "
                    f"convention at {mismatch} cells"
                )
        else:
            if np.any(mask):
                raise ValueError(f"inactive part {part_id} has a non-empty mask")
            if not np.all(values == inactive_sentinel_px):
                raise ValueError(
                    f"inactive sdf_{part_id} must equal the {inactive_sentinel_px:g}-pixel "
                    "sentinel everywhere"
                )
            contradictions = 0
        strict_sign_contradictions[part_id] = contradictions

    r_grid, z_grid = np.meshgrid(r_coords, z_coords)
    plasma = case_masks["mask_plasma"] > 0.5
    aggregate_coils = case_masks["mask_coil"] > 0.5
    valid_field = case_masks["valid_field_mask"] > 0.5
    outside = case_masks["outside_mask"] > 0.5
    active_coil_union = np.any(part_mask_stack > 0.5, axis=0)
    if not np.array_equal(aggregate_coils, active_coil_union):
        mismatch = int(np.count_nonzero(aggregate_coils ^ active_coil_union))
        raise ValueError(
            f"mask_coil disagrees with active part masks at {mismatch} cells"
        )

    substrate = (r_grid < FIXED_GEOMETRY_CM["substrate_width"]) & (
        z_grid < FIXED_GEOMETRY_CM["substrate_height"]
    )
    dielectric_block = (
        (r_grid >= FIXED_GEOMETRY_CM["substrate_width"])
        & (r_grid < FIXED_GEOMETRY_CM["dielectric_block_right"])
        & (z_grid < FIXED_GEOMETRY_CM["substrate_height"])
    )
    dielectric_window = (
        valid_field & (~plasma) & (z_grid < FIXED_GEOMETRY_CM["dielectric_window_top"])
    )
    upper_em_domain = (
        valid_field & (~plasma) & (~dielectric_window) & (~active_coil_union)
    )
    noncoil_masks = {
        "substrate": substrate,
        "dielectric_block": dielectric_block,
        "dielectric_window": dielectric_window,
        "plasma_domain": plasma,
        "upper_em_domain": upper_em_domain,
    }

    expected_outside = substrate | dielectric_block
    expected_valid = ~expected_outside
    expected_plasma = (z_grid < FIXED_GEOMETRY_CM["plasma_top"]) & (~expected_outside)
    expected_window = (z_grid >= FIXED_GEOMETRY_CM["plasma_top"]) & (
        z_grid < FIXED_GEOMETRY_CM["dielectric_window_top"]
    )
    expected_upper_em = (z_grid >= FIXED_GEOMETRY_CM["dielectric_window_top"]) & (
        ~active_coil_union
    )
    fixed_checks = {
        "outside_mask": (outside, expected_outside),
        "valid_field_mask": (valid_field, expected_valid),
        "mask_plasma": (plasma, expected_plasma),
        "dielectric_window": (dielectric_window, expected_window),
        "upper_em_domain": (upper_em_domain, expected_upper_em),
    }
    for name, (actual, expected) in fixed_checks.items():
        if not np.array_equal(actual, expected):
            mismatch = int(np.count_nonzero(actual ^ expected))
            raise ValueError(
                f"{name} disagrees with the verified fixed ICP geometry at "
                f"{mismatch} cells"
            )

    partition_masks = [
        substrate,
        dielectric_block,
        plasma,
        dielectric_window,
        upper_em_domain,
        active_coil_union,
    ]
    partition_count = np.sum(np.stack(partition_masks, axis=0), axis=0)
    uncovered_cells = int(np.count_nonzero(partition_count == 0))
    multiply_covered_cells = int(np.count_nonzero(partition_count > 1))
    if uncovered_cells or multiply_covered_cells:
        raise ValueError(
            "ICP component masks do not form an exact partition: "
            f"uncovered={uncovered_cells}, multiply_covered={multiply_covered_cells}"
        )

    noncoil_sdf_px: dict[str, np.ndarray] = {}
    for component_id, mask in noncoil_masks.items():
        values = signed_manhattan_sdf_px(mask).astype(np.float64)
        contradictions = _strict_sign_contradictions(values, mask)
        if contradictions:
            raise ValueError(
                f"derived sdf_{component_id} strict sign contradicts its mask at "
                f"{contradictions} cells"
            )
        noncoil_sdf_px[component_id] = values
        strict_sign_contradictions[component_id] = contradictions

    partition_cell_counts = {
        "substrate": int(np.count_nonzero(substrate)),
        "dielectric_block": int(np.count_nonzero(dielectric_block)),
        "plasma_domain": int(np.count_nonzero(plasma)),
        "dielectric_window": int(np.count_nonzero(dielectric_window)),
        "upper_em_domain": int(np.count_nonzero(upper_em_domain)),
        "active_coil_union": int(np.count_nonzero(active_coil_union)),
        "uncovered": uncovered_cells,
        "multiply_covered": multiply_covered_cells,
    }

    return PartSdfCase(
        case_id=case_id,
        dataset_root=root,
        index_path=index_path,
        structure_path=structure_path,
        index_row=row,
        r_coords=r_coords,
        z_coords=z_coords,
        grid_spacing_cm=float(spacing),
        part_ids=part_ids,
        active_part_ids=active_part_ids,
        inactive_part_ids=inactive_part_ids,
        part_ids_source=part_ids_source,
        active_part_ids_source=active_part_ids_source,
        part_mask_stack=part_mask_stack,
        sdf_px=sdf_px,
        noncoil_masks=noncoil_masks,
        noncoil_sdf_px=noncoil_sdf_px,
        strict_sign_contradictions=strict_sign_contradictions,
        partition_cell_counts=partition_cell_counts,
    )


def _component_stats(case: PartSdfCase, component_id: str) -> dict[str, Any]:
    values_px = case.component_sdf_px(component_id)
    values_cm = values_px * case.grid_spacing_cm
    mask = case.component_mask(component_id)
    is_coil_slot = component_id in case.part_ids
    if is_coil_slot:
        category = "physical_solid_coil"
        source = "stored_case_sdf"
        active = component_id in case.active_part_ids
    else:
        category = COMPONENT_CATEGORY[component_id]
        source = "derived_from_verified_component_mask"
        active = True
    return {
        "active": active,
        "category": category,
        "sdf_source": source,
        "stored_range_px": [float(np.min(values_px)), float(np.max(values_px))],
        "physical_range_cm": [float(np.min(values_cm)), float(np.max(values_cm))],
        "physical_quantiles_cm": {
            "q01": float(np.quantile(values_cm, 0.01)),
            "q50": float(np.quantile(values_cm, 0.50)),
            "q99": float(np.quantile(values_cm, 0.99)),
        },
        "negative_cells": int(np.count_nonzero(values_px < 0.0)),
        "zero_cells": int(np.count_nonzero(values_px == 0.0)),
        "positive_cells": int(np.count_nonzero(values_px > 0.0)),
        "component_mask_cells": int(np.count_nonzero(mask)),
        "part_mask_cells": int(np.count_nonzero(mask)) if is_coil_slot else None,
        "strict_sign_contradiction_cells": int(
            case.strict_sign_contradictions[component_id]
        ),
        "constant_sentinel": bool(np.ptp(values_px) <= 0.0),
    }


def build_metadata(
    case: PartSdfCase,
    *,
    component_scope: str,
    plotted_component_ids: Sequence[str],
    clip_min_cm: float,
    clip_max_cm: float,
) -> dict[str, Any]:
    condition_keys = ("pp", "pp0", "llcoil", "rrc", "nncoil", "rrce", "zzc")
    conditions = {
        key: float(case.index_row[key])
        for key in condition_keys
        if key in case.index_row and str(case.index_row[key]).strip()
    }
    all_component_ids = (*case.part_ids, *NONCOIL_COMPONENT_IDS)
    raw_min_cm = min(
        float(np.min(case.sdf_cm(component_id)))
        for component_id in plotted_component_ids
    )
    raw_max_cm = max(
        float(np.max(case.sdf_cm(component_id)))
        for component_id in plotted_component_ids
    )
    return {
        "figure": "ICP case-wise component signed-distance-field distributions",
        "case_id": case.case_id,
        "base_case_id": case.index_row.get("base_case_id", ""),
        "conditions_and_geometry_parameters": conditions,
        "coordinate_system": "2D axisymmetric r-z",
        "coordinate_unit": "cm",
        "grid_shape": list(case.shape),
        "grid_spacing_cm": case.grid_spacing_cm,
        "stored_sdf_unit": "grid cells",
        "display_sdf_unit": "cm",
        "distance_metric": "Manhattan (L1) distance on the raster grid",
        "sign_convention": "negative inside part, zero on rasterized boundary band, positive outside",
        "part_ids": list(case.part_ids),
        "active_part_ids": list(case.active_part_ids),
        "inactive_part_ids": list(case.inactive_part_ids),
        "part_identifier_sources": {
            "part_ids": case.part_ids_source,
            "active_part_ids": case.active_part_ids_source,
        },
        "noncoil_physical_solid_ids": list(SOLID_COMPONENT_IDS),
        "computational_region_ids": list(REGION_COMPONENT_IDS),
        "component_scope": component_scope,
        "plotted_component_ids": list(plotted_component_ids),
        "inactive_sentinel_px": float(max(case.shape)),
        "display": {
            "vmin_cm": float(clip_min_cm),
            "vcenter_cm": 0.0,
            "vmax_cm": float(clip_max_cm),
            "raw_plotted_range_cm": [raw_min_cm, raw_max_cm],
            "negative_values_below_vmin_saturated": raw_min_cm < clip_min_cm,
            "positive_values_above_vmax_saturated": raw_max_cm > clip_max_cm,
            "inactive_constant_sentinel_slots_rendered": False,
            "shared_normalization_across_plotted_components": True,
            "boundary_overlay": "component mask contour at level 0.5",
        },
        "component_statistics": {
            component_id: _component_stats(case, component_id)
            for component_id in all_component_ids
        },
        "part_statistics": {
            part_id: _component_stats(case, part_id) for part_id in case.part_ids
        },
        "derived_component_contract": {
            "fixed_geometry_cm": dict(FIXED_GEOMETRY_CM),
            "physical_solids": {
                "substrate": "outside_mask AND r < 15 cm",
                "dielectric_block": "outside_mask AND r >= 15 cm",
                "dielectric_window": "valid_field AND NOT plasma AND z < 14 cm",
            },
            "computational_regions": {
                "plasma_domain": "stored mask_plasma",
                "upper_em_domain": (
                    "valid_field AND NOT plasma AND NOT dielectric_window "
                    "AND NOT active_coil_union"
                ),
            },
            "sdf_generation": (
                "same four-neighbor Manhattan convention as stored coil SDFs; "
                "inside and adjacent outside boundary bands are both zero"
            ),
            "coil_sdf_reconstruction_matches_stored": True,
        },
        "partition_validation": {
            "components": [
                "substrate",
                "dielectric_block",
                "plasma_domain",
                "dielectric_window",
                "upper_em_domain",
                "active_coil_union",
            ],
            "cell_counts": dict(case.partition_cell_counts),
            "exactly_one_component_per_grid_cell": True,
        },
        "excluded_one_dimensional_entities": {
            "entities": ["walls", "axis", "top_dielectric_boundary"],
            "reason": (
                "one-dimensional boundaries have no signed solid interior; "
                "they require a separate unsigned boundary-distance plot"
            ),
        },
        "sources": {
            "dataset_root": str(case.dataset_root),
            "dataset_index": str(case.index_path),
            "structure_npz": str(case.structure_path),
        },
    }


def create_part_sdf_figure(
    case: PartSdfCase,
    *,
    component_scope: str = "coils",
    clip_min_cm: float | None = None,
    clip_max_cm: float = 5.0,
) -> tuple[plt.Figure, dict[str, Any]]:
    """Create shared-scale spatial SDF panels for the selected components."""

    if not np.isfinite(clip_max_cm) or clip_max_cm <= 0.0:
        raise ValueError("clip_max_cm must be finite and positive")
    component_ids = case.component_ids(component_scope)
    if not component_ids:
        raise ValueError("the selected component scope is empty")
    raw_min_cm = min(
        float(np.min(case.sdf_cm(component_id))) for component_id in component_ids
    )
    raw_max_cm = max(
        float(np.max(case.sdf_cm(component_id))) for component_id in component_ids
    )
    if raw_min_cm >= 0.0:
        raise ValueError("plotted component SDFs must contain negative inside values")
    display_min_cm = raw_min_cm if clip_min_cm is None else float(clip_min_cm)
    if not np.isfinite(display_min_cm) or display_min_cm >= 0.0:
        raise ValueError("clip_min_cm must be finite and negative")

    ncols = 2 if len(component_ids) <= 4 else 3
    nrows = int(math.ceil(len(component_ids) / ncols))
    extent = [
        float(case.r_coords[0] - case.grid_spacing_cm / 2.0),
        float(case.r_coords[-1] + case.grid_spacing_cm / 2.0),
        float(case.z_coords[0] - case.grid_spacing_cm / 2.0),
        float(case.z_coords[-1] + case.grid_spacing_cm / 2.0),
    ]
    cmap = LinearSegmentedColormap.from_list(
        "icp_part_sdf",
        ["#2B59C3", "#F7F7F7", "#D55E00"],
        N=256,
    )
    norm = TwoSlopeNorm(
        vmin=display_min_cm,
        vcenter=0.0,
        vmax=float(clip_max_cm),
    )

    with plt.rc_context(STYLE):
        fig, axes_array = plt.subplots(
            nrows,
            ncols,
            figsize=(5.25 * ncols + 0.7, 3.9 * nrows + 0.75),
            squeeze=False,
            layout="constrained",
        )
        axes = list(axes_array.flat)
        image = None
        for panel_index, component_id in enumerate(component_ids):
            ax = axes[panel_index]
            values_cm = case.sdf_cm(component_id)
            image = ax.imshow(
                values_cm,
                origin="lower",
                extent=extent,
                interpolation="nearest",
                cmap=cmap,
                norm=norm,
                aspect="equal",
                rasterized=True,
            )
            ax.contour(
                case.r_coords,
                case.z_coords,
                case.component_mask(component_id).astype(np.float32),
                levels=[0.5],
                colors=["#1F2937"],
                linewidths=0.7,
            )
            minimum = float(np.min(values_cm))
            maximum = float(np.max(values_cm))
            ax.set_title(
                f"{component_id}   |   full range {minimum:.2f} to {maximum:.2f} cm",
                loc="left",
                pad=5.0,
            )
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_xticks(np.arange(0.0, 30.1, 5.0))
            ax.set_yticks(np.arange(0.0, 20.1, 5.0))
            ax.set_xlabel(r"$r$ (cm)")
            ax.set_ylabel(r"$z$ (cm)")
            ax.grid(False)
        for ax in axes[len(component_ids) :]:
            ax.set_visible(False)

        if image is None:
            raise RuntimeError("no component SDF map was rendered")
        clips_below = raw_min_cm < display_min_cm
        clips_above = raw_max_cm > float(clip_max_cm)
        extend = (
            "both"
            if clips_below and clips_above
            else "min"
            if clips_below
            else "max"
            if clips_above
            else "neither"
        )
        colorbar = fig.colorbar(
            image,
            ax=axes[: len(component_ids)],
            fraction=0.032,
            pad=0.025,
            extend=extend,
        )
        colorbar.set_label(
            "Signed Manhattan distance (cm): negative inside, zero at boundary",
            fontsize=9.5,
        )
        colorbar.set_ticks(
            np.concatenate(
                (
                    np.asarray([display_min_cm]),
                    np.linspace(0.0, float(clip_max_cm), num=6),
                )
            )
        )
        colorbar.ax.tick_params(labelsize=8.2, length=2.5)
        colorbar.outline.set_linewidth(0.6)

        title_by_scope = {
            "coils": "ICP coil-wise SDF distributions",
            "noncoil": "ICP fixed non-coil physical-part SDF distributions",
            "physical": "ICP physical-part SDF distributions",
            "regions": "ICP computational-region SDF distributions",
            "all": "ICP component and region SDF distributions",
        }
        fig.suptitle(
            f"{title_by_scope[component_scope]} - {case.case_id}",
            fontsize=14.0,
            weight="bold",
        )
        inactive_note = (
            f"Inactive slots omitted: {', '.join(case.inactive_part_ids)} "
            "(constant sentinel only)"
            if case.inactive_part_ids
            and component_scope in {"coils", "physical", "all"}
            else ""
        )
        source_note = (
            "coil SDFs stored; fixed components derived with the identical grid convention"
            if component_scope in {"noncoil", "physical", "regions", "all"}
            else "coil SDFs loaded from the case structure NPZ"
        )
        note_parts = [
            f"SDF x grid spacing ({case.grid_spacing_cm:.5f} cm)",
            f"display range {display_min_cm:g} to {clip_max_cm:g} cm",
            source_note,
        ]
        if inactive_note:
            note_parts.append(inactive_note)
        fig.text(
            0.5,
            -0.01,
            "  |  ".join(note_parts),
            ha="center",
            va="top",
            fontsize=8.8,
            color="#667085",
        )

    return fig, build_metadata(
        case,
        component_scope=component_scope,
        plotted_component_ids=component_ids,
        clip_min_cm=display_min_cm,
        clip_max_cm=float(clip_max_cm),
    )


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_figure(
    figure: plt.Figure,
    *,
    out_dir: Path,
    prefix: str,
    formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for suffix in dict.fromkeys(formats):
        path = out_dir / f"{prefix}.{suffix}"
        figure.savefig(path, dpi=int(dpi), bbox_inches="tight", pad_inches=0.1)
        outputs.append(path)
    return outputs


def write_metadata(*, out_dir: Path, prefix: str, metadata: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{prefix}_metadata.json"
    path.write_text(
        json.dumps(_json_ready(metadata), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument(
        "--index-file",
        type=Path,
        default=DEFAULT_INDEX_FILE,
        help="dataset index path, relative to --dataset-root unless absolute",
    )
    parser.add_argument("--case-id", default=DEFAULT_CASE_ID)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--prefix", default=None)
    parser.add_argument(
        "--component-scope",
        choices=COMPONENT_SCOPES,
        default="physical",
        help=(
            "coils=active coil slots; noncoil=fixed non-coil solids; "
            "physical=coils plus fixed solids; regions=plasma and upper EM; "
            "all=physical parts plus computational regions"
        ),
    )
    parser.add_argument("--clip-min-cm", type=float, default=None)
    parser.add_argument("--clip-max-cm", type=float, default=5.0)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=FORMATS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    case_id = str(args.case_id).strip()
    if not case_id:
        raise ValueError("case_id must not be empty")
    out_dir = (
        Path(args.out_dir) if args.out_dir is not None else DEFAULT_OUT_ROOT / case_id
    )
    default_suffix = {
        "coils": "coil_sdf_distributions",
        "noncoil": "noncoil_physical_part_sdf_distributions",
        "physical": "part_sdf_distributions",
        "regions": "computational_region_sdf_distributions",
        "all": "all_component_sdf_distributions",
    }[str(args.component_scope)]
    prefix = (
        str(args.prefix).strip()
        if args.prefix is not None
        else f"{case_id}_{default_suffix}"
    )
    if not prefix:
        raise ValueError("prefix must not be empty")
    if int(args.dpi) <= 0:
        raise ValueError("dpi must be positive")

    case = load_case_sdf(
        dataset_root=Path(args.dataset_root),
        case_id=case_id,
        index_file=Path(args.index_file),
    )
    figure, metadata = create_part_sdf_figure(
        case,
        component_scope=str(args.component_scope),
        clip_min_cm=(None if args.clip_min_cm is None else float(args.clip_min_cm)),
        clip_max_cm=float(args.clip_max_cm),
    )
    try:
        outputs = save_figure(
            figure,
            out_dir=out_dir,
            prefix=prefix,
            formats=tuple(args.formats),
            dpi=int(args.dpi),
        )
    finally:
        plt.close(figure)
    metadata["outputs"] = [str(path) for path in outputs]
    metadata_path = write_metadata(
        out_dir=out_dir,
        prefix=prefix,
        metadata=metadata,
    )
    print(f"case_id={case.case_id}")
    print(f"active_parts={','.join(case.active_part_ids)}")
    print(f"inactive_parts={','.join(case.inactive_part_ids)}")
    print(f"component_scope={args.component_scope}")
    print(f"plotted_components={','.join(metadata['plotted_component_ids'])}")
    for path in [*outputs, metadata_path]:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
