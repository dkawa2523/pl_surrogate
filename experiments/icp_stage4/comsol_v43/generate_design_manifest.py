#!/usr/bin/env python
"""Generate the frozen ICP v43 structure and operation manifests.

The generated files contain inputs only.  No synthetic plasma field is ever
treated as truth.  Adaptive rows are deterministic geometry-coverage choices
until an interim-model acquisition file is supplied, in which case those 20
rows are replaced while the frozen validation/test families remain unchanged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / "data/designs/icp_v43_structure_600"
R_BOUNDS = (2.0, 30.0)
Z_CLEARANCE_BOUNDS = (0.5, 4.5)
WIDTH_BOUNDS = (0.65, 1.35)
HEIGHT_BOUNDS = (0.65, 1.35)
MAX_SLOTS = 6
SEED = 43017

OPERATIONS = (
    ("center", 1758.995, 0.017931),
    ("low_low", 1141.205, 0.0073285),
    ("high_low", 2409.130, 0.0073285),
    ("low_high", 1141.205, 0.0405195),
    ("high_high", 2409.130, 0.0405195),
)

LAYOUT_FIELDS = [
    "case_id",
    "coil_index",
    "active",
    "order",
    "r_min",
    "r_max",
    "z_min",
    "z_max",
    "r_center",
    "z_center",
    "width",
    "height",
    "pitch",
]


@dataclass(frozen=True)
class Coil:
    r_center: float
    z_clearance: float
    width: float
    height: float

    @property
    def r_min(self) -> float:
        return self.r_center - 0.5 * self.width

    @property
    def r_max(self) -> float:
        return self.r_center + 0.5 * self.width

    @property
    def z_min(self) -> float:
        return 14.0 + self.z_clearance

    @property
    def z_max(self) -> float:
        return self.z_min + self.height

    @property
    def z_center(self) -> float:
        return self.z_min + 0.5 * self.height


@dataclass(frozen=True)
class Layout:
    layout_id: str
    design_family_id: str
    split: str
    stage: str
    kind: str
    anchor_layout_id: str
    coils: tuple[Coil, ...]
    selection_method: str


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _regular_coils(n: int, *, compact: bool = False) -> tuple[Coil, ...]:
    left, right = ((6.0, 24.0) if compact else (4.0, 26.0))
    width = 1.1 if compact else 1.0
    height = 1.1 if compact else 1.0
    clearance = 1.5 if compact else 2.5
    return tuple(
        Coil(float(r), clearance, width, height)
        for r in np.linspace(left, right, n, dtype=np.float64)
    )


def _validate_coils(coils: tuple[Coil, ...]) -> None:
    if not 2 <= len(coils) <= MAX_SLOTS:
        raise ValueError(f"coil count outside 2..{MAX_SLOTS}: {len(coils)}")
    ordered = tuple(sorted(coils, key=lambda item: item.r_center))
    if coils != ordered:
        raise ValueError("coils must be ordered by radial center")
    for coil in coils:
        if not WIDTH_BOUNDS[0] <= coil.width <= WIDTH_BOUNDS[1]:
            raise ValueError(f"width outside bounds: {coil}")
        if not HEIGHT_BOUNDS[0] <= coil.height <= HEIGHT_BOUNDS[1]:
            raise ValueError(f"height outside bounds: {coil}")
        if not Z_CLEARANCE_BOUNDS[0] <= coil.z_clearance <= Z_CLEARANCE_BOUNDS[1]:
            raise ValueError(f"clearance outside bounds: {coil}")
        if coil.r_min < R_BOUNDS[0] or coil.r_max > R_BOUNDS[1]:
            raise ValueError(f"radial rectangle outside bounds: {coil}")
    for left, right in zip(coils[:-1], coils[1:], strict=True):
        gap = right.r_min - left.r_max
        required = 0.5 * max(left.width, right.width)
        if gap + 1.0e-10 < required:
            raise ValueError(f"gap={gap} below required={required}")


def _random_feasible_coils(rng: np.random.Generator, n: int) -> tuple[Coil, ...]:
    widths = rng.uniform(*WIDTH_BOUNDS, size=n)
    heights = rng.uniform(*HEIGHT_BOUNDS, size=n)
    clearances = rng.uniform(*Z_CLEARANCE_BOUNDS, size=n)
    required_gaps = np.asarray(
        [0.5 * max(widths[i], widths[i + 1]) for i in range(n - 1)], dtype=np.float64
    )
    free = (R_BOUNDS[1] - R_BOUNDS[0]) - float(np.sum(widths)) - float(np.sum(required_gaps))
    if free <= 0.0:
        raise RuntimeError("internal sampling error: no free radial span")
    extras = rng.dirichlet(np.full(n + 1, 0.55)) * free
    coils: list[Coil] = []
    cursor = R_BOUNDS[0] + extras[0]
    for i in range(n):
        center = cursor + 0.5 * widths[i]
        coils.append(Coil(float(center), float(clearances[i]), float(widths[i]), float(heights[i])))
        cursor += widths[i]
        if i < n - 1:
            cursor += required_gaps[i] + extras[i + 1]
    out = tuple(coils)
    _validate_coils(out)
    return out


def _geometry_vector(coils: tuple[Coil, ...]) -> np.ndarray:
    values = np.zeros((MAX_SLOTS, 5), dtype=np.float64)
    for i, coil in enumerate(coils):
        values[i] = (
            (coil.r_center - R_BOUNDS[0]) / (R_BOUNDS[1] - R_BOUNDS[0]),
            (coil.z_clearance - Z_CLEARANCE_BOUNDS[0])
            / (Z_CLEARANCE_BOUNDS[1] - Z_CLEARANCE_BOUNDS[0]),
            (coil.width - WIDTH_BOUNDS[0]) / (WIDTH_BOUNDS[1] - WIDTH_BOUNDS[0]),
            (coil.height - HEIGHT_BOUNDS[0]) / (HEIGHT_BOUNDS[1] - HEIGHT_BOUNDS[0]),
            1.0,
        )
    return values.reshape(-1)


def _maximin(candidates: list[tuple[Coil, ...]], selected: list[tuple[Coil, ...]], count: int) -> list[tuple[Coil, ...]]:
    pool = list(candidates)
    chosen: list[tuple[Coil, ...]] = []
    reference = [_geometry_vector(item) for item in selected]
    while pool and len(chosen) < count:
        distances: list[float] = []
        for candidate in pool:
            vector = _geometry_vector(candidate)
            distances.append(min(float(np.linalg.norm(vector - ref)) for ref in reference))
        index = int(np.argmax(np.asarray(distances)))
        item = pool.pop(index)
        chosen.append(item)
        reference.append(_geometry_vector(item))
    if len(chosen) != count:
        raise RuntimeError("insufficient maximin candidates")
    return chosen


def _replace_one(coils: tuple[Coil, ...], rank: int, **values: float) -> tuple[Coil, ...]:
    changed = list(coils)
    changed[rank] = replace(changed[rank], **values)
    out = tuple(changed)
    _validate_coils(out)
    return out


def _fixed_layouts(rng: np.random.Generator) -> list[Layout]:
    layouts: list[Layout] = []
    for n in range(2, 7):
        family = f"train_fixed_n{n}"
        anchor_id = f"v43_tr_n{n}_anchor_a"
        anchor = _regular_coils(n)
        compact = _regular_coils(n, compact=True)
        target_rank = (n - 1) // 2
        radial_delta = min(0.8, 0.20 * (anchor[target_rank + 1].r_center - anchor[target_rank].r_center)) if target_rank < n - 1 else 0.8
        variants = [
            (anchor_id, "regular_anchor", anchor),
            (f"v43_tr_n{n}_anchor_b", "regular_anchor", compact),
            (
                f"v43_tr_n{n}_radial_minus",
                "single_coil_radial_shift_minus",
                _replace_one(anchor, target_rank, r_center=anchor[target_rank].r_center - radial_delta),
            ),
            (
                f"v43_tr_n{n}_radial_plus",
                "single_coil_radial_shift_plus",
                _replace_one(anchor, target_rank, r_center=anchor[target_rank].r_center + radial_delta),
            ),
            (
                f"v43_tr_n{n}_vertical_minus",
                "single_coil_vertical_shift_minus",
                _replace_one(anchor, target_rank, z_clearance=1.5),
            ),
            (
                f"v43_tr_n{n}_vertical_plus",
                "single_coil_vertical_shift_plus",
                _replace_one(anchor, target_rank, z_clearance=3.5),
            ),
            (
                f"v43_tr_n{n}_width_minus",
                "single_coil_radial_width_minus",
                _replace_one(anchor, target_rank, width=0.70),
            ),
            (
                f"v43_tr_n{n}_width_plus",
                "single_coil_radial_width_plus",
                _replace_one(anchor, target_rank, width=1.30),
            ),
            (
                f"v43_tr_n{n}_height_minus",
                "single_coil_axial_height_minus",
                _replace_one(anchor, target_rank, height=0.70),
            ),
            (
                f"v43_tr_n{n}_height_plus",
                "single_coil_axial_height_plus",
                _replace_one(anchor, target_rank, height=1.30),
            ),
        ]
        pool = [_random_feasible_coils(rng, n) for _ in range(400)]
        irregular = _maximin(pool, [anchor, compact] + [item[2] for item in variants[2:]], 2)
        variants.extend(
            [
                (f"v43_tr_n{n}_irregular_a", "maximin_irregular", irregular[0]),
                (f"v43_tr_n{n}_irregular_b", "maximin_irregular", irregular[1]),
            ]
        )
        for layout_id, kind, coils in variants:
            layouts.append(
                Layout(layout_id, family, "train", "G1", kind, anchor_id, coils, "fixed_paired_design")
            )
    return layouts


def _evaluation_layouts(rng: np.random.Generator, split: str) -> list[Layout]:
    layouts: list[Layout] = []
    prefix = "va" if split == "validation" else "te"
    stage = "G3" if split == "validation" else "G4"
    for n in range(2, 7):
        family = f"{split}_n{n}_frozen"
        anchor_id = f"v43_{prefix}_n{n}_anchor"
        anchor = _regular_coils(n, compact=(split == "test"))
        pool = [_random_feasible_coils(rng, n) for _ in range(650)]
        selected = _maximin(pool, [anchor], 3)
        kinds = ("unknown_gap_topology", "unseen_rank_height_size", "coupled_transform")
        layouts.append(Layout(anchor_id, family, split, stage, "regular_anchor", anchor_id, anchor, "frozen_before_training"))
        for index, (coils, kind) in enumerate(zip(selected, kinds, strict=True), start=1):
            layouts.append(
                Layout(
                    f"v43_{prefix}_n{n}_variant_{index}",
                    family,
                    split,
                    stage,
                    kind,
                    anchor_id,
                    coils,
                    "frozen_maximin_holdout",
                )
            )
    return layouts


def _adaptive_provisional(rng: np.random.Generator, fixed: list[Layout]) -> list[Layout]:
    layouts: list[Layout] = []
    for n in range(2, 7):
        family = f"train_adaptive_n{n}"
        anchor_id = next(item.layout_id for item in fixed if len(item.coils) == n and item.kind == "regular_anchor")
        reference = [item.coils for item in fixed if len(item.coils) == n]
        pool = [_random_feasible_coils(rng, n) for _ in range(1200)]
        chosen = _maximin(pool, reference, 4)
        kinds = ("adaptive_sdf_maximin_a", "adaptive_sdf_maximin_b", "adaptive_disagreement_reserve", "adaptive_interaction")
        for index, (coils, kind) in enumerate(zip(chosen, kinds, strict=True), start=1):
            layouts.append(
                Layout(
                    f"v43_ad_n{n}_{index}",
                    family,
                    "train",
                    "G2",
                    kind,
                    anchor_id,
                    coils,
                    "provisional_geometry_maximin_replace_after_G1",
                )
            )
    return layouts


def build_layouts(seed: int = SEED) -> list[Layout]:
    seed_sequence = np.random.SeedSequence(seed)
    fixed_rng, adaptive_rng, validation_rng, test_rng = [np.random.default_rng(item) for item in seed_sequence.spawn(4)]
    fixed = _fixed_layouts(fixed_rng)
    adaptive = _adaptive_provisional(adaptive_rng, fixed)
    validation = _evaluation_layouts(validation_rng, "validation")
    test = _evaluation_layouts(test_rng, "test")
    layouts = fixed + adaptive + validation + test
    for layout in layouts:
        _validate_coils(layout.coils)
    if len(layouts) != 120 or len({item.layout_id for item in layouts}) != 120:
        raise RuntimeError("v43 layout cardinality contract failed")
    return layouts


def _layout_rows(layout: Layout, case_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for slot in range(MAX_SLOTS):
        if slot < len(layout.coils):
            coil = layout.coils[slot]
            pitch = layout.coils[slot + 1].r_center - coil.r_center if slot + 1 < len(layout.coils) else ""
            rows.append(
                {
                    "case_id": case_id,
                    "coil_index": slot + 1,
                    "active": 1,
                    "order": slot + 1,
                    "r_min": f"{coil.r_min:.12g}",
                    "r_max": f"{coil.r_max:.12g}",
                    "z_min": f"{coil.z_min:.12g}",
                    "z_max": f"{coil.z_max:.12g}",
                    "r_center": f"{coil.r_center:.12g}",
                    "z_center": f"{coil.z_center:.12g}",
                    "width": f"{coil.width:.12g}",
                    "height": f"{coil.height:.12g}",
                    "pitch": f"{pitch:.12g}" if pitch != "" else "",
                }
            )
        else:
            rows.append({"case_id": case_id, "coil_index": slot + 1, "active": 0, "order": ""})
    return rows


def _legacy_projection(layout: Layout) -> dict[str, Any]:
    coils = layout.coils
    widths = np.asarray([item.width for item in coils], dtype=np.float64)
    heights = np.asarray([item.height for item in coils], dtype=np.float64)
    zmins = np.asarray([item.z_min for item in coils], dtype=np.float64)
    centers = np.asarray([item.r_center for item in coils], dtype=np.float64)
    equally_sized = bool(np.ptp(widths) < 1.0e-10 and np.ptp(heights) < 1.0e-10 and abs(widths[0] - heights[0]) < 1.0e-10)
    equally_high = bool(np.ptp(zmins) < 1.0e-10)
    equally_spaced = bool(len(centers) <= 2 or np.ptp(np.diff(centers)) < 1.0e-10)
    representable = equally_sized and equally_high and equally_spaced
    mean_side = float(np.mean(0.5 * (widths + heights)))
    return {
        "llcoil": mean_side,
        "rrc": float(coils[0].r_min),
        "nncoil": len(coils),
        "rrce": float(coils[-1].r_min + (centers[-1] - centers[0]) / max(len(coils) - 1, 1)),
        "zzc": float(np.mean(zmins) - 14.0),
        "legacy_dimension_representable": int(representable),
        "legacy_projection_rule": "mean_side_first_edge_mean_z_equal_pitch_projection_v1",
    }


def generate(output_root: Path, *, seed: int = SEED) -> dict[str, Any]:
    layouts = build_layouts(seed)
    output_root.mkdir(parents=True, exist_ok=True)
    layout_dir = output_root / "layouts"
    case_layout_dir = output_root / "structure" / "coil_layout"
    layout_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    gate0_ids: list[str] = []
    for layout in layouts:
        projection = _legacy_projection(layout)
        layout_rel = Path("layouts") / f"{layout.layout_id}__coil_layout.csv"
        _write_csv(output_root / layout_rel, _layout_rows(layout, layout.layout_id), LAYOUT_FIELDS)
        layout_row = {
            "layout_id": layout.layout_id,
            "design_family_id": layout.design_family_id,
            "split": layout.split,
            "stage": layout.stage,
            "layout_kind": layout.kind,
            "anchor_layout_id": layout.anchor_layout_id,
            "selection_method": layout.selection_method,
            "coil_count": len(layout.coils),
            "layout_csv": layout_rel.as_posix(),
            **projection,
        }
        layout_rows.append(layout_row)
        for operation_order, (operation_id, pp, pp0) in enumerate(OPERATIONS):
            case_id = f"{layout.layout_id}__{operation_id}"
            case_layout_rel = Path("structure") / "coil_layout" / f"{case_id}__coil_layout.csv"
            _write_csv(output_root / case_layout_rel, _layout_rows(layout, case_id), LAYOUT_FIELDS)
            case_rows.append(
                {
                    "case_id": case_id,
                    "layout_id": layout.layout_id,
                    "design_family_id": layout.design_family_id,
                    "split": layout.split,
                    "stage": layout.stage,
                    "layout_kind": layout.kind,
                    "anchor_layout_id": layout.anchor_layout_id,
                    "selection_method": layout.selection_method,
                    "operation_id": operation_id,
                    "operation_order": operation_order,
                    "pp": pp,
                    "pp0": pp0,
                    "coil_layout_csv": case_layout_rel.as_posix(),
                    "solver_status": "pending_high_fidelity",
                    **projection,
                }
            )
            if layout.layout_id.endswith("anchor_a") and layout.stage == "G1":
                gate0_ids.append(case_id)
    layout_fields = list(layout_rows[0])
    case_fields = list(case_rows[0])
    _write_csv(output_root / "design_manifest.csv", layout_rows, layout_fields)
    _write_csv(output_root / "cases.csv", case_rows, case_fields)
    gate0_set = set(gate0_ids)
    _write_csv(output_root / "cases_gate0.csv", [row for row in case_rows if row["case_id"] in gate0_set], case_fields)
    _write_csv(output_root / "cases_g1_fixed.csv", [row for row in case_rows if row["stage"] == "G1"], case_fields)
    _write_csv(output_root / "cases_g2_adaptive_provisional.csv", [row for row in case_rows if row["stage"] == "G2"], case_fields)
    _write_csv(output_root / "cases_g3_validation.csv", [row for row in case_rows if row["stage"] == "G3"], case_fields)
    _write_csv(output_root / "cases_g4_test.csv", [row for row in case_rows if row["stage"] == "G4"], case_fields)
    summary = {
        "schema": "icp_v43_structure_600_design_v1",
        "seed": seed,
        "layout_count": len(layout_rows),
        "case_count": len(case_rows),
        "gate0_case_count": len(gate0_ids),
        "operation_grid": [dict(operation_id=a, pp=b, pp0=c) for a, b, c in OPERATIONS],
        "split_layout_counts": {
            split: sum(row["split"] == split for row in layout_rows)
            for split in ("train", "validation", "test")
        },
        "stage_layout_counts": {
            stage: sum(row["stage"] == stage for row in layout_rows)
            for stage in ("G1", "G2", "G3", "G4")
        },
        "adaptive_status": "provisional geometry-maximin; replace after G1 interim-model acquisition",
        "ground_truth_status": "inputs_only_until_comsol_success_and_QA",
    }
    summary["design_manifest_sha256"] = _sha256(output_root / "design_manifest.csv")
    summary["cases_sha256"] = _sha256(output_root / "cases.csv")
    (output_root / "design_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    print(json.dumps(generate(args.output_root.resolve(), seed=int(args.seed)), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

