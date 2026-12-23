"""Apply explicit per-coil rectangles to the verified ICP COMSOL geometry."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CoilRectangle:
    index: int
    r_center_cm: float
    z_center_cm: float
    width_cm: float
    height_cm: float

    @property
    def corners(self) -> tuple[tuple[float, float], ...]:
        x0 = self.r_center_cm - 0.5 * self.width_cm
        x1 = self.r_center_cm + 0.5 * self.width_cm
        y0 = self.z_center_cm - 0.5 * self.height_cm
        y1 = self.z_center_cm + 0.5 * self.height_cm
        return ((x0, y0), (x0, y1), (x1, y0), (x1, y1))


def validate_minimum_gap_fraction(value: float) -> float:
    try:
        fraction = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("minimum_gap_fraction must be a finite non-negative number") from error
    if isinstance(value, bool) or not math.isfinite(fraction) or fraction < 0.0:
        raise ValueError("minimum_gap_fraction must be a finite non-negative number")
    return fraction


def read_layout(path: Path, *, minimum_gap_fraction: float = 0.5) -> tuple[CoilRectangle, ...]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    active = [row for row in rows if int(float(row.get("active", 0) or 0)) == 1]
    coils = tuple(
        CoilRectangle(
            index=int(float(row["coil_index"])),
            r_center_cm=float(row["r_center"]),
            z_center_cm=float(row["z_center"]),
            width_cm=float(row["width"]),
            height_cm=float(row["height"]),
        )
        for row in active
    )
    validate_layout(coils, minimum_gap_fraction=minimum_gap_fraction)
    return coils


def validate_layout(coils: tuple[CoilRectangle, ...], *, minimum_gap_fraction: float = 0.5) -> None:
    minimum_gap_fraction = validate_minimum_gap_fraction(minimum_gap_fraction)
    if not 2 <= len(coils) <= 6:
        raise ValueError(f"active coil count must be 2..6, got {len(coils)}")
    if tuple(item.index for item in coils) != tuple(range(1, len(coils) + 1)):
        raise ValueError("active coil indices must be contiguous and one-based")
    if any(coils[i].r_center_cm >= coils[i + 1].r_center_cm for i in range(len(coils) - 1)):
        raise ValueError("coils must be strictly radial ordered")
    for coil in coils:
        if not all(math.isfinite(value) for value in (
            coil.r_center_cm, coil.z_center_cm, coil.width_cm, coil.height_cm,
        )):
            raise ValueError(f"coil coordinates and sizes must be finite: {coil}")
        if coil.width_cm <= 0.0 or coil.height_cm <= 0.0:
            raise ValueError(f"non-positive coil size: {coil}")
        if coil.r_center_cm - 0.5 * coil.width_cm < 2.0 - 1.0e-9:
            raise ValueError(f"coil below radial lower bound: {coil}")
        if coil.r_center_cm + 0.5 * coil.width_cm > 30.0 + 1.0e-9:
            raise ValueError(f"coil above radial upper bound: {coil}")
        if coil.z_center_cm - 0.5 * coil.height_cm < 14.5 - 1.0e-9:
            raise ValueError(f"coil below axial lower bound: {coil}")
        if coil.z_center_cm + 0.5 * coil.height_cm > 19.85 + 1.0e-9:
            raise ValueError(f"coil above axial upper bound: {coil}")
    for left, right in zip(coils[:-1], coils[1:], strict=True):
        gap = (right.r_center_cm - 0.5 * right.width_cm) - (left.r_center_cm + 0.5 * left.width_cm)
        required = minimum_gap_fraction * max(left.width_cm, right.width_cm)
        if gap + 1.0e-9 < required:
            raise ValueError(f"adjacent coil gap {gap:.6g} < required {required:.6g}")


def configure_geometry(
    model: Any, coils: tuple[CoilRectangle, ...], *, minimum_gap_fraction: float = 0.5,
) -> dict[str, Any]:
    """Insert Scale/Move nodes after arr1 and retain propagated selection."""

    validate_layout(coils, minimum_gap_fraction=minimum_gap_fraction)
    model.parameter("nncoil", str(len(coils)))
    model.parameter("llcoil", "1.0")
    model.parameter("rrc", "7.949")
    model.parameter("rrce", "20.9332")
    model.parameter("zzc", "3.0")
    geom = model.java.component("comp1").geom("geom1")
    tags = [str(value) for value in geom.feature().tags()]
    for tag in list(tags):
        if tag.startswith("v43"):
            geom.feature().remove(tag)
    tags = [str(value) for value in geom.feature().tags()]
    if "arr1" not in tags or "fin" not in tags or tags.index("arr1") >= tags.index("fin"):
        raise RuntimeError(f"unexpected geometry contract: {tags}")
    insert_at = tags.index("fin")
    created: list[dict[str, Any]] = []
    for coil in coils:
        base_center_r = f"rc+{coil.index - 1}*(rce-rc)/nCoil+Lcoil/2"
        base_center_z = "Zcoil+Lcoil/2"
        scale_tag = f"v43s{coil.index:02d}"
        scale = geom.feature().create(scale_tag, "Scale")
        scale.label(f"v43 coil {coil.index} width/height")
        scale.selection("input").set([f"arr1({coil.index},1)"])
        scale.set("factor", [f"{coil.width_cm:.12g}", f"{coil.height_cm:.12g}"])
        scale.set("pos", [base_center_r, base_center_z])
        scale.set("selresult", "off")
        geom.feature().move(scale_tag, insert_at)
        insert_at += 1
        move_tag = f"v43m{coil.index:02d}"
        move = geom.feature().create(move_tag, "Move")
        move.label(f"v43 coil {coil.index} exact center")
        move.selection("input").set([scale_tag])
        move.set(
            "displ",
            [
                f"{coil.r_center_cm:.12g}[cm]-({base_center_r})",
                f"{coil.z_center_cm:.12g}[cm]-({base_center_z})",
            ],
        )
        move.set("selresult", "off")
        geom.feature().move(move_tag, insert_at)
        insert_at += 1
        created.extend(
            [
                {"tag": scale_tag, "operation": "Scale", "input": f"arr1({coil.index},1)"},
                {"tag": move_tag, "operation": "Move", "input": scale_tag},
            ]
        )
    geom.run()
    geometry_domains = [int(value) for value in model.java.selection("geom1_r7_dom").entities()]
    physics_domains = [
        int(value)
        for value in model.java.component("comp1").physics("mf").feature("coil1").selection().entities()
    ]
    if len(geometry_domains) != len(coils):
        raise RuntimeError(f"coil selection count={len(geometry_domains)} expected={len(coils)}")
    if sorted(geometry_domains) != sorted(physics_domains):
        raise RuntimeError(f"selection mismatch geometry={geometry_domains} physics={physics_domains}")
    return {
        "coil_count": len(coils),
        "created_operations": created,
        "feature_order": [str(value) for value in geom.feature().tags()],
        "geometry_domains": geometry_domains,
        "physics_domains": physics_domains,
    }


def read_mphtxt_vertices(path: Path) -> list[tuple[float, float]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    vertices: list[tuple[float, float]] = []
    for i, line in enumerate(lines):
        if line.strip() != "# Vertices":
            continue
        cursor = i + 2
        while cursor < len(lines):
            text = lines[cursor].strip()
            if not text or text.startswith("#"):
                break
            parts = text.split()
            if len(parts) >= 2:
                vertices.append((float(parts[0]), float(parts[1])))
            cursor += 1
        break
    return vertices


def verify_exported_corners(path: Path, coils: tuple[CoilRectangle, ...], tolerance_cm: float = 1.0e-7) -> dict[str, Any]:
    vertices = read_mphtxt_vertices(path)
    missing: list[dict[str, float | int]] = []
    for coil in coils:
        for r, z in coil.corners:
            found = any(abs(vr - r) <= tolerance_cm and abs(vz - z) <= tolerance_cm for vr, vz in vertices)
            if not found:
                missing.append({"coil_index": coil.index, "r": r, "z": z})
    return {
        "vertex_count": len(vertices),
        "expected_corner_count": 4 * len(coils),
        "missing_corners": missing,
        "passed": not missing,
        "tolerance_cm": tolerance_cm,
    }

