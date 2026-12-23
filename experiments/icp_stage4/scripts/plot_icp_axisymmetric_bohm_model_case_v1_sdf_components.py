"""Plot SDF components for the formal axisymmetric Bohm model-case optimum.

The source geometry is the best flexible union-SDF candidate recorded by the
Model Case v1 optimization aggregate.  Individual physical-part and region
SDFs are explanatory hard-mask fields; the separate coil-union panel uses the
exact continuous rectangle-SDF equation supplied to the optimized SDF model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402


ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_ID = "icp_axisymmetric_dimension_sdf_bohm_optimization_model_case_v1"
MODEL_CASE_NAME = "ICP Axisymmetric Dimension-SDF Bohm Optimization Model Case v1"
DEFAULT_SUMMARY = (
    ROOT
    / "runs/icp_stage4_axisymmetric_flexible_size_sdf_count_scaled_multiseed_v1"
    / "summary.json"
)
DEFAULT_GRID_NPZ = (
    ROOT
    / "data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1"
    / "structure_features/case_g005_op06.npz"
)
DEFAULT_OUT_DIR = (
    ROOT
    / "reports/icp_conference_materials"
    / "axisymmetric_dimension_sdf_bohm_optimization_model_case_v1"
    / "sdf_component_distributions"
)
PHYSICAL_PREFIX = "sdf_best_candidate_physical_part_sdf_distributions"
REGION_PREFIX = "sdf_best_candidate_computational_region_sdf_distributions"
UNION_PREFIX = "sdf_best_candidate_coil_union_model_input_sdf"
NONCOIL_PREFIX = "sdf_best_candidate_noncoil_part_sdf_distributions"
EXPLAINER_PREFIX = "sdf_explainer_uno_model_case"
RANGE_PREFIX = "dimension_vs_sdf_geometry_expression_range"
FORMATS = ("png", "pdf", "svg")
FORMAL_RUNS = {
    "dimension_model": "icp_stage4_axisymmetric_dimension_v4",
    "sdf_model": "icp_stage4_axisymmetric_neumann_v4",
    "dimension_optimization_aggregate": (
        "icp_stage4_axisymmetric_dimension_r0_20_multiseed_v2"
    ),
    "sdf_optimization_aggregate": (
        "icp_stage4_axisymmetric_flexible_size_sdf_count_scaled_multiseed_v1"
    ),
    "optimization_comparison": "icp_stage4_axisymmetric_dimension_vs_sdf_r0_20_v2",
}
FIXED_GEOMETRY_CM = {
    "chamber_width": 30.0,
    "chamber_height": 22.0,
    "substrate_width": 15.0,
    "substrate_height": 2.0,
    "dielectric_block_right": 20.0,
    "plasma_top": 12.0,
    "dielectric_window_top": 14.0,
}
EXPLANATORY_DISTANCE_CONTRACT = {
    "metric": "four-neighbor Manhattan distance in grid-cell units",
    "sign": "negative inside each hard mask; positive outside",
    "zero_band": (
        "zero on inside boundary cells and on immediately adjacent outside cells"
    ),
    "physical_unit_conversion": "grid-cell distance multiplied by grid.spacing_cm",
    "role": "explanatory derived field; not an additional model input channel",
}
MODEL_UNION_DISTANCE_CONTRACT = {
    "metric": "continuous axis-aligned rectangle L1 SDF in grid-cell units",
    "equation_source": (
        "experiments/icp_stage4/scripts/"
        "optimize_bohm_flux_sdf_500trials_v4.py::_sdf_variable_height"
    ),
    "post_offset_grid_cells": 1.0,
    "actual_model_channel": "part_sdf_union",
    "companion_non_sdf_channel_not_plotted": "part_source_mean",
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#98A2B3",
    "axes.linewidth": 0.7,
    "axes.labelcolor": "#344054",
    "axes.titlecolor": "#344054",
    "xtick.color": "#475467",
    "ytick.color": "#475467",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


@dataclass(frozen=True)
class Candidate:
    summary_path: Path
    summary_sha256: str
    summary: dict[str, Any]
    best: dict[str, Any]
    coil_count: int
    r_centers_cm: np.ndarray
    z_centers_cm: np.ndarray
    sizes_cm: np.ndarray
    source_seed: int
    candidate_id: int


@dataclass(frozen=True)
class Grid:
    source_path: Path
    source_sha256: str
    r_coords_cm: np.ndarray
    z_coords_cm: np.ndarray
    spacing_cm: float


@dataclass(frozen=True)
class ComponentGeometry:
    candidate: Candidate
    grid: Grid
    masks: dict[str, np.ndarray]
    derived_sdf_px: dict[str, np.ndarray]
    model_union_sdf_px: np.ndarray
    partition_cell_counts: dict[str, int]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_path(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _finite_float(value: Any, *, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite, got {result!r}")
    return result


def _integer(value: Any, *, name: str) -> int:
    result = _finite_float(value, name=name)
    rounded = int(round(result))
    if not np.isclose(result, rounded, rtol=0.0, atol=1.0e-9):
        raise ValueError(f"{name} must be integer-valued, got {result!r}")
    return rounded


def load_candidate(summary_path: Path = DEFAULT_SUMMARY) -> Candidate:
    """Load and validate the formal flexible-SDF aggregate's best candidate."""

    path = Path(summary_path)
    if not path.exists():
        raise FileNotFoundError(f"optimization summary not found: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("optimization summary must be a JSON object")
    if summary.get("representation") != "union_sdf":
        raise ValueError(
            "formal SDF candidate summary must use representation='union_sdf'"
        )
    best = summary.get("best")
    if not isinstance(best, dict):
        raise ValueError("optimization summary is missing the best candidate object")
    if best.get("representation") != "union_sdf":
        raise ValueError("best candidate must use representation='union_sdf'")
    count = _integer(best.get("nncoil"), name="best.nncoil")
    if not 1 <= count <= 6:
        raise ValueError(f"best.nncoil must be between 1 and 6, got {count}")

    r_centers = np.asarray(
        [
            _finite_float(best.get(f"r_center_{i:02d}"), name=f"r_center_{i:02d}")
            for i in range(1, count + 1)
        ],
        dtype=np.float64,
    )
    z_centers = np.asarray(
        [
            _finite_float(best.get(f"z_center_{i:02d}"), name=f"z_center_{i:02d}")
            for i in range(1, count + 1)
        ],
        dtype=np.float64,
    )
    sizes = np.asarray(
        [
            _finite_float(best.get(f"coil_size_{i:02d}"), name=f"coil_size_{i:02d}")
            for i in range(1, count + 1)
        ],
        dtype=np.float64,
    )
    if np.any(sizes <= 0.0):
        raise ValueError("all optimized coil sizes must be positive")
    if np.any(np.diff(r_centers) <= 0.0):
        raise ValueError("optimized coil radial centers must be strictly increasing")
    if np.any(r_centers - 0.5 * sizes < 0.0) or np.any(
        r_centers + 0.5 * sizes > FIXED_GEOMETRY_CM["chamber_width"]
    ):
        raise ValueError("optimized coils extend outside the chamber radial range")
    if np.any(
        z_centers - 0.5 * sizes < FIXED_GEOMETRY_CM["dielectric_window_top"]
    ) or np.any(z_centers + 0.5 * sizes > FIXED_GEOMETRY_CM["chamber_height"]):
        raise ValueError("optimized coils extend outside the upper EM domain")
    if not bool(best.get("density_feasible")):
        raise ValueError("formal best candidate must satisfy the density constraint")

    return Candidate(
        summary_path=path,
        summary_sha256=_sha256(path),
        summary=summary,
        best=best,
        coil_count=count,
        r_centers_cm=r_centers,
        z_centers_cm=z_centers,
        sizes_cm=sizes,
        source_seed=_integer(best.get("source_seed"), name="best.source_seed"),
        candidate_id=_integer(best.get("candidate_id"), name="best.candidate_id"),
    )


def _uniform_spacing(coords: np.ndarray, *, name: str) -> float:
    values = np.asarray(coords, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or np.any(~np.isfinite(values)):
        raise ValueError(f"{name} must be a finite one-dimensional coordinate array")
    delta = np.diff(values)
    spacing = float(np.median(delta))
    if spacing <= 0.0 or not np.allclose(delta, spacing, rtol=1.0e-3, atol=1.0e-6):
        raise ValueError(f"{name} must be strictly increasing and uniformly spaced")
    return spacing


def load_grid(grid_npz: Path = DEFAULT_GRID_NPZ) -> Grid:
    """Load only the canonical Model Case v1 grid from a structure NPZ."""

    path = Path(grid_npz)
    if not path.exists():
        raise FileNotFoundError(f"canonical grid NPZ not found: {path}")
    with np.load(path, allow_pickle=False) as payload:
        missing = sorted({"r_coords", "z_coords"} - set(payload.files))
        if missing:
            raise ValueError(f"grid NPZ is missing {missing}: {path}")
        r_coords = np.asarray(payload["r_coords"], dtype=np.float64)
        z_coords = np.asarray(payload["z_coords"], dtype=np.float64)
    dr = _uniform_spacing(r_coords, name="r_coords")
    dz = _uniform_spacing(z_coords, name="z_coords")
    if not np.isclose(dr, dz, rtol=1.0e-3, atol=1.0e-6):
        raise ValueError(f"grid must be isotropic, got dr={dr}, dz={dz}")
    spacing = float(round(0.5 * (dr + dz), 6))
    edges = np.asarray(
        [
            r_coords[0] - spacing / 2.0,
            r_coords[-1] + spacing / 2.0,
            z_coords[0] - spacing / 2.0,
            z_coords[-1] + spacing / 2.0,
        ]
    )
    expected = np.asarray([0.0, 30.0, 0.0, 22.0])
    if not np.allclose(edges, expected, rtol=0.0, atol=1.0e-5):
        raise ValueError(
            f"grid edges disagree with the fixed chamber: {edges.tolist()}"
        )
    return Grid(
        source_path=path,
        source_sha256=_sha256(path),
        r_coords_cm=r_coords,
        z_coords_cm=z_coords,
        spacing_cm=spacing,
    )


def _boundary_mask(mask: np.ndarray) -> np.ndarray:
    active = np.asarray(mask, dtype=bool)
    padded = np.pad(active, 1, mode="constant", constant_values=False)
    neighbors = (
        padded[:-2, 1:-1],
        padded[2:, 1:-1],
        padded[1:-1, :-2],
        padded[1:-1, 2:],
    )
    return active & (~neighbors[0] | ~neighbors[1] | ~neighbors[2] | ~neighbors[3])


def _outside_boundary_mask(mask: np.ndarray) -> np.ndarray:
    active = np.asarray(mask, dtype=bool)
    padded = np.pad(active, 1, mode="constant", constant_values=False)
    neighbors = (
        padded[:-2, 1:-1],
        padded[2:, 1:-1],
        padded[1:-1, :-2],
        padded[1:-1, 2:],
    )
    return (~active) & (neighbors[0] | neighbors[1] | neighbors[2] | neighbors[3])


def _distance_from_seeds(active: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    region = np.asarray(active, dtype=bool)
    seed_mask = np.asarray(seeds, dtype=bool) & region
    if not np.any(seed_mask):
        raise ValueError("Manhattan-distance region has no boundary seeds")
    height, width = region.shape
    infinity = np.float64(height + width + 1)
    distance = np.where(seed_mask, 0.0, infinity).astype(np.float64)
    for column in range(1, width):
        distance[:, column] = np.minimum(
            distance[:, column], distance[:, column - 1] + 1.0
        )
    for column in range(width - 2, -1, -1):
        distance[:, column] = np.minimum(
            distance[:, column], distance[:, column + 1] + 1.0
        )
    for row in range(1, height):
        distance[row] = np.minimum(distance[row], distance[row - 1] + 1.0)
    for row in range(height - 2, -1, -1):
        distance[row] = np.minimum(distance[row], distance[row + 1] + 1.0)
    distance[~region] = 0.0
    return distance


def signed_manhattan_sdf_px(mask: np.ndarray) -> np.ndarray:
    """Return the stored-component convention: negative in, zero-band, positive out."""

    active = np.asarray(mask, dtype=bool)
    if active.ndim != 2 or not np.any(active) or np.all(active):
        raise ValueError("component mask must be a non-empty proper 2D subset")
    inside = _distance_from_seeds(active, _boundary_mask(active))
    outside = _distance_from_seeds(~active, _outside_boundary_mask(active))
    return np.where(active, -inside, outside).astype(np.float64)


def optimizer_union_sdf_px(grid: Grid, candidate: Candidate) -> np.ndarray:
    """Reproduce the optimizer's continuous rectangular union-SDF equation."""

    rr, zz = np.meshgrid(grid.r_coords_cm, grid.z_coords_cm)
    union = np.full(rr.shape, 1.0e6, dtype=np.float64)
    for r_center, z_center, size in zip(
        candidate.r_centers_cm,
        candidate.z_centers_cm,
        candidate.sizes_cm,
        strict=True,
    ):
        q_r = np.abs(rr - r_center) / grid.spacing_cm - 0.5 * size / grid.spacing_cm
        q_z = np.abs(zz - z_center) / grid.spacing_cm - 0.5 * size / grid.spacing_cm
        rectangle = (
            np.maximum(q_r, 0.0)
            + np.maximum(q_z, 0.0)
            + np.minimum(np.maximum(q_r, q_z), 0.0)
        )
        union = np.minimum(union, rectangle)
    return union + 1.0


def build_component_geometry(candidate: Candidate, grid: Grid) -> ComponentGeometry:
    """Construct fixed components and the formal optimized five-coil geometry."""

    rr, zz = np.meshgrid(grid.r_coords_cm, grid.z_coords_cm)
    coil_masks: dict[str, np.ndarray] = {}
    for index, (r_center, z_center, size) in enumerate(
        zip(
            candidate.r_centers_cm,
            candidate.z_centers_cm,
            candidate.sizes_cm,
            strict=True,
        ),
        start=1,
    ):
        mask = (np.abs(rr - r_center) <= 0.5 * size) & (
            np.abs(zz - z_center) <= 0.5 * size
        )
        if not np.any(mask):
            raise ValueError(f"optimized coil_{index:02d} has an empty raster mask")
        coil_masks[f"coil_{index:02d}"] = mask
    coil_union = np.any(np.stack(list(coil_masks.values()), axis=0), axis=0)
    overlap = np.sum(np.stack(list(coil_masks.values()), axis=0), axis=0)
    if np.any(overlap > 1):
        raise ValueError("optimized coil masks overlap on the canonical grid")

    substrate = (rr < 15.0) & (zz < 2.0)
    dielectric_block = (rr >= 15.0) & (rr < 20.0) & (zz < 2.0)
    plasma = (zz < 12.0) & (~substrate) & (~dielectric_block)
    dielectric_window = (zz >= 12.0) & (zz < 14.0)
    upper_em = (zz >= 14.0) & (~coil_union)
    masks = {
        "substrate": substrate,
        "dielectric_block": dielectric_block,
        "dielectric_window": dielectric_window,
        **coil_masks,
        "plasma_domain": plasma,
        "upper_em_domain": upper_em,
        "coil_union": coil_union,
    }

    partition_names = (
        "substrate",
        "dielectric_block",
        "plasma_domain",
        "dielectric_window",
        "upper_em_domain",
        "coil_union",
    )
    partition = np.sum(np.stack([masks[name] for name in partition_names]), axis=0)
    uncovered = int(np.count_nonzero(partition == 0))
    multiply_covered = int(np.count_nonzero(partition > 1))
    if uncovered or multiply_covered:
        raise ValueError(
            "component masks do not exactly partition the chamber: "
            f"uncovered={uncovered}, multiply_covered={multiply_covered}"
        )
    derived_ids = (
        "substrate",
        "dielectric_block",
        "dielectric_window",
        *coil_masks,
        "plasma_domain",
        "upper_em_domain",
    )
    derived_sdf = {
        component_id: signed_manhattan_sdf_px(masks[component_id])
        for component_id in derived_ids
    }
    counts = {name: int(np.count_nonzero(masks[name])) for name in partition_names}
    counts.update({"uncovered": uncovered, "multiply_covered": multiply_covered})
    return ComponentGeometry(
        candidate=candidate,
        grid=grid,
        masks=masks,
        derived_sdf_px=derived_sdf,
        model_union_sdf_px=optimizer_union_sdf_px(grid, candidate),
        partition_cell_counts=counts,
    )


def _component_statistics(
    geometry: ComponentGeometry,
    component_ids: tuple[str, ...],
    fields_px: dict[str, np.ndarray],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for component_id in component_ids:
        values = np.asarray(fields_px[component_id], dtype=np.float64)
        result[component_id] = {
            "mask_cells": int(np.count_nonzero(geometry.masks[component_id])),
            "sdf_range_grid_cells": [float(np.min(values)), float(np.max(values))],
            "sdf_range_cm": [
                float(np.min(values) * geometry.grid.spacing_cm),
                float(np.max(values) * geometry.grid.spacing_cm),
            ],
        }
    return result


def _base_metadata(geometry: ComponentGeometry) -> dict[str, Any]:
    candidate = geometry.candidate
    grid = geometry.grid
    return {
        "schema_version": 1,
        "artifact_id": ARTIFACT_ID,
        "model_case_name": MODEL_CASE_NAME,
        "formal_runs": FORMAL_RUNS,
        "candidate_source": {
            "summary": _repo_path(candidate.summary_path),
            "summary_sha256": candidate.summary_sha256,
            "aggregation": candidate.summary.get("aggregation"),
            "representation": "union_sdf",
            "source_seed": candidate.source_seed,
            "candidate_id": candidate.candidate_id,
            "coil_count": candidate.coil_count,
            "high_fidelity_icp_validation": candidate.summary.get(
                "icp_validation_status", "unknown"
            ),
            "best": candidate.best,
        },
        "grid": {
            "source_npz": _repo_path(grid.source_path),
            "source_npz_sha256": grid.source_sha256,
            "source_usage": "r_coords and z_coords only; not the candidate geometry",
            "shape_zr": [int(grid.z_coords_cm.size), int(grid.r_coords_cm.size)],
            "spacing_cm": grid.spacing_cm,
            "coordinate_system": "axisymmetric r-z cell centers",
        },
        "fixed_geometry_cm": FIXED_GEOMETRY_CM,
        "partition_validation": {
            "components": [
                "substrate",
                "dielectric_block",
                "plasma_domain",
                "dielectric_window",
                "upper_em_domain",
                "coil_union",
            ],
            "cell_counts": geometry.partition_cell_counts,
            "exactly_one_component_per_grid_cell": True,
        },
        "excluded_one_dimensional_entities": {
            "entities": ["walls", "axis", "top_dielectric_boundary"],
            "reason": (
                "one-dimensional boundaries have no signed solid interior; "
                "they require unsigned boundary-distance plots"
            ),
        },
    }


def create_sdf_figure(
    geometry: ComponentGeometry,
    *,
    component_ids: tuple[str, ...],
    fields_px: dict[str, np.ndarray],
    title: str,
    source_note: str,
    clip_max_cm: float,
    figure_role: str,
    colorbar_label: str = (
        "Signed Manhattan distance (cm): negative inside, zero at boundary"
    ),
) -> tuple[plt.Figure, dict[str, Any]]:
    """Render selected fields on a shared signed-distance color scale."""

    if not component_ids or clip_max_cm <= 0.0:
        raise ValueError("component_ids must be non-empty and clip_max_cm positive")
    values_cm = {
        name: np.asarray(fields_px[name], dtype=np.float64) * geometry.grid.spacing_cm
        for name in component_ids
    }
    raw_min = min(float(np.min(values)) for values in values_cm.values())
    raw_max = max(float(np.max(values)) for values in values_cm.values())
    if raw_min >= 0.0:
        raise ValueError("signed-distance figure requires negative inside values")
    ncols = 1 if len(component_ids) == 1 else 2 if len(component_ids) <= 4 else 3
    nrows = int(math.ceil(len(component_ids) / ncols))
    extent = [0.0, 30.0, 0.0, 22.0]
    cmap = LinearSegmentedColormap.from_list(
        "icp_model_case_sdf", ["#2B59C3", "#F7F7F7", "#D55E00"], N=256
    )
    norm = TwoSlopeNorm(vmin=raw_min, vcenter=0.0, vmax=float(clip_max_cm))
    with plt.rc_context(STYLE):
        fig, axes_array = plt.subplots(
            nrows,
            ncols,
            figsize=(8.0, 5.5)
            if len(component_ids) == 1
            else (5.15 * ncols + 0.8, 3.85 * nrows + 0.9),
            squeeze=False,
            layout="constrained",
        )
        axes = list(axes_array.flat)
        image = None
        for axis, component_id in zip(axes, component_ids, strict=False):
            values = values_cm[component_id]
            image = axis.imshow(
                values,
                origin="lower",
                extent=extent,
                interpolation="nearest",
                cmap=cmap,
                norm=norm,
                aspect="equal",
                rasterized=True,
            )
            axis.contour(
                geometry.grid.r_coords_cm,
                geometry.grid.z_coords_cm,
                geometry.masks[component_id].astype(np.float32),
                levels=[0.5],
                colors=["#1F2937"],
                linewidths=0.75,
            )
            axis.set_title(
                f"{component_id}   |   full range {np.min(values):.2f} to {np.max(values):.2f} cm",
                loc="left",
                pad=5.0,
            )
            axis.set(
                xlim=(0.0, 30.0),
                ylim=(0.0, 22.0),
                xlabel=r"$r$ (cm)",
                ylabel=r"$z$ (cm)",
            )
            axis.set_xticks(np.arange(0.0, 30.1, 5.0))
            axis.set_yticks(np.arange(0.0, 20.1, 5.0))
        for axis in axes[len(component_ids) :]:
            axis.set_visible(False)
        if image is None:
            raise RuntimeError("no SDF panel was rendered")
        colorbar = fig.colorbar(
            image,
            ax=axes[: len(component_ids)],
            fraction=0.034,
            pad=0.025,
            extend="max" if raw_max > clip_max_cm else "neither",
        )
        colorbar.set_label(colorbar_label, fontsize=9.5)
        fig.suptitle(title, fontsize=13.5, weight="bold")
        fig.text(
            0.5,
            -0.01,
            "  |  ".join(
                [
                    f"formal SDF optimum: seed {geometry.candidate.source_seed}, candidate {geometry.candidate.candidate_id}",
                    f"grid {geometry.grid.spacing_cm:.5f} cm",
                    f"display {raw_min:g} to {clip_max_cm:g} cm",
                    source_note,
                ]
            ),
            ha="center",
            va="top",
            fontsize=8.5,
            color="#667085",
        )
    metadata = _base_metadata(geometry)
    metadata.update(
        {
            "figure_role": figure_role,
            "plotted_components": list(component_ids),
            "component_statistics": _component_statistics(
                geometry, component_ids, fields_px
            ),
            "display": {
                "unit": "cm",
                "vmin_cm": raw_min,
                "vmax_cm": float(clip_max_cm),
                "positive_values_above_vmax_saturated": raw_max > clip_max_cm,
                "colorbar_label": colorbar_label,
            },
            "source_note": source_note,
        }
    )
    return fig, metadata


def create_sdf_explainer_figure(
    geometry: ComponentGeometry,
) -> tuple[plt.Figure, dict[str, Any]]:
    """Create a compact conference slide explaining the SDF concept and channels."""

    extent = [0.0, 30.0, 0.0, 22.0]
    cmap = LinearSegmentedColormap.from_list(
        "icp_model_case_sdf", ["#2B59C3", "#F7F7F7", "#D55E00"], N=256
    )
    field_cm = (
        geometry.derived_sdf_px["dielectric_window"] * geometry.grid.spacing_cm
    )
    norm = TwoSlopeNorm(
        vmin=min(float(np.min(field_cm)), -geometry.grid.spacing_cm),
        vcenter=0.0,
        vmax=8.0,
    )
    r_index = int(np.argmin(np.abs(geometry.grid.r_coords_cm - 10.0)))
    z = geometry.grid.z_coords_cm
    profile = field_cm[:, r_index]

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(13.333, 7.5), layout="constrained")
        grid = fig.add_gridspec(2, 3, width_ratios=(1.05, 1.05, 0.9))
        ax_geometry = fig.add_subplot(grid[:, 0])
        ax_sdf = fig.add_subplot(grid[0, 1])
        ax_profile = fig.add_subplot(grid[1, 1])
        ax_meaning = fig.add_subplot(grid[0, 2])
        ax_channels = fig.add_subplot(grid[1, 2])

        component_colors = {
            "substrate": "#7F56D9",
            "dielectric_block": "#12B76A",
            "plasma_domain": "#B2DDFF",
            "dielectric_window": "#F79009",
            "upper_em_domain": "#EAECF0",
            "coil_union": "#D92D20",
        }
        geometry_map = np.zeros(geometry.masks["substrate"].shape, dtype=np.int16)
        partition = (
            "plasma_domain",
            "substrate",
            "dielectric_block",
            "dielectric_window",
            "upper_em_domain",
            "coil_union",
        )
        from matplotlib.colors import ListedColormap
        for index, name in enumerate(partition):
            geometry_map[geometry.masks[name]] = index
        ax_geometry.imshow(
            geometry_map,
            origin="lower",
            extent=extent,
            interpolation="nearest",
            aspect="equal",
            cmap=ListedColormap([component_colors[name] for name in partition]),
            vmin=-0.5,
            vmax=len(partition) - 0.5,
        )
        for name in partition:
            ax_geometry.contour(
                geometry.grid.r_coords_cm,
                geometry.grid.z_coords_cm,
                geometry.masks[name].astype(float),
                levels=[0.5],
                colors="#344054",
                linewidths=0.6,
            )
        ax_geometry.set(
            xlabel=r"$r$ (cm)",
            ylabel=r"$z$ (cm)",
            xlim=(0, 30),
            ylim=(0, 22),
        )
        ax_geometry.set_title("A  UNO axisymmetric geometry", loc="left", weight="bold")
        labels = [
            ("substrate", 6.8, 0.9),
            ("dielectric", 17.5, 0.9),
            ("plasma", 7.0, 7.0),
            ("window", 3.7, 13.0),
            ("upper EM", 23.5, 17.0),
            ("coils", 14.8, 20.9),
        ]
        for text_value, x, y in labels:
            ax_geometry.text(
                x, y, text_value, ha="center", va="center", fontsize=9,
                color="#101828", weight="bold",
            )

        image = ax_sdf.imshow(
            field_cm,
            origin="lower",
            extent=extent,
            interpolation="nearest",
            cmap=cmap,
            norm=norm,
            aspect="equal",
            rasterized=True,
        )
        ax_sdf.contour(
            geometry.grid.r_coords_cm,
            geometry.grid.z_coords_cm,
            geometry.masks["dielectric_window"].astype(float),
            levels=[0.5],
            colors="#101828",
            linewidths=1.0,
        )
        ax_sdf.axvline(10.0, color="#101828", lw=1.0, ls="--")
        ax_sdf.set(
            xlabel=r"$r$ (cm)", ylabel=r"$z$ (cm)", xlim=(0, 30), ylim=(0, 22)
        )
        ax_sdf.set_title("B  One part → one signed-distance field", loc="left", weight="bold")
        bar = fig.colorbar(image, ax=ax_sdf, fraction=0.045, pad=0.02, extend="max")
        bar.set_label("SDF (cm)")

        ax_profile.plot(profile, z, color="#344054", lw=2.2)
        ax_profile.axvline(0.0, color="#101828", lw=1.0)
        ax_profile.axhspan(12.0, 14.0, color="#2B59C3", alpha=0.09)
        ax_profile.scatter(
            [profile[np.argmin(np.abs(z - value))] for value in (12.0, 14.0)],
            [12.0, 14.0],
            s=30,
            color="#101828",
            zorder=3,
        )
        ax_profile.text(-0.55, 13.0, "inside\nSDF < 0", ha="center", va="center",
                        color="#2B59C3", weight="bold")
        ax_profile.text(2.2, 17.0, "outside\nSDF > 0", ha="center", va="center",
                        color="#D55E00", weight="bold")
        ax_profile.set(
            xlabel="SDF (cm)",
            ylabel=r"$z$ (cm)",
            ylim=(8, 19),
            xlim=(-1.2, 5.0),
        )
        ax_profile.set_title(
            "C  Sign tells side; magnitude tells distance",
            loc="left",
            weight="bold",
        )

        ax_meaning.axis("off")
        ax_meaning.set_title("SDF = signed distance to a boundary", loc="left", weight="bold")
        ax_meaning.text(
            0.02,
            0.88,
            r"$d(\mathbf{x})=-\mathrm{dist}(\mathbf{x},\partial\Omega)$   inside"
            "\n"
            r"$d(\mathbf{x})=0$   at the boundary"
            "\n"
            r"$d(\mathbf{x})=+\mathrm{dist}(\mathbf{x},\partial\Omega)$   outside",
            transform=ax_meaning.transAxes,
            fontsize=13,
            va="top",
        )
        for y, color, heading, body in (
            (0.52, "#2B59C3", "−  inside", "part interior"),
            (0.37, "#667085", "0  boundary", "shape contour"),
            (0.22, "#D55E00", "+  outside", "surrounding space"),
        ):
            ax_meaning.text(0.04, y, heading, color=color, weight="bold",
                            fontsize=12, transform=ax_meaning.transAxes)
            ax_meaning.text(0.43, y, body, color="#475467", fontsize=10.5,
                            transform=ax_meaning.transAxes)
        ax_meaning.text(
            0.04, 0.05, "Nearby pixels change smoothly when geometry moves.",
            transform=ax_meaning.transAxes, fontsize=10.5, color="#344054",
        )

        ax_channels.axis("off")
        ax_channels.set_title("D  What UNO receives in this case", loc="left", weight="bold")
        ax_channels.text(
            0.04, 0.74, "case-dependent geometry", fontsize=10,
            color="#667085", transform=ax_channels.transAxes,
        )
        ax_channels.text(
            0.04, 0.59, "coil-union SDF", fontsize=12.5, weight="bold",
            color="#2B59C3", transform=ax_channels.transAxes,
            bbox={"boxstyle": "round,pad=0.45", "fc": "#EEF4FF", "ec": "#84ADFF"},
        )
        ax_channels.text(0.50, 0.60, "+", fontsize=18, weight="bold",
                         transform=ax_channels.transAxes)
        ax_channels.text(
            0.60, 0.59, "mean source", fontsize=12.5, weight="bold",
            color="#027A48", transform=ax_channels.transAxes,
            bbox={"boxstyle": "round,pad=0.45", "fc": "#ECFDF3", "ec": "#75E0A7"},
        )
        ax_channels.text(
            0.04, 0.30,
            "Substrate / dielectric / plasma SDFs shown here are\n"
            "explanatory derived fields—not extra UNO input channels.",
            fontsize=10.5, color="#344054", transform=ax_channels.transAxes,
            linespacing=1.45,
        )
        ax_channels.text(
            0.04, 0.08,
            "Benefit: geometry becomes an image-like continuous field,\n"
            "so shape changes can be learned by a spatial network.",
            fontsize=10.5, color="#344054", transform=ax_channels.transAxes,
            linespacing=1.45,
        )
        fig.suptitle(
            "Signed Distance Field (SDF): geometry encoded as a continuous field",
            fontsize=17,
            weight="bold",
        )

    metadata = _base_metadata(geometry)
    metadata.update(
        {
            "figure_role": "conference_sdf_explainer",
            "example_component": "dielectric_window",
            "profile_r_cm": float(geometry.grid.r_coords_cm[r_index]),
            "distance_contract": dict(EXPLANATORY_DISTANCE_CONTRACT),
            "model_input_clarification": {
                "actual_sdf_channel": "part_sdf_union",
                "companion_non_sdf_channel": "part_source_mean",
                "noncoil_fields": "explanatory derived fields only",
            },
        }
    )
    return fig, metadata


def create_simple_coil_sdf_explainer(
    geometry: ComponentGeometry,
) -> tuple[plt.Figure, dict[str, Any]]:
    """Explain SDF with one coil and almost no chart furniture."""

    rr, zz = np.meshgrid(geometry.grid.r_coords_cm, geometry.grid.z_coords_cm)
    r0, z0, size = 15.0, 11.0, 6.0
    q_r = np.abs(rr - r0) - size / 2.0
    q_z = np.abs(zz - z0) - size / 2.0
    sdf = np.maximum(q_r, 0.0) + np.maximum(q_z, 0.0) + np.minimum(
        np.maximum(q_r, q_z), 0.0
    )
    cmap = LinearSegmentedColormap.from_list(
        "simple_sdf", ["#2B59C3", "#FFFFFF", "#D55E00"], N=256
    )
    norm = TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=8.0)

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(12.8, 5.4), layout="constrained")
        gs = fig.add_gridspec(1, 3, width_ratios=(1.0, 0.18, 1.15))
        ax_shape = fig.add_subplot(gs[0, 0])
        ax_arrow = fig.add_subplot(gs[0, 1])
        ax_sdf = fig.add_subplot(gs[0, 2])

        ax_shape.set_facecolor("#F2F4F7")
        ax_shape.add_patch(
            plt.Rectangle(
                (r0 - size / 2, z0 - size / 2),
                size,
                size,
                facecolor="#2B59C3",
                edgecolor="#101828",
                linewidth=2.0,
            )
        )
        ax_shape.text(r0, z0, "coil", color="white", ha="center", va="center",
                      fontsize=18, weight="bold")
        ax_shape.set(xlim=(5, 25), ylim=(1, 21), aspect="equal")
        ax_shape.set_xticks([])
        ax_shape.set_yticks([])
        ax_shape.set_title("Coil shape", fontsize=16, weight="bold", pad=12)

        ax_arrow.axis("off")
        ax_arrow.annotate(
            "", xy=(0.95, 0.5), xytext=(0.05, 0.5),
            xycoords="axes fraction",
            arrowprops={"arrowstyle": "-|>", "lw": 3.0, "color": "#344054"},
        )
        ax_arrow.text(0.5, 0.59, "encode", ha="center", va="bottom",
                      transform=ax_arrow.transAxes, fontsize=12, color="#475467")

        image = ax_sdf.imshow(
            sdf,
            origin="lower",
            extent=(0, 30, 0, 22),
            interpolation="bilinear",
            cmap=cmap,
            norm=norm,
            aspect="equal",
        )
        ax_sdf.contour(
            geometry.grid.r_coords_cm,
            geometry.grid.z_coords_cm,
            sdf,
            levels=[0.0],
            colors="#101828",
            linewidths=2.0,
        )
        ax_sdf.set_xticks([])
        ax_sdf.set_yticks([])
        ax_sdf.set_title("Signed Distance Field", fontsize=16, weight="bold", pad=12)
        bar = fig.colorbar(image, ax=ax_sdf, fraction=0.05, pad=0.03)
        bar.set_ticks([-3, 0, 8])
        bar.set_ticklabels(["inside  −", "boundary  0", "outside  +"])
        bar.ax.tick_params(labelsize=11)
        fig.suptitle(
            "SDF converts a shape into a continuous image",
            fontsize=20,
            weight="bold",
        )

    metadata = _base_metadata(geometry)
    metadata.update(
        {
            "figure_role": "conference_sdf_explainer",
            "example": {"shape": "single square coil", "side_cm": size},
            "distance_contract": {
                "metric": "continuous axis-aligned rectangle distance in cm",
                "sign": "negative inside, zero at boundary, positive outside",
            },
        }
    )
    return fig, metadata


def create_geometry_expression_range_figure(
    geometry: ComponentGeometry,
) -> tuple[plt.Figure, dict[str, Any]]:
    """Compare the geometry families expressible by dimension and SDF inputs."""

    def draw_coils(axis: plt.Axes, coils: list[tuple[float, float, float]]) -> None:
        axis.set_facecolor("#F8FAFC")
        for r0, z0, size in coils:
            axis.add_patch(
                plt.Rectangle(
                    (r0 - size / 2, z0 - size / 2),
                    size,
                    size,
                    facecolor="#2B59C3",
                    edgecolor="#101828",
                    linewidth=1.4,
                )
            )
        axis.axhline(14.0, color="#98A2B3", lw=1.0)
        axis.set(xlim=(0, 30), ylim=(13, 22), aspect="equal")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_edgecolor("#D0D5DD")

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(13.333, 7.5), layout="constrained")
        gs = fig.add_gridspec(4, 2, height_ratios=(0.18, 1, 1, 1))
        left_head = fig.add_subplot(gs[0, 0])
        right_head = fig.add_subplot(gs[0, 1])
        for axis in (left_head, right_head):
            axis.axis("off")
        left_head.text(
            0.5, 0.5, "Dimension input", ha="center", va="center",
            fontsize=18, weight="bold", color="#B42318",
        )
        right_head.text(
            0.5, 0.5, "SDF input", ha="center", va="center",
            fontsize=18, weight="bold", color="#175CD3",
        )

        regular_examples = [
            [(8, 17, 2), (15, 17, 2), (22, 17, 2)],
            [(6, 18.5, 1.6), (12, 18.5, 1.6), (18, 18.5, 1.6), (24, 18.5, 1.6)],
            [(10, 16, 2.7), (15, 16, 2.7), (20, 16, 2.7)],
        ]
        flexible_examples = [
            [(5, 17, 2), (10, 17, 2), (23, 17, 2)],
            [(6, 15.5, 2), (14, 17.2, 2), (23, 20, 2)],
            [(5, 17, 3.2), (13, 18, 1.4), (22, 19.5, 2.3)],
        ]
        left_labels = ("equal spacing", "equal size", "equal height")
        right_labels = ("unequal spacing", "independent height", "independent size")
        for row in range(3):
            left = fig.add_subplot(gs[row + 1, 0])
            right = fig.add_subplot(gs[row + 1, 1])
            draw_coils(left, regular_examples[row])
            draw_coils(right, flexible_examples[row])
            left.text(
                0.02, 0.88, left_labels[row], transform=left.transAxes,
                fontsize=13, weight="bold", color="#B42318",
            )
            right.text(
                0.02, 0.88, right_labels[row], transform=right.transAxes,
                fontsize=13, weight="bold", color="#175CD3",
            )
        fig.suptitle(
            "Geometry encoding determines the searchable design space",
            fontsize=20,
            weight="bold",
        )
        fig.text(
            0.25, 0.015,
            "Dataset-defined parameter family",
            ha="center", fontsize=13, weight="bold", color="#B42318",
        )
        fig.text(
            0.75, 0.015,
            "Broader geometry representation",
            ha="center", fontsize=13, weight="bold", color="#175CD3",
        )
        fig.text(
            0.5, -0.018,
            "Representation is broader; prediction reliability still depends on training-data coverage.",
            ha="center", fontsize=10, color="#667085",
        )

    metadata = _base_metadata(geometry)
    metadata.update(
        {
            "figure_role": "dimension_vs_sdf_geometry_expression_range",
            "dimension_contract": {
                "parameters": ["llcoil", "rrc", "rrce", "zzc", "nncoil"],
                "geometry_family": "equal coil size, common height, regular placement",
            },
            "sdf_contract": {
                "representation": "spatial signed-distance field",
                "illustrated_freedoms": [
                    "unequal spacing",
                    "independent height",
                    "independent size",
                ],
            },
            "interpretation_limit": (
                "representational capacity is not a claim of predictive accuracy "
                "outside the training distribution"
            ),
            "distance_contract": dict(MODEL_UNION_DISTANCE_CONTRACT),
        }
    )
    return fig, metadata


def _save_figure(
    figure: plt.Figure,
    metadata: dict[str, Any],
    *,
    out_dir: Path,
    prefix: str,
    formats: tuple[str, ...],
    dpi: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for suffix in formats:
        path = out_dir / f"{prefix}.{suffix}"
        figure.savefig(
            path,
            dpi=dpi if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=0.08,
        )
        outputs.append(path)
    plt.close(figure)
    metadata = dict(metadata)
    metadata["outputs"] = [_repo_path(path) for path in outputs]
    metadata["output_sha256"] = {_repo_path(path): _sha256(path) for path in outputs}
    metadata_path = out_dir / f"{prefix}_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "figure_role": metadata["figure_role"],
        "prefix": prefix,
        "outputs": metadata["outputs"],
        "output_sha256": metadata["output_sha256"],
        "metadata": _repo_path(metadata_path),
    }


def generate(
    *,
    summary_path: Path = DEFAULT_SUMMARY,
    grid_npz: Path = DEFAULT_GRID_NPZ,
    out_dir: Path = DEFAULT_OUT_DIR,
    formats: tuple[str, ...] = FORMATS,
    dpi: int = 210,
) -> dict[str, Any]:
    """Generate all conference SDF artifacts and the root manifest."""

    if (
        not formats
        or len(set(formats)) != len(formats)
        or any(suffix not in FORMATS for suffix in formats)
    ):
        raise ValueError(f"formats must be unique members of {FORMATS}")
    candidate = load_candidate(summary_path)
    geometry = build_component_geometry(candidate, load_grid(grid_npz))
    physical_ids = (
        "substrate",
        "dielectric_block",
        "dielectric_window",
        *(f"coil_{index:02d}" for index in range(1, candidate.coil_count + 1)),
    )
    region_ids = ("plasma_domain", "upper_em_domain")
    artifacts: list[dict[str, Any]] = []

    figure, metadata = create_sdf_figure(
        geometry,
        component_ids=physical_ids,
        fields_px=geometry.derived_sdf_px,
        title="Model Case v1 SDF optimum - physical-part SDF distributions",
        source_note="explanatory hard-mask component SDFs (not extra model inputs)",
        clip_max_cm=5.0,
        figure_role="physical_part_sdf_distributions",
    )
    metadata["distance_contract"] = dict(EXPLANATORY_DISTANCE_CONTRACT)
    artifacts.append(
        _save_figure(
            figure,
            metadata,
            out_dir=Path(out_dir),
            prefix=PHYSICAL_PREFIX,
            formats=formats,
            dpi=dpi,
        )
    )

    noncoil_ids = (
        "substrate",
        "dielectric_block",
        "dielectric_window",
        "plasma_domain",
        "upper_em_domain",
    )
    figure, metadata = create_sdf_figure(
        geometry,
        component_ids=noncoil_ids,
        fields_px=geometry.derived_sdf_px,
        title="UNO Model Case - non-coil component SDFs",
        source_note="explanatory fields; only the coil union is the case-dependent SDF input",
        clip_max_cm=8.0,
        figure_role="noncoil_part_sdf_distributions",
    )
    metadata["distance_contract"] = dict(EXPLANATORY_DISTANCE_CONTRACT)
    artifacts.append(
        _save_figure(
            figure,
            metadata,
            out_dir=Path(out_dir),
            prefix=NONCOIL_PREFIX,
            formats=formats,
            dpi=dpi,
        )
    )

    figure, metadata = create_simple_coil_sdf_explainer(geometry)
    artifacts.append(
        _save_figure(
            figure,
            metadata,
            out_dir=Path(out_dir),
            prefix=EXPLAINER_PREFIX,
            formats=formats,
            dpi=dpi,
        )
    )

    figure, metadata = create_geometry_expression_range_figure(geometry)
    artifacts.append(
        _save_figure(
            figure,
            metadata,
            out_dir=Path(out_dir),
            prefix=RANGE_PREFIX,
            formats=formats,
            dpi=dpi,
        )
    )

    figure, metadata = create_sdf_figure(
        geometry,
        component_ids=region_ids,
        fields_px=geometry.derived_sdf_px,
        title="Model Case v1 SDF optimum - computational-region SDF distributions",
        source_note="explanatory hard-mask region SDFs (not extra model inputs)",
        clip_max_cm=10.0,
        figure_role="computational_region_sdf_distributions",
    )
    metadata["distance_contract"] = dict(EXPLANATORY_DISTANCE_CONTRACT)
    artifacts.append(
        _save_figure(
            figure,
            metadata,
            out_dir=Path(out_dir),
            prefix=REGION_PREFIX,
            formats=formats,
            dpi=dpi,
        )
    )

    union_fields = {"coil_union": geometry.model_union_sdf_px}
    figure, metadata = create_sdf_figure(
        geometry,
        component_ids=("coil_union",),
        fields_px=union_fields,
        title="Model Case v1 SDF optimum - model-input coil-union SDF",
        source_note="exact continuous optimizer part_sdf_union equation",
        clip_max_cm=5.0,
        figure_role="coil_union_model_input_sdf",
        colorbar_label=(
            "Optimizer continuous coil-union SDF (cm; includes +1-cell offset)"
        ),
    )
    metadata["distance_contract"] = dict(MODEL_UNION_DISTANCE_CONTRACT)
    artifacts.append(
        _save_figure(
            figure,
            metadata,
            out_dir=Path(out_dir),
            prefix=UNION_PREFIX,
            formats=formats,
            dpi=dpi,
        )
    )

    manifest = _base_metadata(geometry)
    manifest.update(
        {
            "conference_entry": _repo_path(Path(out_dir).parent / "index.md"),
            "generator": _repo_path(Path(__file__)),
            "optimization_packs": {
                "formal_primary": {
                    "role": "formal_best_known_multiseed",
                    "entry": _repo_path(
                        Path(out_dir).parent / "formal_multiseed_optimization" / "index.md"
                    ),
                    "manifest": _repo_path(
                        Path(out_dir).parent / "formal_multiseed_optimization" / "manifest.json"
                    ),
                    "dimension_cma_evaluations": 67200,
                    "flexible_sdf_cma_evaluations": 350160,
                    "budget_comparability": "unequal_count_scaled",
                },
                "equal_budget_fair_reference": {
                    "role": "controlled_equal_budget_comparison",
                    "entry": _repo_path(
                        Path(out_dir).parent / "optimization_animation_v1" / "index.md"
                    ),
                    "manifest": _repo_path(
                        Path(out_dir).parent / "optimization_animation_v1" / "manifest.json"
                    ),
                    "cma_evaluations_per_representation": 33600,
                },
            },
            "artifacts": artifacts,
            "interpretation": {
                "individual_component_and_region_sdfs": (
                    "explanatory derived fields, not additional model input channels"
                ),
                "actual_case_dependent_sdf_input": "part_sdf_union",
                "actual_case_dependent_non_sdf_input": "part_source_mean",
                "candidate_status": "surrogate optimum; external high-fidelity ICP validation pending",
            },
            "distance_contracts": {
                "individual_component_and_region_sdfs": dict(
                    EXPLANATORY_DISTANCE_CONTRACT
                ),
                "coil_union_model_input_sdf": dict(MODEL_UNION_DISTANCE_CONTRACT),
            },
        }
    )
    manifest_path = Path(out_dir).parent / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--grid-npz", type=Path, default=DEFAULT_GRID_NPZ)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=list(FORMATS))
    parser.add_argument("--dpi", type=int, default=210)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = generate(
        summary_path=args.summary,
        grid_npz=args.grid_npz,
        out_dir=args.out_dir,
        formats=tuple(args.formats),
        dpi=int(args.dpi),
    )
    print(f"artifact_id={manifest['artifact_id']}")
    source = manifest["candidate_source"]
    print(
        "candidate="
        f"seed{source['source_seed']}/candidate{source['candidate_id']}/"
        f"{source['coil_count']}coils"
    )
    for artifact in manifest["artifacts"]:
        for output in artifact["outputs"]:
            print(output)
        print(artifact["metadata"])
    print(_repo_path(Path(args.out_dir).parent / "manifest.json"))


if __name__ == "__main__":
    main()
