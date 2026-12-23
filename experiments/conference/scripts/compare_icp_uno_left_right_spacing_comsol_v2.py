"""Compare left/equal/right middle-coil layouts with COMSOL and UNO.

This is a standalone validation and conference-plot script.  It combines the
existing anchor and +2.5 cm COMSOL cases with the newly solved -2.5 cm case,
runs the completed Dimension-UNO and SDF-UNO checkpoints on the same three
layouts, and writes direct numerical and spatial comparisons.  No training
artifact, checkpoint, split, loss, or source dataset is modified.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import compare_icp_uno_three_geometry_comsol_v1 as prior
from experiments.conference.scripts import plot_icp_uno_hidden_geometry_response_v3 as v3
from experiments.conference.scripts import plot_icp_uno_three_geometry_freedoms_v7 as v7
from experiments.icp_stage4.scripts.bohm_flux_core import BohmMetrics


DEFAULT_EXISTING = ROOT / "artifacts/comsol_validation/uno_three_geometry_v1"
DEFAULT_LEFT = ROOT / "artifacts/comsol_validation/uno_unequal_spacing_left_v2"
DEFAULT_OUT = ROOT / "reports/icp_conference_materials/uno_unequal_spacing_left_right_v10"

CASES = ("left", "anchor", "right")
CASE_LABELS = {
    "left": "Middle coil -2.5 cm",
    "anchor": "Original equal spacing",
    "right": "Middle coil +2.5 cm",
}
FIELDS = ("ne", "ni", "Te", "phi")
FIELD_LABELS = {"ne": r"$n_e$", "ni": r"$n_i$", "Te": r"$T_e$", "phi": r"$\phi$"}
FIELD_STEMS = prior.FIELD_STEMS

BLACK = "#171A1F"
BLUE = v3.BLUE
ORANGE = v3.ORANGE
INK = v3.INK
MID = v3.MID
LIGHT = v3.LIGHT
GRID = v3.GRID
WHITE = v3.WHITE


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-comsol-dir", type=Path, default=DEFAULT_EXISTING)
    parser.add_argument("--left-comsol-dir", type=Path, default=DEFAULT_LEFT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--anchor-case", default="case_g023_op03")
    parser.add_argument("--radial-shift-cm", type=float, default=2.5)
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--radial-bins", type=int, default=20)
    parser.add_argument("--dimension-run", type=Path, default=v3.DIM_RUN)
    parser.add_argument("--sdf-run", type=Path, default=v3.SDF_RUN)
    parser.add_argument(
        "--sdf-condition-baseline",
        type=Path,
        default=None,
        help="Optional train-only condition baseline added to a residual-target SDF checkpoint.",
    )
    return parser.parse_args()


class _ConditionResidualSurrogate:
    """Add a train-only pp/pp0 baseline to physical residual predictions."""

    def __init__(self, residual: v3.RepresentationSurrogate, baseline_path: Path) -> None:
        self.residual = residual
        self.baseline_path = baseline_path.resolve()
        with np.load(self.baseline_path, allow_pickle=False) as pack:
            self.log_input_mean = torch.as_tensor(
                np.asarray(pack["log_input_mean"], dtype=np.float32),
                device=residual.device,
            )
            self.log_input_std = torch.as_tensor(
                np.asarray(pack["log_input_std"], dtype=np.float32),
                device=residual.device,
            )
            self.coefficients = {
                name: torch.as_tensor(
                    np.asarray(pack[f"coeff_{name}"], dtype=np.float32),
                    device=residual.device,
                )
                for name in residual.output_keys
            }

    def __getattr__(self, name: str) -> Any:
        return getattr(self.residual, name)

    def _features(self, decoded: dict[str, torch.Tensor]) -> torch.Tensor:
        raw = torch.stack(
            [torch.log(decoded["pp"]), torch.log(decoded["pp0"])], dim=1
        )
        scaled = (raw - self.log_input_mean[None]) / self.log_input_std[None]
        x, y = scaled[:, 0], scaled[:, 1]
        return torch.stack(
            [
                torch.ones_like(x),
                x,
                y,
                x * x,
                x * y,
                y * y,
                x * x * x,
                x * x * y,
                x * y * y,
                y * y * y,
            ],
            dim=1,
        )

    def _add_baseline(
        self,
        fields: dict[str, torch.Tensor],
        decoded: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        features = self._features(decoded)
        return {
            name: value + torch.einsum("bf,fhw->bhw", features, self.coefficients[name])
            for name, value in fields.items()
        }

    def predict_from_sdf(
        self,
        decoded: dict[str, torch.Tensor],
        *,
        count: int,
        mask: torch.Tensor,
        sdf: torch.Tensor,
        source: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        fields, returned_mask, returned_sdf = self.residual.predict_from_sdf(
            decoded,
            count=count,
            mask=mask,
            sdf=sdf,
            source=source,
        )
        return self._add_baseline(fields, decoded), returned_mask, returned_sdf


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _load_manifests(existing_dir: Path, left_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    existing = _read_json(existing_dir / "run_manifest.json")
    left = _read_json(left_dir / "run_manifest.json")
    if not bool(existing.get("complete")) or not bool(left.get("complete")):
        raise RuntimeError("one or more COMSOL manifests are incomplete")
    if existing.get("model_sha256") != left.get("model_sha256"):
        raise RuntimeError("COMSOL source-model hashes differ")
    if existing.get("parameters") != left.get("parameters"):
        raise RuntimeError("COMSOL anchor parameters differ")
    for manifest in (existing, left):
        for row in manifest.get("runs", []):
            if row.get("status") not in {"success", "skipped_complete"}:
                raise RuntimeError(f"COMSOL case failed: {row}")
            qa = row.get("selection_qa", {})
            geometry_domains = sorted(int(value) for value in qa.get("coil_domain_entities", []))
            physics_domains = sorted(
                int(value) for value in qa.get("magnetic_fields_coil_entities", [])
            )
            if len(geometry_domains) != 3 or geometry_domains != physics_domains:
                raise RuntimeError(f"invalid coil-selection QA: {row.get('name')}")
    return existing, left


def _case_field_path(
    case: str,
    field: str,
    existing_dir: Path,
    left_dir: Path,
) -> Path:
    stem = FIELD_STEMS[field]
    if case == "left":
        return left_dir / "fields" / f"unequal_spacing_left__{stem}.csv"
    if case == "anchor":
        return existing_dir / "fields" / f"anchor__{stem}.csv"
    if case == "right":
        return existing_dir / "fields" / f"unequal_spacing__{stem}.csv"
    raise KeyError(case)


def _load_comsol(
    existing_dir: Path,
    left_dir: Path,
) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray, np.ndarray, np.ndarray]:
    result: dict[str, dict[str, np.ndarray]] = {}
    reference_r: np.ndarray | None = None
    reference_z: np.ndarray | None = None
    reference_valid: np.ndarray | None = None
    for case in CASES:
        result[case] = {}
        for field in FIELDS:
            path = _case_field_path(case, field, existing_dir, left_dir)
            if not path.exists():
                raise FileNotFoundError(path)
            r, z, values, valid = prior._read_comsol_field(path)
            if reference_r is None:
                reference_r, reference_z, reference_valid = r, z, valid
            else:
                if not np.array_equal(r, reference_r) or not np.array_equal(z, reference_z):
                    raise ValueError(f"COMSOL grid mismatch: {path}")
                if not np.array_equal(valid, reference_valid):
                    raise ValueError(f"COMSOL valid-mask mismatch: {path}")
            result[case][field] = values
    assert reference_r is not None and reference_z is not None and reference_valid is not None
    return result, reference_r, reference_z, reference_valid


def _geometry_path(case: str, existing_dir: Path, left_dir: Path) -> Path:
    if case == "left":
        return left_dir / "geometry/unequal_spacing_left.mphtxt"
    if case == "anchor":
        return existing_dir / "geometry/anchor.mphtxt"
    if case == "right":
        return existing_dir / "geometry/unequal_spacing.mphtxt"
    raise KeyError(case)


def _read_final_vertices(path: Path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    marker = next(index for index, line in enumerate(lines) if line.strip() == "# Vertices")
    count = int(lines[marker - 1].split()[0])
    vertices: list[tuple[float, float]] = []
    for line in lines[marker + 1 :]:
        tokens = line.split()
        if len(tokens) < 2:
            if vertices:
                break
            continue
        try:
            vertices.append((float(tokens[0]), float(tokens[1])))
        except ValueError:
            if vertices:
                break
        if len(vertices) == count:
            break
    if len(vertices) != count:
        raise ValueError(f"failed to read {count} final-geometry vertices: {path}")
    return np.asarray(vertices, dtype=np.float64)


def _geometry_bounds_qa(
    existing_dir: Path,
    left_dir: Path,
    radial_shift_cm: float,
) -> dict[str, Any]:
    ll = 0.9982
    rc = 7.949
    pitch = (20.9332 - rc) / 3.0
    z0 = 14.0 + 3.2936
    z1 = z0 + ll
    shifts = {"left": -radial_shift_cm, "anchor": 0.0, "right": radial_shift_cm}
    result: dict[str, Any] = {}
    for case in CASES:
        vertices = _read_final_vertices(_geometry_path(case, existing_dir, left_dir))
        expected_bounds = [
            [rc, rc + ll],
            [rc + pitch + shifts[case], rc + pitch + shifts[case] + ll],
            [rc + 2.0 * pitch, rc + 2.0 * pitch + ll],
        ]
        expected_points = np.asarray(
            [(x, z) for bound in expected_bounds for x in bound for z in (z0, z1)],
            dtype=np.float64,
        )
        worst = 0.0
        for point in expected_points:
            worst = max(worst, float(np.min(np.linalg.norm(vertices - point[None], axis=1))))
        if worst > 1.0e-8:
            raise RuntimeError(f"COMSOL geometry does not match expected coil bounds: {case}, {worst}")
        result[case] = {
            "coil_r_bounds_cm": expected_bounds,
            "coil_z_bounds_cm": [z0, z1],
            "maximum_expected_vertex_distance_cm": worst,
        }
    return result


def _prepare_inference(args: argparse.Namespace) -> dict[str, Any]:
    row, base, r, z, plasma = v7._load_anchor(str(args.anchor_case))
    dr = float(np.median(np.diff(r)))
    dz = float(np.median(np.diff(z)))
    if not np.isclose(dr, dz, rtol=0.0, atol=1.0e-6):
        raise ValueError("expected an isotropic SDF grid")
    active = v3._active_part_indices(base)
    if len(active) != 3:
        raise ValueError(f"expected three active coils, got {active}")
    middle = active[1]
    pixels = int(round(float(args.radial_shift_cm) / dr))
    left = base.copy()
    left[middle] = v7._shift_mask(base[middle], column_shift=-pixels)
    right = base.copy()
    right[middle] = v7._shift_mask(base[middle], column_shift=pixels)
    stacks = [left, base, right]
    for stack, label in zip(stacks, CASES, strict=True):
        v7._check_no_overlap(stack, active, label)
    feature_maps = [v3.part_source_maps_from_stack(stack) for stack in stacks]
    reconstruction = v7._anchor_reconstruction_error(row, feature_maps[1])

    dimension = v3.RepresentationSurrogate(
        representation="dimension",
        run_dir=args.dimension_run.resolve(),
        dataset_root=v3.DATASET_ROOT,
        protocol="structure_holdout",
        wafer_layers=int(args.wafer_layers),
        model_id="u_no",
    )
    sdf_raw = v3.RepresentationSurrogate(
        representation="union_sdf",
        run_dir=args.sdf_run.resolve(),
        dataset_root=v3.DATASET_ROOT,
        protocol="structure_holdout",
        wafer_layers=int(args.wafer_layers),
        model_id="u_no",
    )
    sdf: Any = sdf_raw
    if args.sdf_condition_baseline is not None:
        sdf = _ConditionResidualSurrogate(sdf_raw, args.sdf_condition_baseline)
    inference = v3._infer_path(
        row=row,
        feature_maps=feature_maps,
        dim=dimension,
        sdf=sdf,
        radial_bins=int(args.radial_bins),
    )
    distinct_sdf = len(
        {
            np.asarray(maps["part_sdf_union"], dtype=np.float32).tobytes()
            + np.asarray(maps["part_source_mean"], dtype=np.float32).tobytes()
            for maps in feature_maps
        }
    )
    if distinct_sdf != 3:
        raise RuntimeError(f"expected three distinct SDF inputs, got {distinct_sdf}")
    return {
        "row": row,
        "r": r,
        "z": z,
        "plasma": plasma,
        "dr": dr,
        "dz": dz,
        "active": active,
        "middle": middle,
        "stacks": stacks,
        "feature_maps": feature_maps,
        "inference": inference,
        "anchor_reconstruction": reconstruction,
        "sdf_distinct_inputs": distinct_sdf,
    }


def _raster_iou(
    data: dict[str, Any],
    geometry_qa: dict[str, Any],
) -> dict[str, float]:
    r = np.asarray(data["r"], dtype=np.float64)
    z = np.asarray(data["z"], dtype=np.float64)
    rr, zz = np.meshgrid(r, z, indexing="xy")
    result: dict[str, float] = {}
    for index, case in enumerate(CASES):
        analytic = np.zeros(rr.shape, dtype=bool)
        z0, z1 = geometry_qa[case]["coil_z_bounds_cm"]
        for r0, r1 in geometry_qa[case]["coil_r_bounds_cm"]:
            analytic |= (rr >= r0) & (rr <= r1) & (zz >= z0) & (zz <= z1)
        sdf_mask = np.max(np.asarray(data["stacks"][index])[data["active"]], axis=0) > 0.5
        union = np.count_nonzero(analytic | sdf_mask)
        iou = float(np.count_nonzero(analytic & sdf_mask) / max(union, 1))
        if iou < 0.98:
            raise RuntimeError(f"COMSOL/SDF coil raster IoU too low: {case}={iou}")
        result[case] = iou
    return result


def _relative_l2(prediction: np.ndarray, truth: np.ndarray) -> float:
    return prior._relative_l2(
        np.asarray(prediction, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    )


def _metric_tables(
    comsol: dict[str, dict[str, np.ndarray]],
    valid: np.ndarray,
    data: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sdf_fields = data["inference"]["sdf_fields"]
    dimension_fields = data["inference"]["dim_fields"]
    accuracy: list[dict[str, Any]] = []
    response: list[dict[str, Any]] = []
    anchor_index = CASES.index("anchor")
    for index, case in enumerate(CASES):
        for field in FIELDS:
            truth = np.asarray(comsol[case][field], dtype=np.float64)[valid]
            sdf = np.asarray(sdf_fields[index][field], dtype=np.float64)[valid]
            dimension = np.asarray(dimension_fields[field], dtype=np.float64)[valid]
            accuracy.extend(
                [
                    {
                        "case": case,
                        "field": field,
                        "model": "Dimension-UNO",
                        "relative_l2_pct": _relative_l2(dimension, truth),
                    },
                    {
                        "case": case,
                        "field": field,
                        "model": "SDF-UNO",
                        "relative_l2_pct": _relative_l2(sdf, truth),
                    },
                ]
            )
            if case == "anchor":
                continue
            truth_anchor = np.asarray(comsol["anchor"][field], dtype=np.float64)[valid]
            sdf_anchor = np.asarray(sdf_fields[anchor_index][field], dtype=np.float64)[valid]
            truth_delta = truth - truth_anchor
            sdf_delta = sdf - sdf_anchor
            truth_norm = float(np.linalg.norm(truth_delta))
            sdf_norm = float(np.linalg.norm(sdf_delta))
            response.append(
                {
                    "case": case,
                    "field": field,
                    "comsol_change_rel_anchor_pct": 100.0
                    * truth_norm
                    / max(float(np.linalg.norm(truth_anchor)), 1.0e-30),
                    "sdf_change_rel_anchor_pct": 100.0
                    * sdf_norm
                    / max(float(np.linalg.norm(sdf_anchor)), 1.0e-30),
                    "dimension_change_rel_anchor_pct": 0.0,
                    "sdf_delta_cosine_with_comsol": prior._cosine(sdf_delta, truth_delta),
                    "sdf_to_comsol_change_norm_ratio": sdf_norm / max(truth_norm, 1.0e-30),
                    "sdf_delta_error_rel_comsol_delta_pct": _relative_l2(
                        sdf_delta, truth_delta
                    ),
                }
            )
    return accuracy, response


def _wafer_tables(
    comsol: dict[str, dict[str, np.ndarray]],
    data: dict[str, Any],
    radial_bins: int,
    sdf_run: Path,
    sdf_condition_baseline: Path | None = None,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], list[dict[str, Any]]]:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    surrogate_raw = v3.RepresentationSurrogate(
        representation="union_sdf",
        run_dir=sdf_run.resolve(),
        dataset_root=v3.DATASET_ROOT,
        protocol="structure_holdout",
        wafer_layers=10,
        model_id="u_no",
    )
    surrogate: Any = surrogate_raw
    if sdf_condition_baseline is not None:
        surrogate = _ConditionResidualSurrogate(surrogate_raw, sdf_condition_baseline)
    metric = BohmMetrics(surrogate, radial_bins=int(radial_bins))
    truth_tensors = {
        field: torch.from_numpy(
            np.stack([comsol[case][field] for case in CASES]).astype(np.float32)
        ).to(surrogate.device)
        for field in FIELDS
    }
    with torch.no_grad():
        truth_metrics = metric(truth_tensors)
    truth_profiles = truth_metrics["bin_flux"].detach().cpu().numpy().astype(np.float64)
    sdf_profiles = np.asarray(data["inference"]["sdf_profiles"], dtype=np.float64)
    dimension_profile = np.asarray(data["inference"]["dim_profile"], dtype=np.float64)
    anchor_index = CASES.index("anchor")
    truth_change = 100.0 * (truth_profiles - truth_profiles[anchor_index]) / np.maximum(
        np.abs(truth_profiles[anchor_index]), 1.0e-30
    )
    sdf_change = 100.0 * (sdf_profiles - sdf_profiles[anchor_index]) / np.maximum(
        np.abs(sdf_profiles[anchor_index]), 1.0e-30
    )
    radius = np.asarray(data["inference"]["radial_centers"], dtype=np.float64)

    bins: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for index, case in enumerate(CASES):
        for bin_index, radius_cm in enumerate(radius):
            bins.append(
                {
                    "case": case,
                    "radial_bin": bin_index + 1,
                    "radius_cm": float(radius_cm),
                    "comsol_flux_m2_s": float(truth_profiles[index, bin_index]),
                    "sdf_flux_m2_s": float(sdf_profiles[index, bin_index]),
                    "dimension_flux_m2_s": float(dimension_profile[bin_index]),
                    "comsol_change_pct": float(truth_change[index, bin_index]),
                    "sdf_change_pct": float(sdf_change[index, bin_index]),
                    "dimension_change_pct": 0.0,
                }
            )
        row: dict[str, Any] = {
            "case": case,
            "comsol_profile_rel_l2_vs_anchor_pct": _relative_l2(
                truth_profiles[index], truth_profiles[anchor_index]
            ),
            "sdf_absolute_profile_error_pct": _relative_l2(
                sdf_profiles[index], truth_profiles[index]
            ),
            "dimension_absolute_profile_error_pct": _relative_l2(
                dimension_profile, truth_profiles[index]
            ),
            "comsol_uniformity_max_deviation_pct": float(
                100.0 * truth_metrics["max_deviation"].detach().cpu().numpy()[index]
            ),
            "sdf_uniformity_max_deviation_pct": float(data["inference"]["sdf_dmax"][index]),
            "dimension_uniformity_max_deviation_pct": float(data["inference"]["dim_dmax"]),
        }
        if case != "anchor":
            row.update(
                {
                    "comsol_largest_abs_bin_change_pct": float(
                        np.max(np.abs(truth_change[index]))
                    ),
                    "sdf_largest_abs_bin_change_pct": float(np.max(np.abs(sdf_change[index]))),
                    "dimension_largest_abs_bin_change_pct": 0.0,
                    "change_profile_rmse_percentage_points": float(
                        np.sqrt(np.mean((sdf_change[index] - truth_change[index]) ** 2))
                    ),
                    "change_profile_correlation": float(
                        np.corrcoef(sdf_change[index], truth_change[index])[0, 1]
                    ),
                }
            )
        summary.append(row)
    arrays = {
        "radial_centers": radius,
        "comsol_wafer_profiles": truth_profiles,
        "sdf_wafer_profiles": sdf_profiles,
        "dimension_wafer_profile": dimension_profile,
        "comsol_wafer_changes_pct": truth_change,
        "sdf_wafer_changes_pct": sdf_change,
    }
    return arrays, bins, summary


def _lookup(
    rows: list[dict[str, Any]],
    *,
    case: str,
    model: str | None = None,
    field: str | None = None,
) -> dict[str, Any]:
    matches = [
        row
        for row in rows
        if row["case"] == case
        and (model is None or row.get("model") == model)
        and (field is None or row.get("field") == field)
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one row for {case}/{model}/{field}, got {len(matches)}")
    return matches[0]


def _crop(data: dict[str, Any], padding_cm: float = 1.2) -> tuple[slice, slice]:
    union = np.max(
        np.stack([np.max(stack, axis=0) for stack in data["stacks"]]), axis=0
    ) > 0.5
    rows, columns = np.where(union)
    row_pad = int(np.ceil(padding_cm / float(data["dz"])))
    column_pad = int(np.ceil(padding_cm / float(data["dr"])))
    return (
        slice(max(int(rows.min()) - row_pad, 0), min(int(rows.max()) + row_pad + 1, union.shape[0])),
        slice(
            max(int(columns.min()) - column_pad, 0),
            min(int(columns.max()) + column_pad + 1, union.shape[1]),
        ),
    )


def _physical_panel(
    axis: plt.Axes,
    data: dict[str, Any],
    index: int,
    row_slice: slice,
    column_slice: slice,
) -> None:
    stack = np.asarray(data["stacks"][index])
    anchor = np.asarray(data["stacks"][CASES.index("anchor")])
    middle = int(data["middle"])
    fixed = np.max(np.delete(stack, middle, axis=0), axis=0) > 0.5
    moving = stack[middle] > 0.5
    rgb = np.ones((*fixed.shape, 3), dtype=np.float64)
    rgb[fixed] = np.asarray([0.38, 0.42, 0.50])
    rgb[moving] = np.asarray(colors.to_rgb(ORANGE if CASES[index] != "anchor" else MID))
    r = np.asarray(data["r"])[column_slice]
    z = np.asarray(data["z"])[row_slice]
    extent = [float(r.min()), float(r.max()), float(z.min()), float(z.max())]
    axis.imshow(
        rgb[row_slice, column_slice],
        origin="lower",
        extent=extent,
        interpolation="nearest",
        aspect="equal",
    )
    original_middle = (anchor[middle] > 0.5)[row_slice, column_slice]
    axis.contour(
        r,
        z,
        original_middle.astype(float),
        levels=[0.5],
        colors=[BLUE],
        linestyles=["--"],
        linewidths=1.3,
    )
    axis.set_xlabel("Radius r  (cm)")
    axis.set_ylabel("Axial position z  (cm)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=8.0)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    return v3._save(fig, out_dir, stem)


def _plot_direct(
    out_dir: Path,
    data: dict[str, Any],
    arrays: dict[str, np.ndarray],
    wafer_rows: list[dict[str, Any]],
) -> list[str]:
    row_slice, column_slice = _crop(data)
    truth = arrays["comsol_wafer_profiles"] / 1.0e20
    sdf = arrays["sdf_wafer_profiles"] / 1.0e20
    dimension = arrays["dimension_wafer_profile"] / 1.0e20
    radius = arrays["radial_centers"]
    all_values = np.concatenate([truth.ravel(), sdf.ravel(), dimension.ravel()])
    pad = max(0.05, 0.07 * float(np.ptp(all_values)))
    y_limits = (float(all_values.min() - pad), float(all_values.max() + pad))

    fig = plt.figure(figsize=(14.8, 9.1))
    grid = fig.add_gridspec(
        3,
        3,
        height_ratios=(0.72, 1.25, 0.78),
        left=0.065,
        right=0.985,
        top=0.81,
        bottom=0.10,
        hspace=0.59,
        wspace=0.23,
    )
    v3._header(
        fig,
        "Direct comparison of left, equal, and right middle-coil layouts",
        "COMSOL 6.4 truth and completed UNO checkpoints; the same operating conditions, radial bins, and y-axis are used in all three columns.",
    )
    for index, case in enumerate(CASES):
        geometry_axis = fig.add_subplot(grid[0, index])
        profile_axis = fig.add_subplot(grid[1, index])
        geometry_axis.set_title(CASE_LABELS[case], fontsize=11.0, fontweight="bold", pad=8)
        _physical_panel(geometry_axis, data, index, row_slice, column_slice)
        profile_axis.plot(
            radius,
            truth[index],
            color=BLACK,
            linewidth=2.5,
            marker="o",
            markerfacecolor=WHITE,
            markeredgecolor=BLACK,
            markersize=3.4,
            label="COMSOL truth",
        )
        profile_axis.plot(
            radius,
            dimension,
            color=BLUE,
            linewidth=2.1,
            linestyle=":",
            marker="^",
            markersize=3.0,
            markevery=(1, 2),
            label="Dimension-UNO",
        )
        profile_axis.plot(
            radius,
            sdf[index],
            color=ORANGE,
            linewidth=2.3,
            linestyle="--",
            marker="s",
            markersize=3.0,
            markevery=2,
            label="SDF-UNO",
        )
        profile_axis.set_xlim(float(radius.min()), float(radius.max()))
        profile_axis.set_ylim(*y_limits)
        profile_axis.set_xlabel("Wafer radius r  (cm)")
        profile_axis.set_ylabel(
            r"Bohm ion flux  ($10^{20}$ m$^{-2}$ s$^{-1}$)" if index == 0 else ""
        )
        profile_axis.grid(axis="y", color=GRID, linewidth=0.7)
        profile_axis.spines[["top", "right"]].set_visible(False)
        row = _lookup(wafer_rows, case=case)
        profile_axis.text(
            0.03,
            0.05,
            "profile relative L2 error\n"
            f"Dimension {float(row['dimension_absolute_profile_error_pct']):.2f}%  |  "
            f"SDF {float(row['sdf_absolute_profile_error_pct']):.2f}%",
            transform=profile_axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.0,
            bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.90, "pad": 2.0},
        )
        if index == 0:
            profile_axis.legend(frameon=False, loc="upper left", fontsize=7.8)

    error_axis = fig.add_subplot(grid[2, :])
    x = np.arange(3, dtype=float)
    width = 0.28
    dim_errors = np.asarray(
        [float(_lookup(wafer_rows, case=case)["dimension_absolute_profile_error_pct"]) for case in CASES]
    )
    sdf_errors = np.asarray(
        [float(_lookup(wafer_rows, case=case)["sdf_absolute_profile_error_pct"]) for case in CASES]
    )
    bars_dim = error_axis.bar(
        x - width / 2,
        dim_errors,
        width,
        color=BLUE,
        edgecolor=INK,
        linewidth=0.7,
        hatch="//",
        label="Dimension-UNO",
    )
    bars_sdf = error_axis.bar(
        x + width / 2,
        sdf_errors,
        width,
        color=ORANGE,
        edgecolor=INK,
        linewidth=0.7,
        label="SDF-UNO",
    )
    error_axis.bar_label(bars_dim, fmt="%.2f%%", padding=3, fontsize=8.8)
    error_axis.bar_label(bars_sdf, fmt="%.2f%%", padding=3, fontsize=8.8)
    error_axis.set_xticks(x, [CASE_LABELS[case] for case in CASES])
    error_axis.set_ylabel("Profile relative L2 error  (%)\nlower is better")
    error_axis.set_ylim(0.0, 1.22 * float(max(dim_errors.max(), sdf_errors.max())))
    error_axis.grid(axis="y", color=GRID, linewidth=0.7)
    error_axis.spines[["top", "right"]].set_visible(False)
    error_axis.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.4)
    fig.text(
        0.985,
        0.025,
        "Both shifted COMSOL cases are validation-only and were not added to training.",
        ha="right",
        fontsize=8.5,
        color=MID,
    )
    return _save(fig, out_dir, "00_left_equal_right_direct_comparison")


def _plot_response(
    out_dir: Path,
    arrays: dict[str, np.ndarray],
    wafer_rows: list[dict[str, Any]],
) -> list[str]:
    radius = arrays["radial_centers"]
    truth = arrays["comsol_wafer_changes_pct"]
    sdf = arrays["sdf_wafer_changes_pct"]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.5))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.76, bottom=0.18, wspace=0.30)
    v3._header(
        fig,
        "Response to moving the middle coil left or right",
        "Change from the original equal-spacing profile; Dimension-UNO is exactly zero because its seven scalar inputs are unchanged.",
    )
    for panel, case in enumerate(("left", "right")):
        index = CASES.index(case)
        axis = axes[panel]
        axis.plot(radius, truth[index], color=BLACK, linewidth=2.6, label="COMSOL truth")
        axis.plot(radius, sdf[index], color=ORANGE, linewidth=2.4, linestyle="--", label="SDF-UNO")
        axis.axhline(0.0, color=BLUE, linewidth=2.1, linestyle=":", label="Dimension-UNO")
        limit = 1.12 * max(
            float(np.max(np.abs(truth[index]))), float(np.max(np.abs(sdf[index]))), 1.0
        )
        axis.set_ylim(-limit, limit)
        axis.set_xlim(float(radius.min()), float(radius.max()))
        axis.set_xlabel("Wafer radius r  (cm)")
        axis.set_ylabel("Change from original profile  (%)" if panel == 0 else "")
        axis.set_title(
            f"{'A' if panel == 0 else 'B'}. {CASE_LABELS[case]}",
            loc="left",
            fontsize=11.2,
            fontweight="bold",
        )
        axis.grid(axis="y", color=GRID, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        row = _lookup(wafer_rows, case=case)
        axis.text(
            0.03,
            0.05,
            f"profile correlation {float(row['change_profile_correlation']):.3f}",
            transform=axis.transAxes,
            fontsize=8.5,
            color=INK,
            bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.90, "pad": 2.0},
        )
        if panel == 0:
            axis.legend(frameon=False, loc="upper left", fontsize=8.0)

    magnitude_axis = axes[2]
    directions = ("Left -2.5 cm", "Right +2.5 cm")
    x = np.arange(2, dtype=float)
    width = 0.24
    truth_max = np.asarray(
        [float(_lookup(wafer_rows, case=case)["comsol_largest_abs_bin_change_pct"]) for case in ("left", "right")]
    )
    sdf_max = np.asarray(
        [float(_lookup(wafer_rows, case=case)["sdf_largest_abs_bin_change_pct"]) for case in ("left", "right")]
    )
    dim_max = np.zeros(2)
    for offset, values, color, label, hatch in (
        (-width, truth_max, BLACK, "COMSOL", ""),
        (0.0, sdf_max, ORANGE, "SDF-UNO", ""),
        (width, dim_max, BLUE, "Dimension-UNO", "//"),
    ):
        bars = magnitude_axis.bar(
            x + offset,
            values,
            width,
            color=color,
            edgecolor=INK,
            linewidth=0.7,
            hatch=hatch,
            label=label,
        )
        magnitude_axis.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.2)
    magnitude_axis.set_xticks(x, directions, rotation=12, ha="right")
    magnitude_axis.set_ylabel("Largest absolute profile change  (%)")
    magnitude_axis.set_ylim(0.0, 1.24 * float(max(truth_max.max(), sdf_max.max())))
    magnitude_axis.set_title("C. Response magnitude", loc="left", fontsize=11.2, fontweight="bold")
    magnitude_axis.grid(axis="y", color=GRID, linewidth=0.7)
    magnitude_axis.spines[["top", "right"]].set_visible(False)
    magnitude_axis.legend(frameon=False, loc="upper right", fontsize=7.8)
    return _save(fig, out_dir, "01_left_right_response_from_equal")


def _plot_field_accuracy(
    out_dir: Path,
    rows: list[dict[str, Any]],
) -> list[str]:
    max_error = max(float(row["relative_l2_pct"]) for row in rows)
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 5.7), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.70, bottom=0.18, wspace=0.24)
    v3._header(
        fig,
        "Full-field accuracy for left, equal, and right layouts",
        r"Relative L2 error over the same 128,000 plasma cells for $n_e$, $n_i$, $T_e$, and $\phi$; lower is better.",
    )
    y = np.arange(len(FIELDS), dtype=float)
    height = 0.34
    for panel, case in enumerate(CASES):
        axis = axes[panel]
        dimension = np.asarray(
            [float(_lookup(rows, case=case, field=field, model="Dimension-UNO")["relative_l2_pct"]) for field in FIELDS]
        )
        sdf = np.asarray(
            [float(_lookup(rows, case=case, field=field, model="SDF-UNO")["relative_l2_pct"]) for field in FIELDS]
        )
        bars_dim = axis.barh(
            y - height / 2,
            dimension,
            height,
            color=BLUE,
            edgecolor=INK,
            linewidth=0.7,
            hatch="//",
            label="Dimension-UNO",
        )
        bars_sdf = axis.barh(
            y + height / 2,
            sdf,
            height,
            color=ORANGE,
            edgecolor=INK,
            linewidth=0.7,
            label="SDF-UNO",
        )
        axis.bar_label(bars_dim, fmt="%.2f%%", padding=3, fontsize=7.8)
        axis.bar_label(bars_sdf, fmt="%.2f%%", padding=3, fontsize=7.8)
        axis.set_yticks(y, [FIELD_LABELS[field] for field in FIELDS])
        axis.invert_yaxis()
        axis.set_xlim(0.0, 1.15 * max_error)
        axis.set_xlabel("Full-field relative L2 error  (%)")
        axis.set_title(CASE_LABELS[case], fontsize=10.7, fontweight="bold")
        axis.grid(axis="x", color=GRID, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        wins = int(np.count_nonzero(sdf < dimension))
        axis.text(
            0.97,
            0.04,
            f"SDF lower: {wins}/4 fields",
            transform=axis.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            color=INK,
            fontweight="bold",
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.835),
        ncol=2,
        fontsize=8.2,
    )
    return _save(fig, out_dir, "02_left_equal_right_full_field_accuracy")


def _plot_density_change_maps(
    out_dir: Path,
    comsol: dict[str, dict[str, np.ndarray]],
    data: dict[str, Any],
    valid: np.ndarray,
    r: np.ndarray,
    z: np.ndarray,
) -> list[str]:
    anchor_truth = np.asarray(comsol["anchor"]["ne"], dtype=np.float64)
    anchor_sdf = np.asarray(
        data["inference"]["sdf_fields"][CASES.index("anchor")]["ne"], dtype=np.float64
    )
    scale = max(float(np.max(anchor_truth[valid])), 1.0)
    maps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for case in ("left", "right"):
        index = CASES.index(case)
        truth_delta = 100.0 * (
            np.asarray(comsol[case]["ne"], dtype=np.float64) - anchor_truth
        ) / scale
        sdf_delta = 100.0 * (
            np.asarray(data["inference"]["sdf_fields"][index]["ne"], dtype=np.float64)
            - anchor_sdf
        ) / scale
        residual = sdf_delta - truth_delta
        maps.append((truth_delta, sdf_delta, residual))
    limit = max(
        0.1,
        float(
            np.percentile(
                np.abs(
                    np.concatenate(
                        [array[valid] for case_maps in maps for array in case_maps]
                    )
                ),
                99.2,
            )
        ),
    )
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.91, top=0.80, bottom=0.10, hspace=0.24, wspace=0.16)
    v3._header(
        fig,
        "Electron-density response to left and right coil shifts",
        r"Each map is $100\,\Delta n_e / \max(n_{e,\,\mathrm{COMSOL\ anchor}})$; the same color scale is used in all six panels.",
    )
    extent = [float(r.min()), float(r.max()), float(z.min()), float(z.max())]
    norm = colors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    image = None
    for row, (case, case_maps) in enumerate(zip(("left", "right"), maps, strict=True)):
        for column, (title, values) in enumerate(
            zip(("COMSOL change", "SDF-UNO change", "SDF - COMSOL residual"), case_maps, strict=True)
        ):
            display = np.where(valid, values, np.nan)
            image = axes[row, column].imshow(
                display,
                origin="lower",
                extent=extent,
                cmap="coolwarm",
                norm=norm,
                interpolation="nearest",
                aspect="equal",
                rasterized=True,
            )
            if row == 0:
                axes[row, column].set_title(title, fontsize=10.5, fontweight="bold")
            axes[row, column].set_xlabel("Radius r  (cm)")
            if column == 0:
                axes[row, column].set_ylabel(
                    f"{CASE_LABELS[case]}\nAxial position z  (cm)"
                )
            axes[row, column].tick_params(labelsize=7.8)
    assert image is not None
    colorbar = fig.colorbar(image, ax=list(axes.ravel()), fraction=0.023, pad=0.025)
    colorbar.set_label("Electron-density change  (% of anchor peak)")
    fig.text(
        0.91,
        0.035,
        "Dimension-UNO change is identically zero for both shifts.",
        ha="right",
        fontsize=8.5,
        color=MID,
    )
    return _save(fig, out_dir, "03_left_right_electron_density_change_maps")


def _write_report(
    out_dir: Path,
    args: argparse.Namespace,
    manifests: tuple[dict[str, Any], dict[str, Any]],
    geometry_qa: dict[str, Any],
    raster_iou: dict[str, float],
    anchor_reproduction: dict[str, Any],
    data: dict[str, Any],
    accuracy_rows: list[dict[str, Any]],
    response_rows: list[dict[str, Any]],
    wafer_rows: list[dict[str, Any]],
    generated: list[str],
) -> None:
    density_response = {
        case: _lookup(response_rows, case=case, field="ne") for case in ("left", "right")
    }
    wafer_response = {case: _lookup(wafer_rows, case=case) for case in CASES}
    field_wins = {}
    for case in CASES:
        wins = 0
        for field in FIELDS:
            dim = float(
                _lookup(accuracy_rows, case=case, field=field, model="Dimension-UNO")[
                    "relative_l2_pct"
                ]
            )
            sdf = float(
                _lookup(accuracy_rows, case=case, field=field, model="SDF-UNO")[
                    "relative_l2_pct"
                ]
            )
            wins += int(sdf < dim)
        field_wins[case] = f"{wins}/4"
    summary = {
        "schema": "icp_uno_left_equal_right_comsol_comparison_v2",
        "anchor_case": str(args.anchor_case),
        "radial_shift_cm": float(args.radial_shift_cm),
        "training_changed": args.sdf_run.resolve() != v3.SDF_RUN.resolve(),
        "dimension_run": str(args.dimension_run.resolve()),
        "sdf_run": str(args.sdf_run.resolve()),
        "sdf_condition_baseline": (
            str(args.sdf_condition_baseline.resolve())
            if args.sdf_condition_baseline is not None
            else None
        ),
        "comsol_version": manifests[0].get("comsol_version"),
        "study": manifests[0].get("study"),
        "source_model_sha256": manifests[0].get("model_sha256"),
        "anchor_parameters": manifests[0].get("parameters"),
        "valid_plasma_cells": 128000,
        "anchor_reproduction": anchor_reproduction,
        "geometry_bounds_qa": geometry_qa,
        "comsol_sdf_coil_raster_iou": raster_iou,
        "sdf_distinct_inputs": int(data["sdf_distinct_inputs"]),
        "dimension_distinct_inputs": 1,
        "wafer_response": wafer_response,
        "electron_density_response": density_response,
        "sdf_lower_full_field_error_count": field_wins,
        "required_caveat": (
            "The -2.5 cm and +2.5 cm layouts are two COMSOL validation points, not training data. "
            "They validate these points but do not guarantee the entire unequal-spacing path."
        ),
        "generated_files": generated,
    }
    (out_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    readme = f"""# UNO left/equal/right unequal-spacing comparison

The middle coil is evaluated at `-{float(args.radial_shift_cm):.1f} cm`, the
original equal-spacing position, and `+{float(args.radial_shift_cm):.1f} cm`.
Both shifted COMSOL cases are validation-only and were not added to training.

## Main figures

- `00_left_equal_right_direct_comparison.svg`: geometry, absolute Bohm profile,
  and profile relative-L2 error for all three layouts.
- `01_left_right_response_from_equal.svg`: left/right changes from the anchor.
- `02_left_equal_right_full_field_accuracy.svg`: `ne`, `ni`, `Te`, `phi`
  full-field errors.
- `03_left_right_electron_density_change_maps.svg`: spatial COMSOL/SDF density
  response and residual.

## Reproduce

Reproduction arguments are recorded in `validation_summary.json`.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    args = _args()
    existing_dir = args.existing_comsol_dir.resolve()
    left_dir = args.left_comsol_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    v3._style()

    manifests = _load_manifests(existing_dir, left_dir)
    comsol, r, z, valid = _load_comsol(existing_dir, left_dir)
    anchor_reproduction = prior._anchor_reproduction(
        comsol["anchor"], valid, str(args.anchor_case)
    )
    if max(float(row["relative_l2_pct"]) for row in anchor_reproduction.values()) > 1.0e-3:
        raise RuntimeError(f"COMSOL anchor reproduction failed: {anchor_reproduction}")
    geometry_qa = _geometry_bounds_qa(
        existing_dir, left_dir, float(args.radial_shift_cm)
    )
    data = _prepare_inference(args)
    if not np.allclose(r, np.asarray(data["r"]), rtol=0.0, atol=1.0e-6):
        raise ValueError("COMSOL and SDF radial grids differ")
    if not np.allclose(z, np.asarray(data["z"]), rtol=0.0, atol=1.0e-6):
        raise ValueError("COMSOL and SDF axial grids differ")
    raster_iou = _raster_iou(data, geometry_qa)
    accuracy_rows, response_rows = _metric_tables(comsol, valid, data)
    arrays, profile_rows, wafer_rows = _wafer_tables(
        comsol,
        data,
        int(args.radial_bins),
        args.sdf_run,
        args.sdf_condition_baseline,
    )

    _write_csv(out_dir / "field_accuracy.csv", accuracy_rows)
    _write_csv(out_dir / "field_response_metrics.csv", response_rows)
    _write_csv(out_dir / "wafer_profile_bins.csv", profile_rows)
    _write_csv(out_dir / "wafer_summary.csv", wafer_rows)
    np.savez_compressed(
        out_dir / "comparison_arrays.npz",
        r=r,
        z=z,
        valid=valid.astype(np.uint8),
        **arrays,
    )

    generated: list[str] = []
    generated += _plot_direct(out_dir, data, arrays, wafer_rows)
    generated += _plot_response(out_dir, arrays, wafer_rows)
    generated += _plot_field_accuracy(out_dir, accuracy_rows)
    generated += _plot_density_change_maps(out_dir, comsol, data, valid, r, z)
    _write_report(
        out_dir,
        args,
        manifests,
        geometry_qa,
        raster_iou,
        anchor_reproduction,
        data,
        accuracy_rows,
        response_rows,
        wafer_rows,
        generated,
    )
    print(json.dumps({"out_dir": str(out_dir), "generated": generated}, indent=2))


if __name__ == "__main__":
    main()
