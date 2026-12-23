"""Physical validation and figures for the finite foundation experiments.

Training and inverse transforms stay in the public saved-inference path.  This
experiment report deliberately uses actual rectilinear coordinates and central
stencils, rather than relabeling the product's grid-index diagnostics.
"""
from __future__ import annotations

import csv
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from plasma_surrogate.core.artifact_store import ArtifactStore
from plasma_surrogate.eval.held_out import evaluate_test_predictions, save_test_predictions
from plasma_surrogate.eval.metrics import rmse
from plasma_surrogate.infer import Predictor
from plasma_surrogate.models.checkpoint import read_checkpoint_metadata


def checkpoint_signature(path: Path) -> dict[str, str]:
    return {str(p.relative_to(path)): sha256(p.read_bytes()).hexdigest()
            for p in sorted(path.rglob("*")) if p.is_file()}


def _central_gradient(field: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Difference form avoids spurious nonzero derivatives of a constant field
    # from cancellation of nonuniform-coordinate interpolation coefficients.
    dx, dy = np.diff(x), np.diff(y)
    xm, xp = dx[:-1], dx[1:]
    ym, yp = dy[:-1, None], dy[1:, None]
    center = field[1:-1, 1:-1]
    gx = ((field[1:-1, 2:] - center) * (xm / (xp * (xm + xp)))[None, :]
          + (center - field[1:-1, :-2]) * (xp / (xm * (xm + xp)))[None, :])
    gy = ((field[2:, 1:-1] - center) * (ym / (yp * (ym + yp)))
          + (center - field[:-2, 1:-1]) * (yp / (ym * (ym + yp))))
    return gy, gx


def physical_case_metrics(true: np.ndarray, pred: np.ndarray, mask: np.ndarray,
                          coordinates: np.ndarray, distance: np.ndarray) -> dict[str, Any]:
    """One field, one case; no clipping, finite-point intersection or epsilon norm."""
    t, p = np.asarray(true, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    raw_mask = np.asarray(mask)
    if not np.all(np.isfinite(raw_mask)):
        raise ValueError("physical spatial report requires a finite domain mask")
    m = np.asarray(raw_mask, dtype=bool)
    c = np.asarray(coordinates, dtype=np.float64)
    d = np.asarray(distance, dtype=np.float64)
    if t.ndim != 2 or p.shape != t.shape or m.shape != t.shape or d.shape != t.shape:
        raise ValueError("physical spatial report requires matching [H,W] fields/domain/distance")
    if c.shape != (2, *t.shape) or not np.all(np.isfinite(c)):
        raise ValueError("physical spatial report requires finite [2,H,W] coordinates")
    if not m.any() or not np.all(np.isfinite(d[m])):
        raise ValueError("physical spatial report requires a nonempty declared finite domain")
    if not (np.all(np.isfinite(t[m])) and np.all(np.isfinite(p[m]))):
        raise ValueError("physical spatial report found nonfinite values inside the declared domain")
    x, y = c[0, 0, :], c[1, :, 0]
    if not (np.allclose(c[0], x[None, :], rtol=1e-7, atol=0.0)
            and np.allclose(c[1], y[:, None], rtol=1e-7, atol=0.0)):
        raise ValueError("physical spatial report currently requires rectilinear coordinates")
    for values in (x, y):
        delta = np.diff(values)
        if delta.size and not (np.all(delta > 0) or np.all(delta < 0)):
            raise ValueError("physical spatial report requires strictly monotone coordinates")
    truth_rms = float(np.sqrt(np.mean(t[m] ** 2)))
    if truth_rms == 0:
        raise ValueError("required relative RMSE is undefined for a zero-norm true field")
    absolute_rmse = rmse(t[m], p[m])
    relative_rmse = absolute_rmse / truth_rms
    # The 2-cell band is explicitly a grid band, not a physical thickness.
    boundary = m & (np.abs(d) <= 2.0)
    if not boundary.any():
        raise ValueError("physical spatial report resolved an empty 2-cell boundary band")
    boundary_relative = rmse(t[boundary], p[boundary]) / truth_rms
    stencil = np.zeros_like(m)
    gradient_relative, gradient_reason = None, "no_interior_central_stencil"
    gradient_points = 0
    if min(t.shape) >= 3:
        stencil[1:-1, 1:-1] = (m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1]
                                    & m[1:-1, :-2] & m[1:-1, 2:])
        gradient_points = int(stencil.sum())
        if gradient_points:
            # Only complete in-domain central stencils are subsequently used.
            ty, tx = _central_gradient(t, x, y)
            py, px = _central_gradient(p, x, y)
            inner = stencil[1:-1, 1:-1]
            denominator = float(np.sum(tx[inner] ** 2 + ty[inner] ** 2))
            if denominator > 0:
                numerator = float(np.sum((px[inner] - tx[inner]) ** 2
                                         + (py[inner] - ty[inner]) ** 2))
                gradient_relative = float(np.sqrt(numerator / denominator))
                gradient_reason = ""
            else:
                gradient_reason = "zero_true_gradient_norm"
    point_abs = np.abs(p[m] - t[m])
    low = m & (np.abs(t) <= 0.1 * np.max(np.abs(t[m])))
    score = relative_rmse + 0.25 * boundary_relative
    if gradient_relative is not None:
        score += 0.1 * gradient_relative
    return {
        "n_points": int(m.sum()), "rmse": absolute_rmse, "relative_rmse": relative_rmse,
        "gradient_relative_l2": gradient_relative, "gradient_unavailable_reason": gradient_reason,
        "gradient_points": gradient_points, "boundary_points": int(boundary.sum()),
        "boundary_relative_rmse": boundary_relative, "negative_fraction": float(np.mean(p[m] < 0)),
        "pred_min": float(p[m].min()), "true_min": float(t[m].min()),
        "true_rms": truth_rms, "absolute_error_p99": float(np.percentile(point_abs, 99)),
        "low_value_points": int(low.sum()),
        "low_value_rmse": rmse(t[low], p[low]) if low.any() else None,
        "error_above_plot_10percent_fraction": float(np.mean(point_abs > .1 * np.max(np.abs(t[m])))),
        "spatial_score": float(score),
    }


def _plots(output: Path, ids: list[str], targets: list[str], truth: dict, pred: dict,
           masks: np.ndarray, coordinates: np.ndarray, units: dict, coord_labels: list[str],
           scores: dict[str, float]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = sorted(ids, key=lambda key: (scores[key], key))
    selected = [("median", order[len(order) // 2]), ("worst", order[-1])]
    files = []
    for rank, case_id in selected:
        i = ids.index(case_id)
        c = coordinates[i]
        fig, axes = plt.subplots(len(targets), 3, figsize=(14, 3.3 * len(targets)), squeeze=False,
                                 constrained_layout=True)
        for row, target in enumerate(targets):
            t, p, m = truth[target][i, 0], pred[target][i, 0], masks[i] > .5
            peak = float(np.max(np.abs(t[m])))
            bounds = (float(t[m].min()), float(t[m].max()))
            if bounds[0] == bounds[1]:
                scale = abs(bounds[0]) or 1.0
                bounds = (bounds[0] - .01 * scale, bounds[1] + .01 * scale)
            for col, (values, title) in enumerate(((t, "Truth"), (p, "Prediction"),
                                                  ((p-t) / peak * 100, "Signed error / truth peak [%]"))):
                ax = axes[row, col]
                image = ax.pcolormesh(c[0], c[1], np.ma.array(values, mask=~m), shading="auto",
                                     cmap="coolwarm" if col == 2 else "viridis",
                                     vmin=-10 if col == 2 else bounds[0],
                                     vmax=10 if col == 2 else bounds[1])
                ax.set_title(f"{target}: {title}" + (f" [{units[target]}]" if col < 2 else ""))
                ax.set_xlabel(coord_labels[0]); ax.set_ylabel(coord_labels[1])
                fig.colorbar(image, ax=ax, shrink=.85)
        fig.suptitle(f"{rank}: {case_id}\nOriginal domain; no clipping; saturated-error fractions in case_metrics.csv")
        path = output / f"fields_{rank}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        files.append(str(path))
    return files


def evaluate_cases(run_dir: str | Path, checkpoint_dir: str | Path, cases: list[dict],
                   output_dir: str | Path, *, axis_mode: str = "steady",
                   positive_targets: tuple[str, ...] | list[str] = (),
                   target_weights: dict[str, float] | None = None,
                   make_plots: bool = True) -> dict[str, Any]:
    """Evaluate one immutable saved checkpoint, without fitting or training."""
    root, output = Path(run_dir).resolve(), Path(output_dir).resolve()
    checkpoint = Path(checkpoint_dir)
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Spatial evaluation output must be new or empty: {output}")
    if not cases:
        raise ValueError("Spatial evaluation requires explicit nonempty cases")
    ids = [str(case["case_id"]) for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Spatial evaluation case IDs must be unique")
    output.mkdir(parents=True, exist_ok=True)
    before = checkpoint_signature(checkpoint)
    metadata = read_checkpoint_metadata(checkpoint, verify_weights=True)
    engine = Predictor.load(root, checkpoint_dir=checkpoint, output_dir=output / "inference",
                                     inference={"qoi": {"enabled": False}, "derived_fields": []})
    target_specs = [spec for spec in engine.result_metadata["targets"] if spec["id"] in metadata["output_keys"]]
    targets, units = [spec["id"] for spec in target_specs], {s["id"]: s["units"] for s in target_specs}
    weights = dict(target_weights or {name: 1.0 for name in targets})
    if set(weights) != set(targets) or any(not np.isfinite(v) or v < 0 for v in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("Spatial score weights must explicitly match targets and have positive finite total")
    weights = {key: float(value / sum(weights.values())) for key, value in weights.items()}
    truth, pred = {key: [] for key in targets}, {key: [] for key in targets}
    masks, coords, distances, rows, case_scores = [], [], [], [], {}
    grid = engine.result_metadata["grid"]
    components = list(grid["coord_components"])
    coordinate_units = dict(grid["coord_units"])
    if len(components) != 2 or any(not coordinate_units.get(name) for name in components):
        raise ValueError("Physical spatial evaluation requires declared units for both coordinate components")
    if len({coordinate_units[name] for name in components}) != 1:
        raise ValueError("Gradient vector components require coordinates expressed in the same declared unit")
    for case in cases:
        geometry = {"geom_id": case.get("geom_id", "default")}
        if engine.requires_case_structure:
            geometry["structure_npz"] = str(case["structure_npz"])
        result = engine.predict(cond=dict(case["cond"]), geom=geometry,
                                   axis={"mode": axis_mode, "value": float(case["axis"])}, save_outputs=False)
        m = np.asarray(result.geometry["mask_plasma"])
        c, d = np.asarray(result.geometry["coord_grid"]), np.asarray(result.geometry["distance_any"])
        masks.append(m); coords.append(c); distances.append(d)
        score = 0.0
        for target in targets:
            t = np.asarray(case["y"][target], dtype=np.float32).reshape(m.shape)
            p = np.asarray(result.fields_phys[target], dtype=np.float32).reshape(m.shape)
            truth[target].append(t[None]); pred[target].append(p[None])
            row = physical_case_metrics(t, p, m > .5, c, d)
            transform = dict(engine.transforms.target_transforms.get(target, {}))
            has_floor = str(transform.get("value_transform", "identity")) in {"log10_floor", "log1p"}
            floor = max(float(transform.get("floor", 0.0)), 1e-30) if has_floor else None
            row.update(case_id=str(case["case_id"]), target=target, units=units[target],
                       positivity_expected=target in positive_targets, floor_value=floor,
                       floor_hit_count=int(np.sum(p[m > .5] <= floor)) if has_floor else 0,
                       true_floor_hit_count=int(np.sum(t[m > .5] <= floor)) if has_floor else 0)
            rows.append(row)
            score += weights[target] * row["spatial_score"]
        case_scores[str(case["case_id"])] = float(score)
    true_arrays, pred_arrays = {k: np.stack(v) for k, v in truth.items()}, {k: np.stack(v) for k, v in pred.items()}
    mask_array, coordinate_array = np.stack(masks), np.stack(coords)
    potential = engine.target_role_schema.get("role_to_targets", {}).get("potential", [])
    archive = save_test_predictions(output, checkpoint_meta=metadata, case_ids=ids, targets=targets,
                                    true_eval=true_arrays, pred_eval=pred_arrays, mask_plasma=mask_array,
                                    potential_key=potential[0] if len(potential) == 1 else None)
    metrics = evaluate_test_predictions(archive, checkpoint_meta=metadata, case_ids=ids,
                                        targets=targets, spatial_shape=tuple(mask_array.shape[1:]))
    store = ArtifactStore(output)
    store.save_json("metrics.json", metrics)
    if not metrics["validity_flags"]["target_metrics_valid"]:
        raise ValueError("Saved checkpoint returned invalid required physical target metrics")
    np.savez_compressed(output / "coordinates.npz", case_ids=np.asarray(ids), coord_grid=coordinate_array,
                        distance_any=np.stack(distances))
    per_target = {}
    for target in targets:
        selected = [row for row in rows if row["target"] == target]
        relative = [row["relative_rmse"] for row in selected]
        gradients = [row["gradient_relative_l2"] for row in selected if row["gradient_relative_l2"] is not None]
        per_target[target] = {
            "units": units[target], "case_count": len(selected),
            "relative_rmse_mean": float(np.mean(relative)), "relative_rmse_p90": float(np.percentile(relative, 90)),
            "relative_rmse_worst": float(np.max(relative)), "rmse_mean": float(np.mean([r["rmse"] for r in selected])),
            "gradient_relative_l2_mean": float(np.mean(gradients)) if gradients else None,
            "gradient_available_cases": len(gradients),
            "negative_fraction_mean": float(np.mean([r["negative_fraction"] for r in selected])),
            "max_negative_fraction": float(max(r["negative_fraction"] for r in selected)),
            "pred_min": float(min(r["pred_min"] for r in selected)),
            "floor_hit_count": int(sum(r["floor_hit_count"] for r in selected)),
            "true_floor_hit_count": int(sum(r["true_floor_hit_count"] for r in selected)),
        }
    with (output / "case_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    images = _plots(output, ids, targets, true_arrays, pred_arrays, mask_array, coordinate_array, units,
                    [f"{name} [{coordinate_units[name]}]" for name in components], case_scores) if make_plots else []
    if before != checkpoint_signature(checkpoint):
        raise ValueError("Saved checkpoint changed during spatial evaluation")
    result = {"score": float(np.mean(list(case_scores.values()))), "per_target": per_target, "case_rows": rows,
              "case_scores": case_scores, "case_ids": ids, "archive": str(archive), "figures": images,
              "checkpoint": str(checkpoint), "checkpoint_sha256": before, "coordinate_units": coordinate_units,
              "coordinate_components": components, "target_weights": weights,
              "score_definition": "case mean of target-weighted (relative RMSE + 0.1 central physical gradient relative L2 + 0.25 boundary RMSE / full-domain truth RMS)",
              "gradient_definition": "interior central differences in actual coordinates; full stencil in declared domain; zero truth gradient is unavailable, with reason and count",
              "boundary_definition": "declared active points at distance_any <= 2 grid cells",
              "retrained": False, "checkpoint_unchanged": True}
    store.save_json("spatial_summary.json", result)
    return result
