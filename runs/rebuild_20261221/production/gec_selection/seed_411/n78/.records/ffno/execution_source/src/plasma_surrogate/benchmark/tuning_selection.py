"""Validation-only outer-selection helpers for benchmark and tuning workflows."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Sequence

import numpy as np

from plasma_surrogate.benchmark.eval_geometry import materialize_evaluation_spatial_geometry
from plasma_surrogate.core.deeponet_contract import load_supervised_boundary_targets, resolve_sample_idx_source
from plasma_surrogate.core.physics_contract import build_physics_cfg, resolve_epoch_scaled_physics
from plasma_surrogate.core.target_roles import resolve_physics_symbol_keys
from plasma_surrogate.eval.held_out import checkpoint_targets
from plasma_surrogate.features.geometry_feature_store import hash_array
from plasma_surrogate.train.loss_composer import _resolve_loss_target_multipliers, _resolve_supervised_cfg
from plasma_surrogate.core.model_specs import get_model_spec
from plasma_surrogate.train.physics_terms import active_physics_weights
from plasma_surrogate.train.selection import SPATIAL_SELECTION_MODE, resolve_spatial_selection_config
from plasma_surrogate.train.spatial_supervision import objective_boundary_distance_channels


VALIDATION_VALUE_KEY = "validation_selection_value"


def validation_selection_from_history(history: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Resolve one finite validation objective without consulting test metrics."""

    rows = [dict(row) for row in history]
    if not rows:
        return {
            "validation_selection_metric": "",
            VALIDATION_VALUE_KEY: float("nan"),
            "validation_selection_mode": "min",
            "validation_selection_reliable": False,
            "validation_selected_epoch": -1,
            "validation_selection_objective_version": "",
            "validation_selection_invalid_reason": "empty_history",
        }

    selected_rows = [row for row in rows if float(row.get("selected_epoch_flag", 0.0) or 0.0) > 0.5]
    selected = selected_rows[-1] if selected_rows else rows[-1]
    selection_mode = str(
        selected.get("selection_mode_effective", rows[-1].get("selection_mode_effective", "last"))
    ).strip().lower()
    if selection_mode == SPATIAL_SELECTION_MODE:
        metric = "selected_epoch_score"
        objective_mode = "min"
        raw_value = selected.get("selected_epoch_score")
    else:
        metric = "val_loss"
        objective_mode = "min"
        raw_value = (
            selected.get("selected_epoch_score")
            if selection_mode == "best_val_loss"
            else selected.get("val_loss")
        )
        if raw_value is None:
            raw_value = selected.get("val_loss")

    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        value = float("nan")
    try:
        epoch = int(float(selected.get("epoch", -1)))
    except (TypeError, ValueError):
        epoch = -1
    selection_valid = selected.get("selection_valid_flag")
    reliable = bool(np.isfinite(value))
    try:
        measured = float(selected.get("selection_evaluated", 1.0)) > 0.5
    except (TypeError, ValueError):
        measured = False
    reliable = reliable and measured
    if selection_valid is not None and selection_mode != "last":
        reliable = reliable and float(selection_valid) > 0.5
    return {
        "validation_selection_metric": metric,
        VALIDATION_VALUE_KEY: value,
        "validation_selection_mode": objective_mode,
        "validation_selection_reliable": reliable,
        "validation_selected_epoch": epoch,
        "validation_selection_objective_version": str(
            selected.get("selection_objective_version", "") or ""
        ),
        "validation_selection_invalid_reason": (
            "" if reliable else ("selection_metric_not_measured" if not measured else "nonfinite_or_invalid_validation_selection")
        ),
    }


def require_validation_objective(row: dict[str, Any]) -> tuple[float, str]:
    """Return the recorded validation objective and its optimization direction."""

    if VALIDATION_VALUE_KEY not in row:
        raise ValueError(
            "Validation-only tuning requires leaderboard.validation_selection_value; "
            "run training to produce the validation objective."
        )
    mode = str(row.get("validation_selection_mode", "")).strip().lower()
    if mode not in {"min", "max"}:
        raise ValueError("validation_selection_mode must be one of: min, max")
    try:
        value = float(row[VALIDATION_VALUE_KEY])
    except (TypeError, ValueError) as exc:
        raise ValueError("validation_selection_value must be numeric") from exc
    if not bool(row.get("validation_selection_reliable", True)) or not np.isfinite(value):
        raise ValueError("Validation objective is unavailable or unreliable")
    return value, mode


def _selected_history_row(history: Sequence[dict[str, Any]]) -> dict[str, Any]:
    selected = [row for row in history if float(row.get("selected_epoch_flag", 0.0) or 0.0) > 0.5]
    return dict(selected[-1] if selected else history[-1])


def _array_definition(value: Any) -> dict[str, Any]:
    array = np.asarray(value, dtype=np.float64)
    return {"shape": list(array.shape), "hash": hash_array(array)}


def _supervised_definition(loss_cfg: dict[str, Any], targets: list[str]) -> dict[str, Any]:
    # Use the composer's defaults and group weighting, rather than a second
    # interpretation of the loss in the benchmark orchestrator.
    cfg = _resolve_supervised_cfg(loss_cfg)
    _, multipliers, _ = _resolve_loss_target_multipliers(y_order=targets, loss_cfg=loss_cfg)
    fixed = cfg.pop("fixed_weights_by_var")
    if cfg["weighting"] == "fixed":
        multipliers = {name: value * float(fixed.get(name, 1.0)) for name, value in multipliers.items()}
    cfg["target_multipliers"] = multipliers
    if cfg["type"] != "huber":
        cfg.pop("delta")
    if cfg["weighting"] != "uncertainty":
        cfg.pop("sigma_init")
        cfg.pop("sigma_clamp")
    if not cfg["density_decomposition"]["enabled"]:
        cfg["density_decomposition"] = {"enabled": False}
    if not cfg["derived_qoi"]["bohm_wafer_profile"]["enabled"]:
        cfg["derived_qoi"] = {"bohm_wafer_profile": {"enabled": False}}
    physical = cfg["physical_weighting"]
    if not physical["density_weighted_targets"]:
        physical.pop("density_source")
    spatial = cfg["spatial"]
    spatial["targets"] = [name for name in targets if not spatial["targets"] or name in spatial["targets"]]
    if spatial["boundary_weight"] == 0.0:
        spatial.pop("boundary_band_px")
    if spatial["gradient_weight"] == 0.0:
        for key in ("gradient_spacing", "gradient_normalization", "gradient_epsilon"):
            spatial.pop(key)
    if spatial["multiscale_weight"] == 0.0:
        spatial.pop("multiscale_scales")
    return cfg


def _coefficient_auxiliary_definition(model: Any, loss_cfg: dict[str, Any]) -> dict[str, Any]:
    if not callable(getattr(model, "_resolve_coeff_loss_weight", None)):
        return {}
    resolve_weight = getattr(model, "_resolve_coeff_loss_weight", None)
    basis_numpy = getattr(model, "basis_bundle_numpy", None)
    if not callable(resolve_weight) or not callable(basis_numpy):
        raise ValueError("Cannot compare val_loss: model auxiliary-loss definition is unavailable")
    weight = float(resolve_weight(loss_cfg))
    if weight == 0.0:
        return {}
    basis = basis_numpy()
    _, multipliers, _ = _resolve_loss_target_multipliers(y_order=list(basis.basis_by_var), loss_cfg=loss_cfg)
    return {
        "coefficient_loss_weight": weight,
        "coefficient_target_multipliers": multipliers,
        "basis": {name: _array_definition(value) for name, value in basis.basis_by_var.items()},
        "mean": {name: _array_definition(value) for name, value in basis.mean_by_var.items()},
        "coefficient_std": {name: _array_definition(value) for name, value in basis.coeff_std_by_var.items()},
    }


def build_validation_comparison_conditions(
    *, context: Any, checkpoint_meta: dict[str, Any], history: Sequence[dict[str, Any]],
    split_name: str, model: Any = None,
) -> dict[str, Any]:
    """Describe the scale and cohort of a fitted lane's validation objective.

    These are comparison conditions, not a model/preprocessing identity. Input
    encodings, feature scalers, architectures and optimizers may differ freely.
    Target transforms and fitted target scalers matter because checkpoint
    selection is measured in the train-fitted target space.
    """
    objective = validation_selection_from_history(history)
    require_validation_objective(objective)
    selected = _selected_history_row(history)
    spatial = objective["validation_selection_metric"] == "selected_epoch_score"
    bundle = context.bundle
    layout_targets = list(bundle.schemas["output_layout"]["vars"])
    targets = checkpoint_targets(checkpoint_meta, layout_targets)
    split = bundle.split(split_name)
    val_ids = sorted(str(case_id) for case_id in split["val"])
    case_indices = {str(case["case_id"]): index for index, case in enumerate(context.dataset.cases)}
    indices = np.asarray([case_indices[case_id] for case_id in val_ids], dtype=np.int64)
    transforms = bundle.transform_bundle(split_name)
    train_cfg = dict(bundle.cfg.get("train", {}))
    resolved_train = dict(checkpoint_meta["resolved_train_config"])
    selection_cfg = dict(resolved_train.get("selection", {}))
    raw_loss = checkpoint_meta["loss_protocol_effective_config"]
    loss_cfg = json.loads(raw_loss) if isinstance(raw_loss, str) else dict(raw_loss)
    supervised = dict(loss_cfg.get("supervised", {}))
    mask_enabled = str(supervised.get("mask", "none")).lower() == "plasma_only"
    # The fit records raw supervision separately from model-input channels.
    # Some lanes can use a case-aligned mask even with supervised.mask=none.
    mask_enabled = mask_enabled or (
        "mask_plasma" in checkpoint_meta.get("case_supervision_channels", [])
        and bool(checkpoint_meta.get("case_supervision_pack_used", False))
    )
    geom_ctx = context.geom_provider.get()
    geometry = materialize_evaluation_spatial_geometry(
        context=context, geom_ctx=geom_ctx, eval_indices=indices,
        metric_mask_enabled=mask_enabled,
        boundary_distance_channels=objective_boundary_distance_channels(
            loss_cfg=loss_cfg, selection_cfg=selection_cfg if spatial else None,
        ),
    )
    active = geometry.mask_plasma > 0.5 if mask_enabled else np.ones_like(geometry.mask_plasma, dtype=bool)
    # Only validation truth belongs to selection. Avoid a second full dataset tensor.
    truth = np.asarray([
        [context.dataset.cases[i]["y"][name] for name in targets] for i in indices
    ], dtype=np.float32)
    grid_spec = bundle.task_spec.to_dict()["grid_spec"]
    conditions: dict[str, Any] = {
        "metric": objective["validation_selection_metric"],
        "direction": objective["validation_selection_mode"],
        "objective_version": objective["validation_selection_objective_version"],
        "validation_case_ids": val_ids,
        "targets": targets,
        "units": {name: bundle.task_spec.units[name] for name in targets},
        "grid": {key: value for key, value in grid_spec.items() if key != "coord_source"},
        "target_transforms": {name: transforms.target_transforms.get(name, {}) for name in targets},
        "target_scalers": {name: transforms.y_scalers[name].to_dict() for name in targets},
        "active_region": _array_definition(active),
        "validation_truth": _array_definition(np.where(active[:, None], truth, 0.0)),
    }
    boundary_weight = float(dict(supervised.get("spatial", {})).get("boundary_weight", 0.0))
    if spatial:
        spatial_cfg = resolve_spatial_selection_config(selection_cfg)
        conditions["spatial_selection"] = spatial_cfg
        weights = {name: float(selected.get(f"selection_effective_weight_{name}", float("nan"))) for name in targets}
        if any(not np.isfinite(value) for value in weights.values()):
            raise ValueError("Cannot compare spatial selection: selected history lacks finite effective target weights")
        conditions["effective_target_weights"] = weights
        boundary_weight = float(spatial_cfg["boundary_weight"])
    else:
        conditions["loss_protocol"] = {
            "name": checkpoint_meta["loss_protocol_effective"],
            "version": checkpoint_meta["loss_protocol_version"],
            "supervised": _supervised_definition(loss_cfg, targets),
        }
        # The coupled Torch lane averages per-batch losses. A sum, adaptive
        # uncertainty weight or unequal pixel-weight denominator can therefore
        # change val_loss when validation batching changes. Other lanes compose
        # the concatenated validation fields and have no such dependency.
        loss_definition = conditions["loss_protocol"]["supervised"]
        conditions["validation_batches"] = [val_ids]
        if get_model_spec(checkpoint_meta["model_type"]).family == "deeponet_plasma":
            physical = loss_definition["physical_weighting"]
            batch_sensitive = (
                loss_definition["normalization"] == "none"
                or loss_definition["weighting"] == "uncertainty"
                or loss_definition["derived_qoi"]["bohm_wafer_profile"]["enabled"]
                or (loss_definition["normalization"] == "pixel_mean" and (
                    len(set(np.sum(active, axis=(1, 2)).tolist())) > 1
                    or bool(physical["density_weighted_targets"])
                    or bool(physical["axisymmetric_volume"])
                ))
            )
            batch_size = int(resolved_train.get("batch_size_cases", 0))
            if batch_sensitive and 0 < batch_size < len(val_ids):
                ordered_ids = [str(value) for value in split["val"]]
                conditions["validation_batches"] = [
                    sorted(ordered_ids[start:start + batch_size]) for start in range(0, len(val_ids), batch_size)
                ]
        physics = build_physics_cfg(train_cfg.get("physics", {}), geom_ctx)
        physics = resolve_epoch_scaled_physics(
            physics, epoch=int(objective["validation_selected_epoch"]), curriculum_cfg=train_cfg.get("curriculum"),
        )
        weights = active_physics_weights(physics)
        if weights:
            symbols = resolve_physics_symbol_keys(
                targets, symbols=physics.get("symbols"), target_role_schema=bundle.schemas.get("target_role_schema"),
                required=("density", "temperature", "potential") if "boundary_operator" in weights else ("potential",),
                context="validation loss comparison",
            )
            conditions["physics"] = {"weights": weights, "symbols": symbols}
            if "poisson" in weights:
                conditions["physics"]["poisson_mask"] = _array_definition(physics["poisson_mask"])
            if "boundary" in weights:
                conditions["physics"].update({key: _array_definition(physics[key]) for key in ("bc_mask", "bc_value")})
            if "boundary_operator" in weights:
                bo = dict(physics["boundary_operator"])
                bo.pop("operator_handle", None)
                bo["mask_band"] = _array_definition(bo["mask_band"])
                sample_indices = resolve_sample_idx_source(
                    bo.pop("sample_idx_source"),
                    boundary_sensor_idx=np.asarray(bundle.schemas["deeponet_boundary_operator_index"].get("sensor_indices", [])),
                    boundary_query_idx=np.asarray(bundle.schemas["deeponet_boundary_operator_index"].get("query_indices", [])),
                    poisson_sensor_idx=np.asarray(bundle.schemas["deeponet_poisson_head_index"].get("sensor_indices", [])),
                    poisson_query_idx=np.asarray(bundle.schemas["deeponet_poisson_head_index"].get("query_indices", [])),
                )
                bo["sample_indices"] = None if sample_indices is None else _array_definition(sample_indices)
                target_path = bo.pop("supervised_targets_npz")
                if bo["mode"] == "supervised":
                    loaded = load_supervised_boundary_targets(
                        target_path, primary_qoi_key=bo["primary_qoi_key"], expected_grid_shape=context.dataset.shape,
                    )
                    bo["supervised_targets"] = {name: _array_definition(value) for name, value in (loaded or {}).items()}
                conditions["physics"]["boundary_operator"] = bo
        conditions["auxiliary"] = _coefficient_auxiliary_definition(model, loss_cfg)
        if model is None and float(selected.get("val_aux_loss", 0.0)) != 0.0:
            raise ValueError("Cannot compare val_loss with an auxiliary contribution without the fitted model")
    if boundary_weight > 0.0:
        conditions["boundary_distance"] = _array_definition(np.where(active, geometry.distance_any, 0.0))
    return conditions


def assert_validation_comparison_conditions(reference: dict[str, Any], current: dict[str, Any]) -> None:
    """Reject ranking values with different validation meanings or populations."""
    def difference(left: Any, right: Any, path: str) -> str | None:
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            for key in left:
                if key not in right:
                    continue
                changed = difference(left[key], right[key], f"{path}.{key}" if path else str(key))
                if changed is not None:
                    return changed
            missing = sorted(set(left) ^ set(right))
            if missing:
                return f"{path}.{missing[0]}" if path else str(missing[0])
            return None
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            if len(left) != len(right):
                return path
            for index, (a, b) in enumerate(zip(left, right)):
                changed = difference(a, b, f"{path}[{index}]")
                if changed is not None:
                    return changed
            return None
        if isinstance(left, (float, int)) and isinstance(right, (float, int)):
            return None if left == right else path
        return None if left == right else path

    changed = difference(reference, current, "")
    if changed is not None:
        raise ValueError(
            f"Validation comparison conditions differ at {changed or 'definition'}; "
            "sweep trials must use the same validation objective, targets, transforms, cases and region."
        )


__all__ = [
    "VALIDATION_VALUE_KEY", "require_validation_objective", "validation_selection_from_history",
    "build_validation_comparison_conditions", "assert_validation_comparison_conditions",
]
