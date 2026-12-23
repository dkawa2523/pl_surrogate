"""Shared model train/predict dispatch for workflow and benchmark paths."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from plasma_surrogate.models._config import checked_config

from plasma_surrogate.core.model_input_policy import (
    resolve_effective_adapter_mode,
)
from plasma_surrogate.core.model_specs import get_model_spec, normalize_model_name
from plasma_surrogate.core.target_roles import resolve_physics_symbol_keys
from plasma_surrogate.data.grid_fields import assemble_grid_targets
from plasma_surrogate.models.deeponet.pod_deeponet_torch import (
    fit_pod_basis_from_targets,
    fit_pod_descriptor_train_zscore,
    normalize_pod_deeponet_model_cfg,
)
from plasma_surrogate.models.factory import build_model_from_name
from plasma_surrogate.train.grid_training import run_grid_torch_train_predict
from plasma_surrogate.train.deeponet_stages import resolve_deeponet_stages
from plasma_surrogate.train.deeponet_contracts import (
    resolve_pod_descriptor_contract,
    validate_deeponet_mainline_contract,
)
from plasma_surrogate.train.deeponet_runtime import DeeponetRuntime, resolve_deeponet_runtime
from plasma_surrogate.train.loss_protocols import loss_protocol_metadata, resolve_loss_protocol
from plasma_surrogate.train.losses import validate_numpy_boundary_operator_gradient
from plasma_surrogate.train.model_artifacts import TrainDispatchResult
from plasma_surrogate.train.physics_terms import active_physics_weights
from plasma_surrogate.train.selection import resolve_mainline_selection_weights
from plasma_surrogate.train.spatial_supervision import (
    materialize_supervised_geometry,
    resolve_case_supervision_splits,
)
from plasma_surrogate.preprocessing.spatial_features import (
    apply_coord_feature_scaling,
    apply_distance_transform,
    build_case_spatial_features,
    build_coord_feature_rows,
    materialize_case_spatial_batch,
    resolve_coord_feature_channels,
    resolve_distance_transform_cfg,
    resolve_distance_transform_effective,
)
from plasma_surrogate.train.target_contracts import (
    resolve_allvars_target_family,
    validate_mainline_selection_contract,
    resolve_target_vars,
)
from plasma_surrogate.train.torch_trainer import TorchTrainer
from plasma_surrogate.train.trainer import Trainer


@dataclass
class TrainDispatchContext:
    run_cfg: dict[str, Any]
    prediction_config: dict[str, Any]
    model_name: str
    model_dir: Path
    seed: int
    cases: list[dict[str, Any]]
    h: int
    w: int
    y_vars: list[str]
    cond_scaled: np.ndarray
    tr: np.ndarray
    va: np.ndarray
    te: np.ndarray
    transforms: Any
    physics_cfg: dict[str, Any]
    geom_ctx: Any
    deeponet_index: dict[str, Any]
    deeponet_index_meta: dict[str, Any]
    deeponet_poisson_index: dict[str, Any]
    deeponet_poisson_meta: dict[str, Any]
    deeponet_boundary_index: dict[str, Any]
    deeponet_boundary_meta: dict[str, Any]
    evaluate_test: bool = True
    config_base_dir: Path | None = None
    loss_cfg: dict[str, Any] | None = None
    curriculum_cfg: dict[str, Any] | None = None
    supervised_mask: np.ndarray | None = None
    supervised_distance: np.ndarray | None = None
    coord_feature_pack: dict[str, Any] | None = None
    static_spatial_feature_pack: dict[str, Any] | None = None
    case_structure_feature_pack: dict[str, Any] | None = None
    coord_feature_scaler: dict[str, Any] | None = None
    coord_distance_transform_stats: dict[str, Any] | None = None
    structure_descriptor_pack: dict[str, Any] | None = None
    case_ids: list[str] | None = None
    input_mode_effective: str | None = None
    structure_adapter_mode_effective: str | None = None
    structure_descriptor_profile_effective: str | None = None
    options: dict = field(default_factory=dict)

    @property
    def n_cases(self) -> int:
        return len(self.cases)

    def _target_layout(self, names: list[str]) -> dict[str, Any]:
        return {"vars": names, "shape": [len(names), self.h, self.w], "order": "C"}

    def scaled_targets(self, indices: np.ndarray, names: list[str]) -> np.ndarray:
        """Apply fitted, case-independent transforms in the model's target order."""
        layout = self._target_layout(names)
        scaled = np.empty((len(indices), *layout["shape"]), dtype=np.float32)
        for row, index in enumerate(indices):
            fields = assemble_grid_targets([self.cases[index]], layout)[0]
            transformed = self.transforms.transform_field_dict(dict(zip(names, fields)))
            for channel, name in enumerate(names):
                scaled[row, channel] = transformed[name]
        return scaled

    def test_targets(self, names: list[str]) -> dict[str, np.ndarray]:
        physical = assemble_grid_targets([self.cases[i] for i in self.te], self._target_layout(names))
        return {name: physical[:, i:i + 1] for i, name in enumerate(names)}


def _prepare_training(ctx: TrainDispatchContext) -> tuple[TrainDispatchContext, dict[str, Any]]:
    train_cfg = ctx.run_cfg.get("train", {})
    input_mode_effective = str(ctx.input_mode_effective).strip().lower()
    structure_adapter_mode_effective = resolve_effective_adapter_mode(
        ctx.model_name, input_mode_effective, ctx.structure_adapter_mode_effective
    )
    raw_loss_cfg = ctx.loss_cfg if ctx.loss_cfg is not None else train_cfg.get("loss", {})
    role_schema = dict(dict(ctx.physics_cfg or {}).get("target_role_schema", {}) or {})
    loss_cfg = resolve_loss_protocol(copy.deepcopy(raw_loss_cfg or {}), target_role_schema=role_schema)
    if role_schema:
        loss_cfg["target_role_schema"] = role_schema
    supervised_mask = ctx.supervised_mask
    supervised_distance = ctx.supervised_distance
    if (
        str(dict(loss_cfg.get("supervised", {})).get("mask", "none")).strip().lower() == "plasma_only"
        and ctx.geom_ctx is not None
    ):
        if supervised_mask is None and getattr(ctx.geom_ctx, "mask_plasma", None) is not None:
            supervised_mask = np.asarray(ctx.geom_ctx.mask_plasma, dtype=np.float32)
        if supervised_distance is None and getattr(ctx.geom_ctx, "distance_any", None) is not None:
            supervised_distance = np.asarray(ctx.geom_ctx.distance_any, dtype=np.float32)
    extra_artifacts: dict[str, Any] = {
        "input_mode_effective": str(input_mode_effective),
        "structure_adapter_mode_effective": str(structure_adapter_mode_effective),
        **loss_protocol_metadata(loss_cfg),
    }
    return replace(
        ctx,
        input_mode_effective=input_mode_effective,
        structure_adapter_mode_effective=structure_adapter_mode_effective,
        loss_cfg=loss_cfg,
        supervised_mask=supervised_mask,
        supervised_distance=supervised_distance,
    ), extra_artifacts


def _reference_domain_limitation(ctx: TrainDispatchContext) -> str | None:
    if (ctx.case_structure_feature_pack or {}).get("case_varying_domain") is True:
        return "preprocessing.coord_features.case_varying_domain"
    static_pack = ctx.static_spatial_feature_pack or {}
    if ctx.geom_ctx is not None and "data" in static_pack:
        channels = list(static_pack.get("channels", ()))
        if "mask_plasma" in channels:
            mask = np.asarray(static_pack["data"][channels.index("mask_plasma")])
            if not np.array_equal(mask > 0.5, ctx.geom_ctx.mask_plasma > 0.5):
                return "the compact plasma mask differs from the reference geometry"
    return None


def run_model_train_predict(ctx: TrainDispatchContext) -> TrainDispatchResult:
    """Validate the selected lane's input and physics requirements before fitting."""
    spec = get_model_spec(ctx.model_name)
    ctx = replace(ctx, model_name=spec.name)
    model_train_cfg = ctx.options
    if model_train_cfg.get("physics"):
        raise ValueError(f"models.{ctx.model_name}.physics is unsupported; configure terms under train.physics")
    weights = active_physics_weights(ctx.physics_cfg)
    if (ctx.case_structure_feature_pack or {}).get("case_input_fields") and spec.training_lane != "grid_torch":
        raise ValueError(f"preprocessing.coord_features.case_input_fields requires a grid model; got {ctx.model_name!r}")
    phi_mode = str(ctx.prediction_config.get("phi_mode", "direct")).strip().lower()
    coupled_deeponet = (
        spec.training_lane == "deeponet_plasma"
        and str(model_train_cfg.get("operator_mode", "pde_coupled")).strip().lower() == "pde_coupled"
    )
    domain_limitation = _reference_domain_limitation(ctx)
    if domain_limitation:
        fixed_domain_terms = sorted({"poisson", "rho", "boundary", "boundary_operator"}.intersection(weights))
        if fixed_domain_terms:
            raise ValueError(
                f"train.physics.terms {fixed_domain_terms} require fixed-domain stencils or boundary data; "
                f"{domain_limitation}"
            )
        if phi_mode != "direct":
            raise ValueError(
                f"phi_mode={phi_mode!r} requires reference boundary data; {domain_limitation}"
            )
        if coupled_deeponet:
            raise ValueError(
                "models.deeponet_plasma.operator_mode=pde_coupled requires a reference-domain Poisson head; "
                f"{domain_limitation}"
            )
    if spec.training_lane == "pod_deeponet" and weights:
        raise ValueError(f"train.physics.terms {list(weights)} are unsupported for {ctx.model_name}")
    if spec.training_lane == "deeponet_plasma":
        unsupported = sorted({"boundary", "rho"}.intersection(weights))
        if unsupported:
            raise ValueError(f"train.physics.terms {unsupported} are unsupported for Torch DeepONet")
    elif "boundary_operator" in weights and ctx.physics_cfg.get("boundary_operator", {}).get("mode") == "supervised":
        raise ValueError("supervised boundary_operator loss requires the coupled Torch DeepONet trainer")
    elif "boundary_operator" in weights:
        bo_cfg = dict(ctx.physics_cfg.get("boundary_operator", {}) or {})
        validate_numpy_boundary_operator_gradient(
            mode=str(bo_cfg.get("mode", "proxy")),
            prior_coeffs=bo_cfg.get("prior_coeffs"),
            operator_handle=bo_cfg.get("operator_handle"),
        )

    geometry_terms = {"boundary", "boundary_operator"}
    if spec.training_lane == "deeponet_plasma":
        geometry_terms.add("poisson")
    if geometry_terms.intersection(weights):
        runtime_structure = dict(dict(ctx.run_cfg.get("runtime", {})).get("structure", {}) or {})
        geometry_varies = runtime_structure.get("provider_mode") == "parametric_parts" or _case_structure_pack_is_varying(
            ctx.case_structure_feature_pack,
            n_cases=ctx.n_cases,
            channels={"bc_dir_mask", "bc_dir_value", "mask_plasma", "distance_any", "eps", "wafer_mask"},
        )
        if geometry_varies:
            raise ValueError("train.physics uses fixed geometry for the requested terms; case geometry varies")
    if "boundary" in weights and spec.training_lane != "deeponet_plasma":
        physics_cfg = dict(ctx.physics_cfg)
        potential = resolve_physics_symbol_keys(
            ctx.y_vars,
            symbols=physics_cfg.get("symbols"),
            target_role_schema=physics_cfg.get("target_role_schema"),
            required=("potential",),
            context="train.physics.terms.boundary",
        )["potential"]
        value = physics_cfg["bc_value"]
        selected = np.asarray(physics_cfg["bc_mask"]) > 0.5
        # The target transform applies only relevant values, including in log-space.
        fill = np.asarray(value)[selected][0]
        fields = {potential: np.where(selected, value, fill)}
        physics_cfg["bc_value"] = ctx.transforms.transform_field_dict(fields)[potential]
        ctx = replace(ctx, physics_cfg=physics_cfg)
    ctx, artifacts = _prepare_training(ctx)
    result = _TRAINERS[spec.training_lane](ctx, artifacts)
    artifacts["test_evaluation"] = {
        "status": "completed" if ctx.evaluate_test else "not_requested",
        "reserved_case_count": len(ctx.te),
        "evaluated_case_count": len(ctx.te) if ctx.evaluate_test else 0,
        **({"reason": "Test prediction and metrics were explicitly deferred (evaluate_test=False)."} if not ctx.evaluate_test else {}),
    }
    result.extra_artifacts = artifacts
    return result


def _run_global_mlp_lane(ctx: TrainDispatchContext, artifacts: dict[str, Any]) -> TrainDispatchResult:
    train_cfg = ctx.run_cfg.get("train", {})
    cfg = checked_config(ctx.options, path=f"models.{ctx.model_name}", allowed={
        "epochs", "lr", "model_cfg", "batch_size_cases", "shuffle_cases", "grad_scale", "layer_lr_multiplier",
        "grad_clip", "output_head_refresh", "selection",
    })
    for key in ("model_cfg", "grad_scale", "layer_lr_multiplier", "grad_clip", "output_head_refresh", "selection"):
        cfg[key] = checked_config(cfg.get(key), path=f"models.{ctx.model_name}.{key}")
    checked_config(cfg.get("layer_lr_multiplier"), path=f"models.{ctx.model_name}.layer_lr_multiplier", allowed={"hidden", "output"})
    batch_size_cases = int(cfg.get("batch_size_cases", 0))
    shuffle_cases = bool(cfg.get("shuffle_cases", True))
    grad_scale_cfg = dict(cfg.get("grad_scale", {}))
    layer_lr_multiplier = dict(cfg.get("layer_lr_multiplier", {}))
    grad_clip_cfg = dict(cfg.get("grad_clip", {}))
    output_head_refresh_cfg = dict(cfg.get("output_head_refresh", {}))
    global_loss_cfg = copy.deepcopy(ctx.loss_cfg or {})
    sup = dict(global_loss_cfg.get("supervised", {}))
    global_loss_cfg["supervised"] = sup
    supervision_train, supervision_val = resolve_case_supervision_splits(
        ctx, artifacts,
        loss_cfg=global_loss_cfg,
        selection_cfg=dict(cfg.get("selection", {})),
    )
    model = build_model_from_name(
        model_name=ctx.model_name,
        input_dim=ctx.cond_scaled.shape[1],
        grid_shape=(ctx.h, ctx.w),
        model_cfg=dict(cfg.get("model_cfg", {})),
        seed=ctx.seed,
        out_channels=len(ctx.y_vars),
        output_keys=ctx.y_vars,
    )
    output_size = len(ctx.y_vars) * ctx.h * ctx.w
    out = Trainer(ctx.model_dir / "train").run_global(
        model,
        ctx.cond_scaled[ctx.tr],
        ctx.scaled_targets(ctx.tr, ctx.y_vars).reshape(len(ctx.tr), output_size),
        ctx.cond_scaled[ctx.va],
        ctx.scaled_targets(ctx.va, ctx.y_vars).reshape(len(ctx.va), output_size),
        epochs=int(cfg.get("epochs", train_cfg.get("epochs", 20))),
        lr=float(cfg.get("lr", train_cfg.get("lr", 1e-3))),
        physics_cfg=ctx.physics_cfg,
        loss_cfg=global_loss_cfg,
        curriculum_cfg=ctx.curriculum_cfg,
        supervised_mask=ctx.supervised_mask,
        supervised_distance=ctx.supervised_distance,
        batch_size_cases=batch_size_cases,
        shuffle_cases=shuffle_cases,
        seed=ctx.seed,
        grad_scale_cfg=grad_scale_cfg,
        layer_lr_multiplier=layer_lr_multiplier,
        grad_clip_cfg=grad_clip_cfg,
        output_head_refresh_cfg=output_head_refresh_cfg,
        selection_cfg=dict(cfg.get("selection", {})),
        supervision_train=supervision_train,
        supervision_val=supervision_val,
        cfg_prefix=f"models.{ctx.model_name}",
    )
    history = out.history
    steps_per_epoch = int(np.ceil(len(ctx.tr) / max(1, batch_size_cases))) if batch_size_cases > 0 else 1
    artifacts["effective_steps"] = int(max(steps_per_epoch, 1) * len(history))
    return TrainDispatchResult(
        model=model,
        history=history,
        pred_eval=ctx.transforms.inverse_field_dict(model.predict_fields(ctx.cond_scaled[ctx.te])) if ctx.evaluate_test else {},
        true_eval=ctx.test_targets(ctx.y_vars) if ctx.evaluate_test else {},
    )


def _case_structure_pack_is_varying(
    pack: dict[str, Any] | None,
    *,
    n_cases: int,
    channels: set[str] | None = None,
) -> bool:
    payload = dict(pack or {})
    if "data" not in payload:
        return False
    data = np.asarray(payload["data"])
    if data.ndim < 2:
        raise ValueError(
            "case_structure_feature_pack data must have a leading case dimension; "
            f"got shape={data.shape}"
        )
    if int(data.shape[0]) != int(n_cases):
        raise ValueError(
            "case_structure_feature_pack row count mismatch: "
            f"rows={int(data.shape[0])}, n_cases={int(n_cases)}"
        )
    if int(n_cases) < 2:
        return False
    if channels is not None and "channels" in payload:
        indices = [i for i, name in enumerate(np.asarray(payload["channels"]).reshape(-1)) if str(name) in channels]
        data = data[:, indices]
    first = np.asarray(data[0])
    return any(not np.array_equal(np.asarray(data[i]), first) for i in range(1, int(n_cases)))


def _resolve_pod_descriptor_splits(
    *,
    descriptor_input: np.ndarray,
    descriptor_pack: dict[str, Any] | None,
    case_structure_pack: dict[str, Any] | None,
    n_cases: int,
    tr: np.ndarray,
    va: np.ndarray,
    te: np.ndarray,
    case_ids: list[str] | None = None,
    case_specific_structure_declared: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    descriptors = np.asarray(descriptor_input, dtype=np.float32)
    split_indices = {
        "train": np.asarray(tr, dtype=np.int64).reshape(-1),
        "val": np.asarray(va, dtype=np.int64).reshape(-1),
        "test": np.asarray(te, dtype=np.int64).reshape(-1),
    }
    for split_name, indices in split_indices.items():
        if np.any(indices < 0) or np.any(indices >= int(n_cases)):
            raise ValueError(
                f"POD descriptor {split_name} indices are out of range for n_cases={int(n_cases)}"
            )

    if descriptors.ndim == 1:
        structure_varies = _case_structure_pack_is_varying(
            case_structure_pack,
            n_cases=int(n_cases),
        )
        if structure_varies or bool(case_specific_structure_declared):
            raise ValueError(
                "POD-DeepONet refuses to repeat one structure descriptor across case-specific geometry. "
                "Rerun preprocessing to create structure_descriptor_pack.vectors with aligned case_ids; "
                "exclude this model from structure-aware comparison until that artifact exists."
            )
        rows = np.repeat(descriptors.reshape(1, -1), int(n_cases), axis=0).astype(np.float32)
    elif descriptors.ndim == 2:
        rows = descriptors.astype(np.float32)
        if int(rows.shape[0]) != int(n_cases):
            raise ValueError(
                "case-specific POD descriptor row count mismatch: "
                f"rows={int(rows.shape[0])}, n_cases={int(n_cases)}"
            )
        descriptor_payload = dict(descriptor_pack or {})
        descriptor_case_ids = [
            str(v) for v in np.asarray(descriptor_payload.get("case_ids", [])).reshape(-1).tolist()
        ]
        if len(descriptor_case_ids) != int(n_cases):
            raise ValueError(
                "case-specific POD descriptor requires one case_id per descriptor row: "
                f"case_ids={len(descriptor_case_ids)}, rows={int(rows.shape[0])}"
            )
        if len(set(descriptor_case_ids)) != len(descriptor_case_ids):
            raise ValueError("case-specific POD descriptor case_ids must be unique")
        if case_ids is not None:
            runtime_case_ids = [str(v) for v in case_ids]
            if len(runtime_case_ids) != int(n_cases):
                raise ValueError(
                    "runtime case_ids length mismatch for POD descriptors: "
                    f"case_ids={len(runtime_case_ids)}, n_cases={int(n_cases)}"
                )
            if descriptor_case_ids != runtime_case_ids:
                raise ValueError("POD descriptor case_ids are not aligned with runtime dataset case_ids")
        structure_payload = dict(case_structure_pack or {})
        if "case_ids" in structure_payload:
            structure_case_ids = [
                str(v) for v in np.asarray(structure_payload["case_ids"]).reshape(-1).tolist()
            ]
            if descriptor_case_ids != structure_case_ids:
                raise ValueError(
                    "POD descriptor case_ids are not aligned with case_structure_feature_pack case_ids"
                )
    else:
        raise ValueError(
            "POD descriptor input must be a vector [D] or case matrix [N,D]; "
            f"got shape={descriptors.shape}"
        )
    if not np.all(np.isfinite(rows)):
        raise ValueError("POD descriptor rows must contain finite values")
    return tuple(rows[split_indices[name]].astype(np.float32) for name in ("train", "val", "test"))


def _validate_pod_descriptor_branch(
    *,
    normalized_model_cfg: dict[str, Any],
    desc_train: np.ndarray | None,
    condition_feature_dim: int,
    cfg_prefix: str,
) -> None:
    """Check the resolved descriptor slice against the actual training inputs."""

    descriptor_cfg = dict(dict(normalized_model_cfg["branch"])["descriptor"])
    descriptor_dim = int(descriptor_cfg["dim"])
    if desc_train is None:
        if descriptor_dim:
            raise ValueError(
                f"{cfg_prefix}.model_cfg.branch.descriptor requires an active structure descriptor input"
            )
        return
    descriptor_rows = np.asarray(desc_train)
    if descriptor_rows.ndim != 2 or int(descriptor_rows.shape[1]) != descriptor_dim:
        actual = (
            int(descriptor_rows.shape[1])
            if descriptor_rows.ndim == 2
            else f"shape={descriptor_rows.shape}"
        )
        raise ValueError(
            f"{cfg_prefix}.model_cfg.branch.descriptor.dim mismatch: "
            f"configured={descriptor_dim}, training_descriptor={actual}"
        )
    configured_condition_dim = descriptor_cfg.get("condition_dim")
    if (
        configured_condition_dim is not None
        and int(configured_condition_dim) != int(condition_feature_dim)
    ):
        raise ValueError(
            f"{cfg_prefix}.model_cfg.branch.descriptor.condition_dim mismatch: "
            f"configured={int(configured_condition_dim)}, "
            f"condition_features={int(condition_feature_dim)}"
        )


def _run_pod_deeponet_lane(ctx: TrainDispatchContext, artifacts: dict[str, Any]) -> TrainDispatchResult:
    train_cfg = ctx.run_cfg.get("train", {})
    cfg = checked_config(ctx.options, path=f"models.{ctx.model_name}",
        allowed={"epochs", "lr", "model_cfg", "target_family", "target_vars", "selection", "optimizer"})
    for key in ("model_cfg", "selection", "optimizer"):
        cfg[key] = checked_config(cfg.get(key), path=f"models.{ctx.model_name}.{key}")
    train_key = "models.deeponet_pod"
    resolve_allvars_target_family(
        cfg.get("target_family", "allvars"),
        cfg_key=f"{train_key}.target_family",
    )
    pod_target_vars = resolve_target_vars(
        cfg.get("target_vars"),
        available=ctx.y_vars,
        cfg_key=f"{train_key}.target_vars",
    )
    if pod_target_vars != ctx.y_vars:
        raise ValueError(f"{train_key}.target_vars must match output_layout.vars order: expected={ctx.y_vars}, got={pod_target_vars}")
    pod_descriptor_input, pod_descriptor_meta = resolve_pod_descriptor_contract(
        input_mode=ctx.input_mode_effective,
        adapter_mode=ctx.structure_adapter_mode_effective,
        descriptor_profile=ctx.structure_descriptor_profile_effective,
        descriptor_pack=ctx.structure_descriptor_pack,
    )
    artifacts.update(dict(pod_descriptor_meta))
    cond_train = np.asarray(ctx.cond_scaled[ctx.tr], dtype=np.float32)
    cond_val = np.asarray(ctx.cond_scaled[ctx.va], dtype=np.float32)
    cond_test = np.asarray(ctx.cond_scaled[ctx.te], dtype=np.float32)
    desc_train: np.ndarray | None = None
    if pod_descriptor_input is not None:
        dataset_cfg = dict(ctx.run_cfg.get("dataset", {}) or {})
        desc_train, desc_val, desc_test = _resolve_pod_descriptor_splits(
            descriptor_input=pod_descriptor_input,
            descriptor_pack=ctx.structure_descriptor_pack,
            case_structure_pack=ctx.case_structure_feature_pack,
            n_cases=ctx.n_cases,
            tr=ctx.tr,
            va=ctx.va,
            te=ctx.te,
            case_ids=ctx.case_ids,
            case_specific_structure_declared=bool(dataset_cfg.get("structure_npz_column")),
        )
        cond_train = np.concatenate([cond_train, desc_train], axis=1).astype(np.float32)
        cond_val = np.concatenate([cond_val, desc_val], axis=1).astype(np.float32)
        cond_test = np.concatenate([cond_test, desc_test], axis=1).astype(np.float32)
    pod_y_train = ctx.scaled_targets(ctx.tr, pod_target_vars)
    pod_selection_cfg = dict(cfg.get("selection", {}))
    pod_selection_cfg["weights"] = validate_mainline_selection_contract(
        selection_cfg=pod_selection_cfg,
        target_vars=pod_target_vars,
        cfg_prefix=train_key,
    )
    supervision_train, supervision_val = resolve_case_supervision_splits(
        ctx, artifacts,
        loss_cfg=ctx.loss_cfg,
        selection_cfg=pod_selection_cfg,
    )
    pod_model_cfg_raw = copy.deepcopy(dict(cfg.get("model_cfg", {})))
    descriptor_cfg = pod_model_cfg_raw.setdefault("branch", {}).setdefault("descriptor", {})
    descriptor_cfg.setdefault("dim", 0 if desc_train is None else int(desc_train.shape[1]))
    descriptor_cfg.setdefault("condition_dim", int(ctx.cond_scaled.shape[1]))
    pod_model_cfg = normalize_pod_deeponet_model_cfg(pod_model_cfg_raw)
    descriptor_cfg_effective = dict(dict(pod_model_cfg["branch"])["descriptor"])
    _validate_pod_descriptor_branch(
        normalized_model_cfg=pod_model_cfg,
        desc_train=desc_train,
        condition_feature_dim=int(ctx.cond_scaled.shape[1]),
        cfg_prefix=train_key,
    )
    basis_cfg_effective = pod_model_cfg["basis"]
    basis_geometry = materialize_supervised_geometry(
        supervision_train,
        np.arange(int(len(ctx.tr)), dtype=np.int64),
        mask=ctx.supervised_mask,
        distance_any=ctx.supervised_distance,
    )
    pod_basis_bundle = fit_pod_basis_from_targets(
        pod_y_train,
        output_keys=list(pod_target_vars),
        requested_rank=int(basis_cfg_effective["rank"]),
        center=bool(basis_cfg_effective["center"]),
        per_var=bool(basis_cfg_effective["per_var"]),
        active_mask=basis_geometry["mask"],
        energy_threshold=basis_cfg_effective.get("energy_threshold"),
        min_rank=int(basis_cfg_effective.get("min_rank", 1)),
        coeff_std_floor_rel=float(basis_cfg_effective.get("coeff_std_floor_rel", 0.0)),
    )
    pod_descriptor_normalization_stats = None
    if str(descriptor_cfg_effective["normalization"]) == "train_zscore":
        if desc_train is None:
            raise ValueError(
                f"{train_key}.model_cfg.branch.descriptor.normalization=train_zscore "
                "requires an active structure descriptor input"
            )
        # Deliberately fit on desc_train only.  Validation and test descriptors
        # are transformed by the persisted training statistics inside the model.
        pod_descriptor_normalization_stats = fit_pod_descriptor_train_zscore(desc_train)
    model = build_model_from_name(
        model_name=ctx.model_name,
        input_dim=int(cond_train.shape[1]),
        grid_shape=(ctx.h, ctx.w),
        model_cfg=pod_model_cfg,
        seed=ctx.seed,
        out_channels=len(pod_target_vars),
        output_keys=pod_target_vars,
        pod_basis_bundle=pod_basis_bundle,
        pod_descriptor_normalization_stats=pod_descriptor_normalization_stats,
    )
    pod_optimizer_cfg = dict(cfg.get("optimizer", {}))
    grid_like_cfg = dict(train_cfg.get("unet_like", {}))
    batch_size_cases = int(grid_like_cfg.get("batch_size_cases", 0))
    shuffle_cases = bool(grid_like_cfg.get("shuffle_cases", True))
    out = Trainer(ctx.model_dir / "train").run_unet(
        model,
        cond_train,
        pod_y_train,
        cond_val,
        ctx.scaled_targets(ctx.va, pod_target_vars),
        epochs=int(cfg.get("epochs", train_cfg.get("epochs", 20))),
        lr=float(cfg.get("lr", train_cfg.get("lr", 1e-3))),
        physics_cfg=ctx.physics_cfg,
        loss_cfg=copy.deepcopy(ctx.loss_cfg or {}),
        curriculum_cfg=ctx.curriculum_cfg,
        supervised_mask=ctx.supervised_mask,
        supervised_distance=ctx.supervised_distance,
        optimizer_contract=train_cfg.get("optimizer_contract", {}),
        unet_optimizer_cfg=pod_optimizer_cfg,
        batch_size_cases=batch_size_cases,
        shuffle_cases=shuffle_cases,
        seed=ctx.seed,
        selection_cfg=pod_selection_cfg,
        supervision_train=supervision_train,
        supervision_val=supervision_val,
    )
    del pod_y_train
    history = out.history
    steps_per_epoch = int(np.ceil(len(ctx.tr) / max(1, batch_size_cases))) if batch_size_cases > 0 else 1
    artifacts["effective_steps"] = int(max(steps_per_epoch, 1) * len(history))
    if not ctx.evaluate_test:
        return TrainDispatchResult(model=model, history=history, pred_eval={}, true_eval={})
    pred_features = model.predict_fields(cond_test)
    return TrainDispatchResult(
        model=model,
        history=history,
        pred_eval=ctx.transforms.inverse_field_dict(
            {name: np.asarray(pred_features[name], dtype=np.float32) for name in pod_target_vars}
        ),
        true_eval=ctx.test_targets(pod_target_vars),
    )


def _run_deeponet_plasma_lane(ctx: TrainDispatchContext, artifacts: dict[str, Any]) -> TrainDispatchResult:
    train_cfg = ctx.run_cfg.get("train", {})
    cfg = checked_config(ctx.options, path="models.deeponet_plasma", allowed={
        "epochs", "lr", "model_cfg", "target_family", "target_vars", "input_features", "selection", "optimizer",
        "batch_size_cases", "shuffle_cases", "strict_mainline", "operator_mode", "stage1", "stage2",
    })
    for key in ("model_cfg", "input_features", "selection", "optimizer", "stage1", "stage2"):
        if key in cfg:
            cfg[key] = checked_config(cfg[key], path=f"models.deeponet_plasma.{key}")
    train_key = "models.deeponet_plasma"
    deeponet_target_family = resolve_allvars_target_family(
        cfg.get("target_family", "allvars"),
        cfg_key=f"{train_key}.target_family",
    )
    deeponet_target_vars = resolve_target_vars(
        cfg.get("target_vars"), available=ctx.y_vars, cfg_key=f"{train_key}.target_vars",
    )
    input_features_cfg = checked_config(cfg.get("input_features"), path="models.deeponet_plasma.input_features",
        allowed={"mode", "features", "distance_transform"})
    deeponet_input_mode = str(input_features_cfg.get("mode", "geom_feature_pack")).strip().lower()
    if deeponet_input_mode != "geom_feature_pack":
        raise ValueError(f"{train_key}.input_features.mode must be geom_feature_pack")
    deeponet_feature_channels = resolve_coord_feature_channels(input_features_cfg.get("features"))
    deeponet_selection_cfg = dict(cfg.get("selection", {}))
    deeponet_optimizer_cfg = dict(cfg.get("optimizer", {}))
    deeponet_batch_size_cases = int(cfg.get("batch_size_cases", 0))
    deeponet_shuffle_cases = bool(cfg.get("shuffle_cases", True))
    strict_mainline = bool(cfg.get("strict_mainline", False))
    if strict_mainline:
        validate_deeponet_mainline_contract(
            deeponet_cfg=cfg,
            selection_cfg=deeponet_selection_cfg,
            loss_cfg=dict(ctx.loss_cfg or {}),
            y_vars=ctx.y_vars,
            target_family=deeponet_target_family,
            target_vars=deeponet_target_vars,
            input_features_mode=deeponet_input_mode,
            input_feature_channels=deeponet_feature_channels,
        )
        if active_physics_weights(ctx.physics_cfg):
            raise ValueError("train.physics.enabled must be false for deeponet mainline plain operator")
    deeponet_selection_cfg["weights"] = resolve_mainline_selection_weights(
        selection_cfg=deeponet_selection_cfg,
        target_vars=deeponet_target_vars,
        cfg_prefix=train_key,
    )
    operator_mode = str(cfg.get("operator_mode", "pde_coupled")).strip().lower()
    runtime = resolve_deeponet_runtime(
        ctx,
        cfg,
        output_keys=deeponet_target_vars,
        sensor_feature_names=deeponet_feature_channels,
        operator_mode=operator_mode,
    )
    model = runtime.model
    distance_transform_cfg = resolve_distance_transform_cfg(
        dict(input_features_cfg.get("distance_transform") or {})
    )
    distance_transform_cfg_effective, _ = resolve_distance_transform_effective(
        distance_transform_cfg,
        stats=ctx.coord_distance_transform_stats,
    )
    _, deeponet_distance_transform_effective = apply_distance_transform(
        np.zeros((1, len(deeponet_feature_channels)), dtype=np.float32),
        channels=deeponet_feature_channels,
        cfg=distance_transform_cfg_effective,
    )
    case_spatial_source, source = build_case_spatial_features(
        channels=deeponet_feature_channels,
        h=ctx.h,
        w=ctx.w,
        static_pack=ctx.static_spatial_feature_pack,
        case_pack=ctx.case_structure_feature_pack,
        distance_transform_cfg=distance_transform_cfg_effective,
        coord_feature_scaler_artifact=ctx.coord_feature_scaler,
        expected_case_ids=ctx.case_ids,
    )
    spatial_train = case_spatial_source.subset(ctx.tr) if case_spatial_source is not None else None
    spatial_val = case_spatial_source.subset(ctx.va) if case_spatial_source is not None else None
    spatial_test = case_spatial_source.subset(ctx.te) if case_spatial_source is not None else None
    if case_spatial_source is not None:
        artifacts["case_spatial_pack_used"] = True
        artifacts["case_spatial_pack_storage"] = str(source)
        artifacts["case_spatial_feature_channels"] = list(deeponet_feature_channels)
        artifacts["case_spatial_feature_shape"] = [int(v) for v in case_spatial_source.shape]
    else:
        rows, source = build_coord_feature_rows(
            channels=deeponet_feature_channels,
            pack=ctx.coord_feature_pack,
            geom_ctx=ctx.geom_ctx,
            h=ctx.h,
            w=ctx.w,
        )
        if source != "preprocess_pack":
            raise ValueError(
                "deeponet input-feature contract requires preprocessing coord_feature_pack; "
                f"effective_source={source}"
            )
        rows, deeponet_distance_transform_effective = apply_distance_transform(
            rows.astype(np.float32),
            channels=deeponet_feature_channels,
            cfg=distance_transform_cfg_effective,
        )
        rows, _, _ = apply_coord_feature_scaling(
            rows.astype(np.float32),
            channels=deeponet_feature_channels,
            coord_feature_scaler_artifact=ctx.coord_feature_scaler,
            distance_transform_cfg=deeponet_distance_transform_effective,
        )
        if hasattr(model, "set_static_spatial_features"):
            model.set_static_spatial_features(rows.astype(np.float32), channels=list(deeponet_feature_channels))
    ttrainer = TorchTrainer(ctx.model_dir / "train")
    stages = resolve_deeponet_stages(
        cfg,
        default_epochs=int(cfg.get("epochs", train_cfg.get("epochs", 2))),
        default_lr=float(cfg.get("lr", train_cfg.get("lr", 1e-3))),
    )
    supervision_train, supervision_val = resolve_case_supervision_splits(
        ctx, artifacts,
        loss_cfg=ctx.loss_cfg,
        selection_cfg=deeponet_selection_cfg,
    )
    out_t = ttrainer.run_deeponet(
        model=model,
        cond_train=ctx.cond_scaled[ctx.tr],
        y_train=ctx.scaled_targets(ctx.tr, deeponet_target_vars),
        cond_val=ctx.cond_scaled[ctx.va],
        y_val=ctx.scaled_targets(ctx.va, deeponet_target_vars),
        geom_ctx=ctx.geom_ctx,
        y_vars=deeponet_target_vars,
        stages=stages,
        physics_cfg=runtime.physics_cfg,
        supervised_targets=runtime.supervised_targets,
        loss_cfg=ctx.loss_cfg,
        curriculum_cfg=ctx.curriculum_cfg,
        supervised_mask=ctx.supervised_mask,
        supervised_distance=ctx.supervised_distance,
        optimizer_contract={**dict(train_cfg.get("optimizer_contract", {})), "deeponet_optimizer": dict(deeponet_optimizer_cfg)},
        selection_cfg=deeponet_selection_cfg,
        batch_size_cases=deeponet_batch_size_cases,
        shuffle_cases=deeponet_shuffle_cases,
        seed=ctx.seed,
        spatial_train=spatial_train,
        spatial_val=spatial_val,
        supervision_train=supervision_train,
        supervision_val=supervision_val,
    )
    history = out_t.history
    steps_per_epoch = (
        int(np.ceil(len(ctx.tr) / max(1, deeponet_batch_size_cases))) if deeponet_batch_size_cases > 0 else 1
    )
    artifacts["effective_steps"] = int(max(steps_per_epoch, 1) * len(history))
    artifacts["supervised_targets_enabled"] = bool(runtime.supervised_targets is not None)
    if not ctx.evaluate_test:
        return TrainDispatchResult(model=model, history=history, pred_eval={}, true_eval={})
    test_batch_size = (
        len(ctx.te)
        if deeponet_batch_size_cases <= 0
        else min(max(1, deeponet_batch_size_cases), len(ctx.te))
    )
    pred_chunks: list[dict[str, np.ndarray]] = []
    for start in range(0, len(ctx.te), test_batch_size):
        stop = min(start + test_batch_size, len(ctx.te))
        spatial_batch = materialize_case_spatial_batch(
            spatial_test,
            np.arange(start, stop, dtype=np.int64),
        )
        chunk = model.predict_fields(
            ctx.cond_scaled[ctx.te[start:stop]],
            geom_ctx=ctx.geom_ctx,
            spatial_features=spatial_batch,
        )
        pred_chunks.append({str(k): np.asarray(v, dtype=np.float32) for k, v in chunk.items()})
    pred_eval = ctx.transforms.inverse_field_dict({
        name: np.concatenate([chunk[name] for chunk in pred_chunks], axis=0)
        for name in deeponet_target_vars
    })
    if "rho_eff" not in deeponet_target_vars and any("rho_eff" in chunk for chunk in pred_chunks):
        pred_eval["rho_eff"] = np.concatenate([chunk["rho_eff"] for chunk in pred_chunks], axis=0)
    return TrainDispatchResult(
        model=model,
        history=history,
        pred_eval=pred_eval,
        true_eval=ctx.test_targets(deeponet_target_vars),
    )


_TRAINERS = {
    "global_mlp": _run_global_mlp_lane,
    "pod_deeponet": _run_pod_deeponet_lane,
    "grid_torch": run_grid_torch_train_predict,
    "deeponet_plasma": _run_deeponet_plasma_lane,
}


__all__ = [
    "DeeponetRuntime",
    "TrainDispatchContext",
    "TrainDispatchResult",
    "normalize_model_name",
    "resolve_deeponet_runtime",
    "run_model_train_predict",
]
