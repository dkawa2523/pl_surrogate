"""Benchmark runner for mainline model comparison."""

from __future__ import annotations

import copy
import gc
import itertools
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml
import numpy as np

from plasma_surrogate.pipeline.runtime_context import (
    RuntimeContext, model_names, prepare_data, read_data,
)
from plasma_surrogate.features.geometry_feature_store import hash_json
from plasma_surrogate.benchmark.eval_diagnostics import (
    resolve_eval_diagnostics_cfg,
    write_eval_diagnostics,
)
from plasma_surrogate.benchmark.manifest import collect_source_provenance, save_manifest
from plasma_surrogate.benchmark.metric_tables import write_leaderboard
from plasma_surrogate.benchmark.planning import evaluation_plan
from plasma_surrogate.benchmark.saved_evaluation import evaluate_fitted_checkpoint
from plasma_surrogate.core.artifact_store import ArtifactStore
from plasma_surrogate.core.config import read_config
from plasma_surrogate.core.contracts import EvaluationProtocol
from plasma_surrogate.core.input_modes import build_input_mode_effective_metadata, attach_runtime_schema_hashes, checked_runtime_metadata
from plasma_surrogate.core.physics_contract import build_physics_cfg
from plasma_surrogate.core.target_roles import inference_symbols, optional_physics_target
from plasma_surrogate.eval.case_pairs import evaluate_case_pairs, validate_case_pairs
from plasma_surrogate.eval.core_metrics import build_benchmark_eval_row
from plasma_surrogate.eval.quality_score import resolve_quality_score_protocol
from plasma_surrogate.infer.loading import INFERENCE_OPTIONS, predictor_from_bundle
from plasma_surrogate.infer.cases import run_optimization
from plasma_surrogate.models.checkpoint import read_checkpoint_metadata
from plasma_surrogate.benchmark.tuning_selection import (
    VALIDATION_VALUE_KEY,
    require_validation_objective,
    validation_selection_from_history,
)
from plasma_surrogate.train.loss_protocols import loss_protocol_metadata, resolve_loss_protocol
from plasma_surrogate.train.execution import train_split
from plasma_surrogate.train.model_dispatch import TrainDispatchResult
from plasma_surrogate.viz.runner import VizRunner


@dataclass
class BenchmarkResult:
    leaderboard: list[dict[str, Any]]
    leaderboard_path: Path
    active_splits: dict[str, dict[str, list[str]]]
    lock_hash: str

    @property
    def invalid_models(self) -> list[dict[str, Any]]:
        invalid = []
        for row in self.leaderboard:
            reliable = bool(row.get("primary_metric_reliable", False))
            if row.get("target_metrics_valid") and reliable and not row.get("probe_failed"):
                continue
            invalid.append({
                "model_id": row["model_id"],
                "invalid_targets": row.get("target_metrics_invalid_vars", ""),
                "primary_metric_reliable": reliable,
                "probe_failed": bool(row.get("probe_failed")),
            })
        return invalid

    @property
    def status(self) -> str:
        return "succeeded" if self.leaderboard and not self.invalid_models else "invalid"


@dataclass
class SweepResult:
    summary_path: Path
    best_trial: dict[str, Any]
    locked_config_path: Path
    locked_leaderboard_path: Path
    status: str


@dataclass(frozen=True)
class SingleSplitResult:
    row: dict[str, Any]
    effective_steps: int


@dataclass
class _PreparedBenchmark:
    context: RuntimeContext
    plan: EvaluationProtocol
    active_splits: dict[str, dict[str, list[str]]]
    metric_region: str
    quality_score_cfg: dict[str, Any]
    case_pairs: list[tuple[str, str]] | None
    provenance: dict[str, Any]
    resolved: dict[str, Any]
    lock_hash: str


@dataclass
class _FittedLane:
    model_dir: Path
    checkpoint_meta: dict[str, Any]
    history: list[dict[str, Any]]
    extra_artifacts: dict[str, Any]
    comparison_conditions: dict[str, Any]


@dataclass
class _FittedBenchmark:
    prepared: _PreparedBenchmark
    lanes: dict[tuple[str, str], _FittedLane]
    rows: list[dict[str, Any]]


_SPLIT_SEED_OFFSET = {"random": 0, "interp": 1, "extrap": 2, "structure_holdout": 3}


def _release_torch_cuda_cache() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _inject_input_mode_metadata_into_row(
    *,
    row: dict[str, Any],
    input_mode_meta: dict[str, Any],
    case_spatial_pack_used: bool = False,
) -> None:
    row.update(checked_runtime_metadata(input_mode_meta))
    if row["input_mode_effective"] == "table_only":
        structure_kind = "none"
    elif row["geometry_provider_mode_effective"] == "parametric_parts" or bool(case_spatial_pack_used):
        structure_kind = "case_varying_geometry"
    else:
        structure_kind = "static_grid_features"
    row["structure_input_kind_effective"] = structure_kind
    row["has_case_varying_structure_inputs_effective"] = bool(structure_kind == "case_varying_geometry")


def _weighted_pair(values: dict[str, Any], weights: dict[str, float]) -> float:
    """Both declared splits must be measured, even when one has zero weight."""
    try:
        pair = {name: float(values[name]) for name in weights}
    except (KeyError, TypeError, ValueError):
        return float("nan")
    if not all(np.isfinite(value) for value in pair.values()):
        return float("nan")
    return sum(pair[name] * weight for name, weight in weights.items()) / sum(weights.values())


def _primary_metric_value(row: dict[str, Any], *, primary_metric: str, model_name: str) -> float:
    if primary_metric not in row:
        raise ValueError(
            f"benchmark.eval.primary_metric={primary_metric!r} is not available for model {model_name!r}; "
            "choose a metric reported for the configured targets and evaluation region"
        )
    try:
        return float(row[primary_metric])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"benchmark.eval.primary_metric={primary_metric!r} for model {model_name!r} must be numeric; "
            f"got {row[primary_metric]!r}"
        ) from exc


def _target_metric_validity(row: dict[str, Any], *, target_vars: list[str]) -> tuple[bool, list[str]]:
    invalid: list[str] = []
    diagnostics = row.get("_diagnostics")
    diag_row = diagnostics if isinstance(diagnostics, dict) else {}
    for var_name in [str(v) for v in target_vars]:
        rmse_full_key = f"test_rmse_{var_name}"
        use_plasma = row.get("evaluation_region") != "all_domain" and f"{rmse_full_key}_plasma" in row
        rmse_key = f"{rmse_full_key}_plasma" if use_plasma else rmse_full_key
        if rmse_key not in row:
            invalid.append(f"{var_name}:missing")
            continue
        try:
            rmse_val = float(row[rmse_key])
        except (TypeError, ValueError):
            invalid.append(str(var_name))
            continue
        nonfinite_count = float(diag_row.get(f"test_nonfinite_count_{var_name}_plasma", 0.0) or 0.0)
        if nonfinite_count > 0.0 or not np.isfinite(rmse_val):
            invalid.append(str(var_name))
    return len(invalid) == 0, invalid


def _attach_primary_metric_status(
    row: dict[str, Any],
    *,
    primary_metric: str,
    model_name: str,
    target_vars: list[str],
) -> None:
    row["primary_metric_value"] = _primary_metric_value(row, primary_metric=primary_metric, model_name=model_name)
    row["primary_metric"] = primary_metric
    target_valid, invalid_vars = _target_metric_validity(row, target_vars=target_vars)
    row["target_metrics_valid"] = bool(target_valid and bool(row.get("target_metrics_valid", True)))
    diagnostics = row.get("_diagnostics")
    diag_invalid = str(diagnostics.get("target_metrics_invalid_vars", "")) if isinstance(diagnostics, dict) else ""
    row["target_metrics_invalid_vars"] = "|".join(
        sorted(
            set(
                [
                    *invalid_vars,
                    *str(row.get("target_metrics_invalid_vars", "")).split("|"),
                    *diag_invalid.split("|"),
                ]
            )
            - {""}
        )
    )
    row["primary_metric_reliable"] = bool(
        np.isfinite(float(row["primary_metric_value"])) and row["target_metrics_valid"]
    )


def _run_probe(
    inference: dict[str, Any], *, context: RuntimeContext, dispatch: TrainDispatchResult,
    model_dir: Path, seed: int, te_idx: np.ndarray, viz: VizRunner,
) -> dict[str, Any]:
    """Optional single, batch and optimization requests on the fitted model."""
    optimize = inference.get("optimize", {})
    if not isinstance(optimize, dict):
        raise ValueError("benchmark.inference.optimize must be a mapping")

    def skipped(reason: str) -> dict[str, Any]:
        return {
            "single_qoi": {}, "single_diagnostics": {}, "batch_count": 0, "probe_skip_reason": reason,
            "optimize": {
                "status": "skipped", "skip_reason": reason, "feasible": False,
                "objective_value": None, "search_value": None, "constraint_violation_total": None,
                "objective_mode": (optimize.get("objective") or {}).get("mode", "weighted_sum"),
                "violated_constraints": [],
            },
        }

    if not inference.get("benchmark_probe", {}).get("enabled", False):
        return skipped("benchmark_probe_disabled")
    bundle = replace(context.bundle, model=dispatch.model)
    potential = optional_physics_target(
        "potential", sorted(dispatch.true_eval.keys() & dispatch.pred_eval.keys()),
        target_role_schema=bundle.schemas.get("target_role_schema"),
        symbols=inference_symbols(inference.get("ood") or {}),
    )
    if potential is None:
        return skipped("missing_potential_target")
    engine = predictor_from_bundle(
        bundle=bundle, dataset_root=context.dataset.geometry_root,
        inference_cfg={k: v for k, v in inference.items() if k in INFERENCE_OPTIONS},
        feature_store=context.feature_store, output_dir=model_dir / "inference",
        checkpoint_meta=dispatch.checkpoint_meta,
    )
    if engine.requires_case_structure:
        return skipped("benchmark_probe_optimization_unavailable_for_case_structure")

    true, pred = dispatch.true_eval[potential], dispatch.pred_eval[potential]
    mask = dispatch.evaluation_geometry.metric_mask
    viz.plot_parity(true.reshape(-1), pred.reshape(-1), rel_path="plots/parity_potential.png")
    viz.plot_field_triplet(
        true[0, 0], pred[0, 0], rel_path="plots/potential_triplet.png",
        mask=None if mask is None else mask[0],
    )
    axis = inference.get("axis", {"mode": context.axis_mode, "value": 0.0})
    geometry = {"geom_id": "default"}
    conditions = [dict(context.dataset.cases[idx]["cond"]) for idx in te_idx[:3]]
    single = engine.predict(conditions[0], geom=geometry, axis=axis, save_outputs=True)
    for cond in conditions[1:]:
        engine.predict(cond, geom=geometry, axis=axis)
    if not isinstance(optimize.get("enabled", True), bool):
        raise ValueError("benchmark.inference.optimize.enabled must be boolean")
    if optimize.get("enabled", True):
        best = run_optimization(engine, {"axis": axis, **optimize}, default_trials=8, default_seed=seed)
        summary = {key: best[key] for key in (
            "status", "objective_value", "search_value", "feasible", "objective_mode",
            "violated_constraints", "constraint_violation_total",
        )}
        summary["skip_reason"] = None
    else:
        summary = skipped("optimization_disabled")["optimize"]
    return {
        "single_qoi": single.qoi, "single_diagnostics": single.diagnostics,
        "probe_skip_reason": None, "batch_count": len(conditions), "optimize": summary,
    }


class BenchmarkRunner:
    def __init__(self, cfg: dict[str, Any]):
        self.benchmark_cfg = cfg
        self.names = model_names(cfg)
        inference = self.benchmark_cfg.get("inference", {})
        if not isinstance(inference, dict):
            raise ValueError("benchmark.inference must be a mapping")
        unknown = sorted(set(inference) - INFERENCE_OPTIONS - {"benchmark_probe", "optimize", "axis"})
        if unknown:
            raise ValueError(f"benchmark.inference has unsupported settings: {unknown}")
        probe = inference.get("benchmark_probe", {})
        if not isinstance(probe, dict) or set(probe) - {"enabled"} or not isinstance(probe.get("enabled", False), bool):
            raise ValueError("benchmark.inference.benchmark_probe accepts only enabled (boolean)")
        self.output_root = Path(cfg["run_dir"])
        self.store = ArtifactStore(self.output_root)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BenchmarkRunner":
        return cls(read_config(path))

    def _prepare(self, context: RuntimeContext | None = None) -> _PreparedBenchmark:
        self.output_root.mkdir(parents=True, exist_ok=True)

        eval_cfg = dict(self.benchmark_cfg.get("eval", {}))
        eval_mask_mode = str(eval_cfg.get("mask_metrics", "none")).strip().lower()
        if eval_mask_mode not in {"none", "plasma_only"}:
            raise ValueError("benchmark.eval.mask_metrics must be one of: none, plasma_only")
        if not isinstance(eval_cfg.get("save_test_predictions", False), bool):
            raise ValueError("benchmark.eval.save_test_predictions must be a boolean")

        context = context or read_data(self.benchmark_cfg)
        bundle = prepare_data(context, reuse=True)
        plan = evaluation_plan(self.benchmark_cfg, bundle.schemas["output_layout"]["vars"])
        structure_holdout_meta = dict(bundle.schemas.get("structure_holdout_meta", {}) or {})
        if "structure_holdout" in plan.split_names and not bool(
            structure_holdout_meta.get("group_disjoint", False)
        ):
            reason = str(structure_holdout_meta.get("fallback_reason", "missing_structure_metadata"))
            raise ValueError(
                "Evaluation requested primary_split=structure_holdout, but preprocessing did not create "
                f"a disjoint structure-group holdout (reason={reason}). Configure split.structure_holdout."
            )
        active_splits = {name: bundle.split(name) for name in plan.split_names}
        case_pairs = None
        if "case_pairs" in eval_cfg:
            if plan.mode == "dual_axis":
                raise ValueError("benchmark.eval.case_pairs requires a single test partition; use single or primary_axis")
            case_pairs = validate_case_pairs(
                eval_cfg["case_pairs"], active_splits[plan.split_names[0]]["test"], config_key="benchmark.eval.case_pairs",
            )

        train_cfg = dict(self.benchmark_cfg.get("train", {}))
        resolved = attach_runtime_schema_hashes(
            build_input_mode_effective_metadata(context.cfg), schema_hashes=bundle.verified_schema_hashes(),
        )
        hashes = {split: bundle.preprocessing_hash(split) for split in plan.split_names}
        lock_hash = hash_json(hashes)
        resolved["artifact_hashes"] = {"preprocessing": hashes, "lock_hash": lock_hash}
        resolved["split"] = context.cfg.get("preprocessing", {}).get("split", {})
        resolved["evaluation_protocol"] = plan.as_dict()
        loss_cfg = resolve_loss_protocol(
            dict(train_cfg.get("loss", {})),
            target_role_schema=bundle.schemas.get("target_role_schema", {}),
        )
        resolved.update(loss_protocol_metadata(loss_cfg))
        quality = resolve_quality_score_protocol(dict(eval_cfg.get("quality_score", {})))
        physics_cfg = build_physics_cfg(
            raw_cfg=train_cfg.get("physics", {}),
            geom_ctx=context.geom_provider.get(),
            default_enabled=False,
            default_primary_qoi_key=self.benchmark_cfg.get("boundary_operator", {}).get("primary_qoi_key", "Gamma_i"),
        )
        resolved["physics_resolved_terms"] = list(physics_cfg.get("resolved_terms", []))
        diagnostics = resolve_eval_diagnostics_cfg(eval_cfg)
        resolved["diagnostics_effective"] = diagnostics
        resolved["spatial_error_audit_effective"] = bool(diagnostics["spatial"].get("enabled", False))
        resolved["spatial_error_boundary_type_breakdown_effective"] = bool(
            diagnostics["spatial"].get("boundary_type_breakdown", False)
        )
        resolved["spatial_error_region_bands_effective"] = plan.region_bands
        provenance = collect_source_provenance()
        return _PreparedBenchmark(
            context, plan, active_splits,
            "plasma_only" if eval_mask_mode == "plasma_only" else "all_domain",
            quality["effective_config"], case_pairs, provenance, resolved, lock_hash,
        )

    def run(self, context: RuntimeContext | None = None) -> BenchmarkResult:
        return self._run_prepared(self._prepare(context))

    def _model_dir(self, model: str, split: str) -> Path:
        root = self.output_root / "models" / model
        return root if split == "random" else root / "eval_protocol" / split

    def _run_prepared(
        self, prepared: _PreparedBenchmark, *, fitted: _FittedBenchmark | None = None,
    ) -> BenchmarkResult:
        context, plan = prepared.context, prepared.plan
        leaderboard = []
        steps = {}
        for name in self.names:
            results = {}
            for split in plan.split_names:
                lane = fitted.lanes[name, split] if fitted is not None else None
                results[split] = self._run_single_split_model(prepared, name, split, lane)
                if plan.mode == "dual_axis":
                    _release_torch_cuda_cache()
            if plan.mode == "dual_axis":
                steps[name] = {split: result.effective_steps for split, result in results.items()}
                row = self._combine_dual_axis_rows(
                    split_rows={split: result.row for split, result in results.items()},
                    primary_split=plan.primary_split, interp_weight=plan.interp_weight,
                    extrap_weight=plan.extrap_weight, target_vars=plan.target_vars,
                )
                _attach_primary_metric_status(
                    row, primary_metric=plan.primary_metric, model_name=name, target_vars=plan.target_vars,
                )
            else:
                result = results[plan.split_names[0]]
                steps[name], row = result.effective_steps, result.row
            leaderboard.append(row)

        self._record_steps(prepared, steps)
        leaderboard_path = write_leaderboard(self.store, leaderboard)
        result = BenchmarkResult(leaderboard, leaderboard_path, prepared.active_splits, prepared.lock_hash)
        self.store.save_json("summary.json", {
            "status": result.status, "leaderboard": str(leaderboard_path), "invalid_models": result.invalid_models,
        })
        return result

    def _plot_training_history(self, *, model_dir: Path, history: list[dict[str, Any]]) -> VizRunner:
        viz = VizRunner(model_dir / "eval")
        eval_plot_cfg = dict(dict(self.benchmark_cfg.get("eval", {}) or {}).get("plots", {}) or {})
        viz_cfg = dict(self.benchmark_cfg.get("viz", {}) or {})
        viz.plot_loss_curve(
            history, rel_path="plots/loss_curve.png",
            yscale=str(viz_cfg.get("loss_yscale", eval_plot_cfg.get("loss_yscale", "linear"))),
        )
        return viz

    def _train_model_split(
        self, prepared: _PreparedBenchmark, model_name: str, split: str, *, evaluate_test: bool,
    ) -> TrainDispatchResult:
        context = prepared.context
        return train_split(
            bundle=context.bundle, dataset=context.dataset, run_cfg=context.cfg,
            model_name=model_name, model_dir=self._model_dir(model_name, split), split_name=split,
            geom_ctx=context.geom_provider.get(), seed=int(context.cfg.get("seed", 0)) + _SPLIT_SEED_OFFSET[split],
            metric_region=prepared.metric_region,
            retain_test_predictions=self.benchmark_cfg.get("eval", {}).get("save_test_predictions", False),
            evaluate_test=evaluate_test,
        )

    def _fit_for_sweep(self) -> _FittedBenchmark:
        from plasma_surrogate.benchmark.tuning_selection import build_validation_comparison_conditions

        prepared = self._prepare()
        context, plan = prepared.context, prepared.plan
        rows, lanes, steps = [], {}, {}
        for model_name in self.names:
            split_rows, model_steps = {}, {}
            for split_name in plan.split_names:
                directory = self._model_dir(model_name, split_name)
                dispatch = self._train_model_split(prepared, model_name, split_name, evaluate_test=False)
                conditions = build_validation_comparison_conditions(
                    context=context, checkpoint_meta=dispatch.checkpoint_meta,
                    history=dispatch.history, split_name=split_name, model=dispatch.model,
                )
                lanes[model_name, split_name] = _FittedLane(
                    directory, dispatch.checkpoint_meta, dispatch.history,
                    dispatch.extra_artifacts, conditions,
                )
                split_rows[split_name] = {"model_id": model_name, **validation_selection_from_history(dispatch.history)}
                model_steps[split_name] = int(dispatch.extra_artifacts.get("effective_steps", len(dispatch.history)))
                self._plot_training_history(model_dir=directory, history=dispatch.history)
                del dispatch
                _release_torch_cuda_cache()
            if plan.mode == "dual_axis":
                row = {"model_id": model_name}
                for split_name, split_row in split_rows.items():
                    row.update({f"{key}_{split_name}": value for key, value in split_row.items() if key != "model_id"})
                self._attach_dual_validation_selection(
                    row, split_rows=split_rows,
                    interp_weight=plan.interp_weight, extrap_weight=plan.extrap_weight,
                )
                steps[model_name] = model_steps
            else:
                row = dict(split_rows[plan.split_names[0]])
                steps[model_name] = model_steps[plan.split_names[0]]
            row["test_evaluation_status"] = "not_requested"
            rows.append(row)
        self._record_steps(prepared, steps)
        self.store.save_json("validation_results.json", {"status": "trained", "test_evaluation": "not_requested", "models": rows})
        header = list(dict.fromkeys(key for row in rows for key in row))
        self.store.save_csv("validation.csv", header, [[row.get(key) for key in header] for row in rows])
        return _FittedBenchmark(prepared, lanes, rows)

    def _run_single_split_model(
        self, prepared: _PreparedBenchmark, model_name: str, scaler_split_name: str,
        fitted: _FittedLane | None = None,
    ) -> SingleSplitResult:
        context, plan = prepared.context, prepared.plan
        bundle = context.bundle
        y_vars = bundle.schemas["output_layout"]["vars"]
        geom_ctx = context.geom_provider.get()
        model_dir = self._model_dir(model_name, scaler_split_name)
        eval_cfg = self.benchmark_cfg.get("eval", {})
        if fitted is None:
            dispatch = self._train_model_split(prepared, model_name, scaler_split_name, evaluate_test=True)
        else:
            dispatch = evaluate_fitted_checkpoint(
                context=context, model_dir=fitted.model_dir, split_name=scaler_split_name,
                checkpoint_meta=fitted.checkpoint_meta, history=fitted.history,
                extra_artifacts=fitted.extra_artifacts, run_cfg=self.benchmark_cfg,
                metric_region=prepared.metric_region,
                potential_key=optional_physics_target(
                    "potential", fitted.checkpoint_meta["output_keys"],
                    target_role_schema=bundle.schemas.get("target_role_schema", {}),
                    symbols=self.benchmark_cfg.get("train", {}).get("physics", {}).get("symbols"),
                ),
            )
        history = dispatch.history
        case_to_index = {str(case["case_id"]): index for index, case in enumerate(context.dataset.cases)}
        te_idx = np.asarray([case_to_index[case_id] for case_id in dispatch.test_case_ids], dtype=np.int64)
        pred_eval, true_eval = dispatch.pred_eval, dispatch.true_eval
        metrics, r2_scores = dispatch.metrics, dispatch.r2_scores
        extra_artifacts = dict(dispatch.extra_artifacts)
        transforms = bundle.transform_bundle(scaler_split_name).to_dict()
        case_varying_domain = (bundle.schemas.get("case_structure_feature_pack") or {}).get("case_varying_domain") is True
        eval_geometry = dispatch.evaluation_geometry
        boundary_geometry = geom_ctx
        boundary_type_unavailable_reason = None
        if case_varying_domain:
            boundary_type_unavailable_reason = "case_varying_domain_without_case_boundary_masks"
        elif geom_ctx is not None and not np.all(
            (eval_geometry.mask_plasma > 0.5) == (geom_ctx.mask_plasma > 0.5)
        ):
            boundary_type_unavailable_reason = "provider_domain_mismatch"
        if boundary_type_unavailable_reason is not None:
            boundary_geometry = None

        held_out_path = dispatch.held_out_path
        viz = self._plot_training_history(model_dir=model_dir, history=history)
        probe = _run_probe(
            self.benchmark_cfg.get("inference", {}), context=context, dispatch=dispatch,
            model_dir=model_dir, seed=int(context.cfg.get("seed", 0)) + 100 + _SPLIT_SEED_OFFSET[scaler_split_name],
            te_idx=te_idx, viz=viz,
        )
        summary = {
            "model_id": model_name, "rmse": metrics, **probe, "lock_hash": prepared.lock_hash,
            "test_evaluation": dict(extra_artifacts.get("test_evaluation", {})),
        }
        if held_out_path is not None:
            summary["held_out_predictions"] = held_out_path.relative_to(model_dir).as_posix()
        if prepared.case_pairs:
            summary["case_pairs"] = evaluate_case_pairs(
                case_pairs=prepared.case_pairs,
                case_ids=list(dispatch.test_case_ids),
                target_vars=y_vars,
                spatial_shape=context.dataset.shape,
                true_eval=true_eval,
                pred_eval=pred_eval,
                mask_plasma=eval_geometry.metric_mask,
            )
        ArtifactStore(model_dir).save_json("summary.json", summary)
        eval_diagnostics_enabled = prepared.resolved["diagnostics_effective"]["enabled"]
        row = build_benchmark_eval_row(
            model_id=model_name,
            metrics=metrics,
            r2_scores=r2_scores,
            pred_eval=pred_eval,
            true_eval=true_eval,
            mask_plasma=eval_geometry.metric_mask,
            region_mask_plasma=eval_geometry.mask_plasma,
            distance_any=eval_geometry.distance_any,
            distance_signed=eval_geometry.distance_signed,
            bc_dir_mask=boundary_geometry.bc_dir_mask if boundary_geometry is not None else None,
            wafer_mask=(
                np.asarray(boundary_geometry.regions["wafer_mask"], dtype=np.float32)
                if (
                    boundary_geometry is not None
                    and getattr(boundary_geometry, "regions", {}).get("wafer_mask") is not None
                )
                else None
            ),
            target_vars_for_score=plan.target_vars,
            region_band_cfg=plan.region_bands,
            quality_score_cfg=prepared.quality_score_cfg,
            target_role_schema=bundle.schemas.get("target_role_schema", {}),
            target_scalers=transforms.get("y_scalers", {}),
            target_transforms=transforms.get("target_transforms", {}),
            output_vars=y_vars,
            single_diagnostics=probe["single_diagnostics"],
            extended_diagnostics_enabled=eval_diagnostics_enabled,
            boundary_type_breakdown=boundary_type_unavailable_reason is None,
        )
        row["probe_failed"] = probe["optimize"]["status"] == "failed"
        row["evaluation_geometry_source"] = eval_geometry.source
        row["evaluation_geometry_case_aligned"] = True
        if boundary_type_unavailable_reason is not None:
            row["evaluation_boundary_type_unavailable_reason"] = boundary_type_unavailable_reason
        row["evaluation_boundary_distance_channels"] = list(
            eval_geometry.boundary_distance_channels
        )
        _inject_input_mode_metadata_into_row(
            row=row,
            input_mode_meta=dispatch.checkpoint_meta,
            case_spatial_pack_used=bool(bundle.schemas.get("case_structure_feature_pack")),
        )
        row["scaler_fit_split"] = scaler_split_name
        row["scaler_train_only"] = True
        row["selection_split"] = scaler_split_name
        row["protocol_variant"] = str(
            dict(self.benchmark_cfg.get("eval", {}) or {}).get("protocol_variant", "default")
        ).strip() or "default"
        row.update(validation_selection_from_history(history))
        if eval_diagnostics_enabled:
            write_eval_diagnostics(
                eval_cfg=eval_cfg,
                model_dir=model_dir,
                row=row,
                context=context,
                geom_ctx=boundary_geometry,
                viz=viz,
                pred_eval=pred_eval,
                true_eval=true_eval,
                metric_mask=eval_geometry.metric_mask,
                region_mask_plasma=eval_geometry.mask_plasma,
                distance_any=eval_geometry.distance_any,
                distance_signed=eval_geometry.distance_signed,
                te_idx=te_idx,
                target_vars_for_score=plan.target_vars,
                region_band_cfg=plan.region_bands,
                target_transforms=transforms.get("target_transforms", {}),
                target_scalers=transforms.get("y_scalers", {}),
                boundary_type_available=boundary_type_unavailable_reason is None,
            )
        _attach_primary_metric_status(
            row,
            primary_metric=plan.primary_metric,
            model_name=model_name,
            target_vars=plan.target_vars,
        )
        return SingleSplitResult(
            row=row,
            effective_steps=int(extra_artifacts.get("effective_steps", max(len(history), 0))),
        )

    def run_sweep(self) -> SweepResult:
        from plasma_surrogate.benchmark.tuning_selection import assert_validation_comparison_conditions
        from plasma_surrogate.features.geometry_feature_store import hash_json

        sweep_cfg = self.benchmark_cfg.get("sweep", {})
        params_grid = sweep_cfg.get("params", {})
        if not isinstance(params_grid, dict) or not params_grid:
            raise ValueError("benchmark.sweep.params must be a non-empty dict")
        if any(not isinstance(values, list) or not values for values in params_grid.values()):
            raise ValueError("Each benchmark.sweep.params entry must be a non-empty list")
        if any(str(key).split(".", 1)[0] in {"run_dir", "sweep"} for key in params_grid):
            raise ValueError("benchmark.sweep.params cannot change reserved run_dir or sweep settings")
        objective_cfg = sweep_cfg.get("objective", {})
        if len(self.names) > 1 and "model_id" not in objective_cfg:
            raise ValueError("sweep.objective.model_id is required when comparing multiple models")
        objective_model = str(objective_cfg.get("model_id", self.names[0]))
        if objective_model not in self.names:
            raise ValueError(f"Unknown sweep.objective.model_id: {objective_model}")
        objective_metric = str(objective_cfg.get("metric", "auto_primary")).strip()
        if objective_metric not in {"auto_primary", VALIDATION_VALUE_KEY}:
            raise ValueError(
                "Outer benchmark sweep selection is validation-only; objective.metric must be "
                f"auto_primary or {VALIDATION_VALUE_KEY}. Test metrics are reporting-only."
            )
        requested_mode = str(objective_cfg.get("mode", "auto")).strip().lower()
        if requested_mode not in {"auto", "min", "max"}:
            raise ValueError("benchmark.sweep.objective.mode must be one of: auto, min, max")
        sweep_dir = self.output_root / "sweep"
        if sweep_dir.exists() and (not sweep_dir.is_dir() or any(sweep_dir.iterdir())):
            raise FileExistsError(f"Refusing to overwrite existing sweep results: {sweep_dir}")
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.store.save_json("sweep/resolved_sweep.json", {
            "params": params_grid,
            "objective": {"model_id": objective_model, "metric": objective_metric, "mode": requested_mode},
        })
        keys = list(params_grid)
        trials: list[dict[str, Any]] = []
        reference_conditions = None
        reference_splits = None
        objective_mode = None
        best_runner, best_fit, best = None, None, None
        for trial_idx, combo in enumerate(itertools.product(*(params_grid[key] for key in keys))):
            values = dict(zip(keys, combo))
            output = sweep_dir / "trials" / f"trial_{trial_idx:03d}"
            cfg = copy.deepcopy(self.benchmark_cfg)
            cfg["run_dir"] = str(output)
            cfg.pop("sweep", None)
            for key, value in values.items():
                self._set_nested_dict_value(cfg, key, value)
            runner = BenchmarkRunner(cfg)
            fitted = runner._fit_for_sweep()
            prepared = fitted.prepared
            if len(prepared.active_splits) > 1:
                a, b = prepared.active_splits.values()
                if set(a["val"]) & set(b["test"]) or set(b["val"]) & set(a["test"]):
                    raise ValueError("Cross-split validation/test overlap: select trials independently per axis")
            if reference_splits is None:
                reference_splits = prepared.active_splits
            elif prepared.active_splits != reference_splits:
                raise ValueError(
                    "benchmark.sweep requires identical training, validation, and test case membership "
                    f"in every active split; trial_{trial_idx:03d} differs from trial_000"
                )
            row = self._select_trial_row(fitted.rows, model_id=objective_model, metric=objective_metric)
            score, mode = require_validation_objective(row)
            if requested_mode != "auto" and requested_mode != mode:
                raise ValueError(
                    "benchmark.sweep.objective.mode conflicts with the training validation selector: "
                    f"configured={requested_mode}, validation={mode}"
                )
            if objective_mode is None:
                objective_mode = mode
            elif mode != objective_mode:
                raise ValueError("Benchmark sweep trials resolved inconsistent validation objective directions")
            plan = prepared.plan
            conditions = {
                "lanes": {split: lane.comparison_conditions for (model, split), lane in fitted.lanes.items()
                          if model == objective_model},
                "aggregation": {"mode": plan.mode, "weights": (
                    {"interp": plan.interp_weight, "extrap": plan.extrap_weight}
                    if plan.mode == "dual_axis" else {next(iter(prepared.active_splits)): 1.0}
                )},
            }
            if reference_conditions is None:
                reference_conditions = conditions
                self.store.save_json("sweep/comparison_conditions.json", conditions)
            else:
                assert_validation_comparison_conditions(reference_conditions, conditions)
            record = {
                "trial_id": f"trial_{trial_idx:03d}", "output_dir": str(output),
                "objective_model_id": objective_model, "objective_metric": VALIDATION_VALUE_KEY,
                "objective_score": score, "objective_score_raw": score,
                "objective_reliable": True, "objective_invalid_reason": "",
                "training_status": "succeeded", "evaluation_status": "not_requested",
                "lock_hash": prepared.lock_hash,
                "validation_comparison_hash": hash_json(conditions), **values,
            }
            trials.append(record)
            if best is None or (score < best["objective_score"] if mode == "min" else score > best["objective_score"]):
                best_runner, best_fit, best = runner, fitted, record
            del fitted, runner
            _release_torch_cuda_cache()
        if best is None or best_fit is None or best_runner is None:
            raise ValueError("benchmark sweep produced no validation objectives")
        trials.sort(key=lambda item: item["objective_score"], reverse=objective_mode == "max")
        header = list(trials[0])
        self.store.save_csv("sweep/summary.csv", header, [[row[key] for key in header] for row in trials])
        self.store.save_json("sweep/best_trial.json", best)
        locked_cfg_path = sweep_dir / "locked_best_config.yaml"
        locked_cfg_path.write_text(yaml.safe_dump(best_runner.benchmark_cfg, sort_keys=True), encoding="utf-8")
        checkpoints = {
            f"{model}/{split}": {
                "checkpoint_dir": str(lane.model_dir / "checkpoints"),
                "checkpoint_hash": hash_json(lane.checkpoint_meta),
                "weights_sha256": lane.checkpoint_meta["weights_sha256"],
                "training_run_id": lane.checkpoint_meta["training_run_id"],
            }
            for (model, split), lane in best_fit.lanes.items()
        }
        self.store.save_json("sweep/winner_lock.json", {
            "best_trial": best, "checkpoints": checkpoints,
            "selected_config_hash": hash_json(best_runner.benchmark_cfg),
            "comparison_conditions": reference_conditions,
            "test_evaluation": "not_started", "retrained_for_test": False,
            "final_models": list(best_runner.names),
        })
        # Reuse the selected trial's prepared data and restore its immutable checkpoints.
        locked = best_runner._run_prepared(best_fit.prepared, fitted=best_fit)
        for name, identity in checkpoints.items():
            metadata = read_checkpoint_metadata(identity["checkpoint_dir"], verify_weights=True)
            if hash_json(metadata) != identity["checkpoint_hash"]:
                raise ValueError(f"Selected checkpoint changed during final reporting: {name}")
        requests = {}
        for (model, split), lane in best_fit.lanes.items():
            relative_checkpoint = (lane.model_dir / "checkpoints").relative_to(best_runner.output_root)
            request = {"run_dir": str(best_runner.output_root.resolve()), "checkpoint_dir": relative_checkpoint.as_posix()}
            path = sweep_dir / "selected_requests" / f"{model}_{split}.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(request, sort_keys=False), encoding="utf-8")
            requests[f"{model}/{split}"] = str(path)
        self.store.save_json("sweep/locked_best_result.json", {
            "locked_config": str(locked_cfg_path), "locked_leaderboard": str(locked.leaderboard_path),
            "best_trial": best, "status": locked.status,
            "selected_checkpoints": checkpoints, "retrained_for_test": False,
            "evaluation_requests": requests,
        })
        return SweepResult(
            summary_path=sweep_dir / "summary.csv", best_trial=best,
            locked_config_path=locked_cfg_path, locked_leaderboard_path=locked.leaderboard_path,
            status=locked.status,
        )

    @staticmethod
    def _set_nested_dict_value(root: dict[str, Any], dotted_key: str, value: Any) -> None:
        keys = str(dotted_key).split(".")
        ref = root
        for key in keys[:-1]:
            if key not in ref or not isinstance(ref[key], dict):
                ref[key] = {}
            ref = ref[key]
        ref[keys[-1]] = value

    @staticmethod
    def _select_trial_row(leaderboard: list[dict[str, Any]], model_id: str, metric: str) -> dict[str, Any]:
        for row in leaderboard:
            if str(row.get("model_id")) == model_id:
                if metric == "auto_primary":
                    return row
                if metric not in row:
                    raise KeyError(f"Metric '{metric}' not found in leaderboard row for model '{model_id}'")
                return row
        raise KeyError(f"Model '{model_id}' not found in leaderboard")

    @staticmethod
    def _combine_dual_axis_rows(
        *, split_rows: dict[str, dict[str, Any]], primary_split: str,
        interp_weight: float, extrap_weight: float, target_vars: tuple[str, ...],
    ) -> dict[str, Any]:
        """Keep per-split evidence. Only metrics with a common definition are averaged."""
        weights = {"interp": interp_weight, "extrap": extrap_weight}
        row = dict(split_rows[primary_split])
        row.pop("_diagnostics", None)
        diagnostics = {}
        metric_keys = {"surrogate_quality_score"}
        for name, lane in split_rows.items():
            for key, value in lane.items():
                if key == "_diagnostics":
                    diagnostics.update({f"{key}_{name}": v for key, v in value.items()})
                    continue
                row[f"{key}_{name}"] = value
                if key.startswith(("test_rmse_", "test_r2_", "positive_violation_rate_")):
                    metric_keys.add(key)
            mean, reliable, invalid = BenchmarkRunner._r2_plasma_mean_status(lane, target_vars=target_vars)
            row[f"test_r2_plasma_mean_{name}"] = mean
            row[f"test_r2_plasma_mean_{name}_reliable"] = reliable
            row[f"test_r2_plasma_mean_{name}_invalid_vars"] = ",".join(invalid)
        for key in sorted(metric_keys):
            row[key] = _weighted_pair({name: lane.get(key) for name, lane in split_rows.items()}, weights)

        row["probe_failed"] = any(lane.get("probe_failed") for lane in split_rows.values())
        row["target_metrics_valid"] = all(lane.get("target_metrics_valid", False) for lane in split_rows.values())
        row["target_metrics_invalid_vars"] = "|".join(
            lane["target_metrics_invalid_vars"] for lane in split_rows.values() if lane.get("target_metrics_invalid_vars")
        )
        hashes = {str(lane.get("quality_score_definition_hash") or "").strip() for lane in split_rows.values()}
        quality_ok = bool(
            row["target_metrics_valid"] and len(hashes) == 1 and "" not in hashes
            and np.isfinite(row["surrogate_quality_score"])
        )
        row["quality_score_dual_reliable"] = quality_ok
        row["quality_score_dual_invalid_reason"] = (
            "" if quality_ok else "invalid_lane_metrics_or_quality_contract_mismatch"
        )
        if not quality_ok:
            row["surrogate_quality_score"] = float("nan")
        row["surrogate_quality_score_dual"] = row["surrogate_quality_score"]
        r2_mean = _weighted_pair({name: row[f"test_r2_plasma_mean_{name}"] for name in weights}, weights)
        row["test_r2_plasma_mean_dual"] = r2_mean
        row["test_r2_plasma_mean_dual_reliable"] = bool(np.isfinite(r2_mean))
        row["eval_protocol_mode_effective"] = "dual_axis"
        row["primary_split_effective"] = primary_split
        row["interp_weight_effective"] = interp_weight
        row["extrap_weight_effective"] = extrap_weight
        BenchmarkRunner._attach_dual_validation_selection(
            row, split_rows=split_rows, interp_weight=interp_weight, extrap_weight=extrap_weight,
        )
        if diagnostics:
            row["_diagnostics"] = diagnostics
        return row

    @staticmethod
    def _attach_dual_validation_selection(
        row: dict[str, Any], *, split_rows: dict[str, dict[str, Any]],
        interp_weight: float, extrap_weight: float,
    ) -> None:
        definitions = {
            (lane.get("validation_selection_mode"), lane.get("validation_selection_metric"),
             lane.get("validation_selection_objective_version"))
            for lane in split_rows.values()
        }
        mode = next(iter(definitions))[0] if len(definitions) == 1 else ""
        value = float("nan")
        if mode in {"min", "max"} and all(lane.get("validation_selection_reliable") for lane in split_rows.values()):
            value = _weighted_pair(
                {name: lane.get(VALIDATION_VALUE_KEY) for name, lane in split_rows.items()},
                {"interp": interp_weight, "extrap": extrap_weight},
            )
        row["validation_selection_reliable"] = bool(np.isfinite(value))
        row[VALIDATION_VALUE_KEY] = value
        row["validation_selection_value_dual"] = value
        row["validation_selection_mode"] = mode or ""
        row["validation_selection_metric"] = "weighted_dual_validation_selection"
        row["validation_selection_invalid_reason"] = (
            "" if np.isfinite(value) else "unreliable_or_mixed_dual_validation_selection"
        )
        row["selection_split"] = "dual_axis"
        row["scaler_fit_split"] = "per_lane"

    @staticmethod
    def _r2_plasma_mean_status(
        row: dict[str, Any], *, target_vars: tuple[str, ...],
    ) -> tuple[float, bool, list[str]]:
        values = []
        invalid = []
        for name in target_vars:
            value = row.get(f"test_r2_{name}_plasma")
            if value is None or not np.isfinite(float(value)):
                invalid.append(name)
            else:
                values.append(float(value))
        if invalid or not values:
            return float("nan"), False, invalid
        return float(np.mean(values)), True, []

    def _record_steps(self, prepared: _PreparedBenchmark, steps: dict[str, Any]) -> None:
        prepared.resolved["effective_steps_per_model"] = steps
        save_manifest(self.store, split=prepared.active_splits, resolved=prepared.resolved, provenance=prepared.provenance)
