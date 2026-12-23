"""Produce final test pairs from a validation-selected, immutable checkpoint."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from plasma_surrogate.core.boundary_distance import boundary_distance_channels_from_loss_cfg
from plasma_surrogate.eval.metrics import r2_by_var, rmse_by_var
from plasma_surrogate.eval.held_out import checkpoint_targets, save_test_predictions
from plasma_surrogate.eval.spatial_geometry import resolve_evaluation_spatial_geometry
from plasma_surrogate.features.geometry_feature_store import hash_json
from plasma_surrogate.infer.engine import Predictor
from plasma_surrogate.models.checkpoint import read_checkpoint_metadata
from plasma_surrogate.train.loss_protocols import resolve_loss_protocol
from plasma_surrogate.train.model_dispatch import TrainDispatchResult


def evaluate_fitted_checkpoint(
    *, context: Any, model_dir: Path, split_name: str, checkpoint_meta: dict[str, Any],
    history: list[dict[str, Any]], extra_artifacts: dict[str, Any],
    run_cfg: dict[str, Any], metric_region: str, potential_key: str | None,
) -> TrainDispatchResult:
    """Restore saved inference mathematics; never fit transforms or update weights."""
    checkpoint = model_dir / "checkpoints"
    metadata = read_checkpoint_metadata(checkpoint, verify_weights=True)
    identity = hash_json(metadata)
    if identity != hash_json(checkpoint_meta):
        raise ValueError(f"Selected checkpoint changed before final evaluation: {checkpoint}")
    bundle = context.bundle
    if metadata["preprocessing_hash"] != bundle.preprocessing_hash(split_name):
        raise ValueError("Selected checkpoint and fitted preprocessing differ")
    split = bundle.split(split_name)
    targets = checkpoint_targets(metadata, bundle.schemas["output_layout"]["vars"])
    engine = Predictor.load(
        bundle.run_dir, checkpoint_dir=checkpoint, output_dir=model_dir / "predictions",
        inference={"qoi": {"enabled": False}, "derived_fields": []},
    )
    indexed = {str(case["case_id"]): case for case in context.dataset.cases}
    ids = list(split["test"])
    predictions: dict[str, list[np.ndarray]] = {name: [] for name in targets}
    truths: dict[str, list[np.ndarray]] = {name: [] for name in targets}
    for case_id in ids:
        case = indexed[case_id]
        geometry = {"geom_id": case.get("geom_id", "default")}
        if engine.requires_case_structure:
            geometry["structure_npz"] = case["structure_npz"]
        result = engine.predict(
            cond=dict(case["cond"]), geom=geometry,
            axis={"mode": context.axis_mode, "value": float(case["axis"])},
            save_outputs=False,
        )
        for name in targets:
            predictions[name].append(np.asarray(result.fields_phys[name]).reshape(1, *context.dataset.shape))
            truths[name].append(np.asarray(case["y"][name]).reshape(1, *context.dataset.shape))
    pred = {name: np.stack(values) for name, values in predictions.items()}
    true = {name: np.stack(values) for name, values in truths.items()}
    case_ids = tuple(str(case["case_id"]) for case in context.dataset.cases)
    indices = np.asarray([case_ids.index(case_id) for case_id in ids], dtype=np.int64)
    loss_cfg = resolve_loss_protocol(
        dict(run_cfg.get("train", {}).get("loss", {})),
        target_role_schema=bundle.schemas.get("target_role_schema", {}),
    )
    geometry = resolve_evaluation_spatial_geometry(
        dataset_case_ids=case_ids, spatial_shape=context.dataset.shape,
        geom_ctx=context.geom_provider.get(), eval_indices=indices,
        metric_mask_enabled=metric_region == "plasma_only",
        case_structure_feature_pack=bundle.schemas.get("case_structure_feature_pack"),
        static_spatial_feature_pack=bundle.schemas.get("static_spatial_feature_pack"),
        coord_feature_pack=bundle.schemas.get("coord_feature_pack"),
        boundary_distance_channels=boundary_distance_channels_from_loss_cfg(loss_cfg),
    )
    # Final selected-model pairs are retained for the ordinary evaluate entrypoint.
    archive = save_test_predictions(
        model_dir / "eval", checkpoint_meta=metadata, case_ids=ids, targets=targets,
        true_eval=true, pred_eval=pred, mask_plasma=geometry.mask_plasma,
        metric_region=metric_region,
        potential_key=potential_key,
    )
    if hash_json(read_checkpoint_metadata(checkpoint, verify_weights=True)) != identity:
        raise ValueError(f"Selected checkpoint changed during final evaluation: {checkpoint}")
    artifacts = dict(extra_artifacts)
    artifacts["test_evaluation"] = {
        "status": "completed", "reserved_case_count": len(ids), "evaluated_case_count": len(ids),
        "source": "selected_saved_checkpoint", "retrained": False,
    }
    return TrainDispatchResult(
        model=engine.model, history=history, pred_eval=pred, true_eval=true,
        metrics=rmse_by_var(true, pred), r2_scores=r2_by_var(true, pred),
        extra_artifacts=artifacts, checkpoint_meta=metadata, test_case_ids=tuple(ids),
        evaluation_geometry=geometry, held_out_path=archive,
        prediction_config=dict(metadata["prediction_config"]),
    )
