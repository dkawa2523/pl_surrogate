"""Store and evaluate the physical-space held-out pairs from training."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from plasma_surrogate.eval.case_pairs import evaluate_case_pairs
from plasma_surrogate.eval.payloads import build_eval_metrics_payload
from plasma_surrogate.features.geometry_feature_store import hash_json


def _payload_hash(arrays: dict[str, np.ndarray]) -> str:
    return hash_json({
        key: {
            "dtype": value.dtype.str,
            "shape": value.shape,
            "sha256": sha256(np.ascontiguousarray(value)).hexdigest(),
        }
        for key, value in arrays.items()
    })


def checkpoint_targets(checkpoint_meta: dict[str, Any], target_order: list[str]) -> list[str]:
    outputs = set(checkpoint_meta["output_keys"])
    targets = [target for target in target_order if target in outputs]
    if not targets:
        raise ValueError("Checkpoint does not predict any of the preprocessing targets")
    return targets


def save_test_predictions(
    eval_dir: Path,
    *,
    checkpoint_meta: dict[str, Any],
    case_ids: list[str],
    targets: list[str],
    true_eval: dict[str, np.ndarray],
    pred_eval: dict[str, np.ndarray],
    mask_plasma: np.ndarray,
    potential_key: str | None,
    metric_region: str = "plasma_only",
) -> Path:
    arrays = {
        "checkpoint_hash": np.asarray(hash_json(checkpoint_meta)),
        "case_ids": np.asarray(case_ids, dtype=str),
        "targets": np.asarray(targets, dtype=str),
        "mask_plasma": mask_plasma,
        "potential_key": np.asarray(potential_key or ""),
        "metric_region": np.asarray(metric_region),
    }
    for kind, fields in (("true", true_eval), ("pred", pred_eval)):
        for index, key in enumerate(targets):
            if key in fields:
                arrays[f"{kind}_{index}"] = fields[key]
    arrays["payload_hash"] = np.asarray(_payload_hash(arrays))
    eval_dir.mkdir(parents=True, exist_ok=True)
    output = eval_dir / "test_predictions.npz"
    with TemporaryDirectory(dir=eval_dir) as temporary_dir:
        temporary_path = Path(temporary_dir) / output.name
        np.savez_compressed(temporary_path, **arrays)
        temporary_path.replace(output)
    return output


def evaluate_test_predictions(
    path: Path,
    *,
    checkpoint_meta: dict[str, Any],
    case_ids: list[str],
    targets: list[str],
    spatial_shape: tuple[int, int],
    case_pairs: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    with np.load(path) as archive:
        checkpoint_hash = hash_json(checkpoint_meta)
        if str(archive["checkpoint_hash"].item()) != checkpoint_hash:
            raise ValueError("Test predictions belong to a different checkpoint")
        if archive["case_ids"].tolist() != case_ids or archive["targets"].tolist() != targets:
            raise ValueError("Test prediction cases or target order do not match the run")
        payload_hash = str(archive["payload_hash"].item())
        arrays = {key: archive[key] for key in archive.files if key != "payload_hash"}
        if _payload_hash(arrays) != payload_hash:
            raise ValueError("Held-out prediction payload hash does not match the saved contents")
        true_eval = {key: arrays[f"true_{i}"] for i, key in enumerate(targets) if f"true_{i}" in arrays}
        pred_eval = {key: arrays[f"pred_{i}"] for i, key in enumerate(targets) if f"pred_{i}" in arrays}
        expected_shape = (len(case_ids), 1, *spatial_shape)
        for key, values in [*true_eval.items(), *pred_eval.items()]:
            if values.shape != expected_shape:
                raise ValueError(f"Test prediction pair {key!r} has shape {values.shape}, expected {expected_shape}")
        mask_plasma = arrays["mask_plasma"]
        metric_region = str(arrays["metric_region"].item())
        if metric_region not in {"all_domain", "plasma_only"}:
            raise ValueError(f"Unsupported held-out metric region: {metric_region!r}")
        payload = build_eval_metrics_payload(
            true_eval=true_eval,
            pred_eval=pred_eval,
            expected_targets=targets,
            mask_plasma=mask_plasma,
            potential_key=str(arrays["potential_key"].item()) or None,
        )
        if metric_region == "all_domain":
            payload["validity_flags"] = payload["validity_flags_all"]
        if case_pairs:
            payload["case_pairs"] = evaluate_case_pairs(
                case_pairs=case_pairs,
                case_ids=case_ids,
                target_vars=targets,
                spatial_shape=spatial_shape,
                true_eval=true_eval,
                pred_eval=pred_eval,
                mask_plasma=mask_plasma if metric_region == "plasma_only" else None,
            )
    return {
        **payload,
        "source": "held_out_predictions",
        "checkpoint_hash": checkpoint_hash,
        "prediction_payload_hash": payload_hash,
        "model_type": checkpoint_meta["model_type"],
        "split": checkpoint_meta["scaler_fit_split"],
        "metric_region": metric_region,
        "n_cases": len(case_ids),
        "targets": targets,
    }
