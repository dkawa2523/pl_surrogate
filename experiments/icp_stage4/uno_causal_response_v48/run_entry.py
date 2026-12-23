#!/usr/bin/env python
"""Run one v48 benchmark without changing the production model package."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
import yaml



HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# Establish the package import order used by the repository CLI before the
# isolated model imports the UNO leaf module.
from plasma_surrogate.cli.main import main as _cli_import_guard  # noqa: E402,F401

import batch_context  # noqa: E402
from causal_uno import CausalEMUNOBaseline, normalize_causal_uno_cfg  # noqa: E402


STATIC = ("x", "y", "mask_plasma", "distance_signed", "distance_any")
FORMAL_SDF = (*STATIC, "part_sdf_union", "part_source_mean")
CAUSAL_FEATURES = (
    *STATIC,
    "part_sdf_union",
    "part_source_mean",
    "vacuum_aphi_unit",
    "vacuum_br_unit",
    "vacuum_bz_unit",
    "vacuum_bmag_unit",
    *(f"sdf_coil_{slot:02d}" for slot in range(1, 7)),
)

FORMAL_SDF_PREPROCESSING = (
    ROOT / "runs/icp_uno_epoch500_four_model_v47/formal_200epoch/formal_sdf/seed_1237/preprocessing"
)
FORMAL_DIMENSION_PREPROCESSING = (
    ROOT / "runs/icp_uno_epoch500_four_model_v47/formal_200epoch/formal_dimension/seed_1237/preprocessing"
)
CAUSAL_PREPROCESSING = ROOT / "runs/icp_uno_structure_em_v46/final/ABD_shared_coils/seed_1237/preprocessing"
ALLOWED_RUN_ROOT = (ROOT / "runs/icp_uno_causal_response_v48").resolve()


def _clone_preprocessing(source: Path, target: Path) -> None:
    source = source.resolve()
    target = target.resolve()
    if not str(target).lower().startswith(str(ALLOWED_RUN_ROOT).lower()):
        raise ValueError(f"refusing preprocessing target outside v48: {target}")
    if not (source / "validation/report.json").is_file():
        raise FileNotFoundError(f"preprocessing source is incomplete: {source}")
    for source_file in source.rglob("*"):
        if not source_file.is_file():
            continue
        destination = target / source_file.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination.unlink()
        try:
            os.link(source_file, destination)
        except OSError:
            shutil.copy2(source_file, destination)


def _install_preprocessing_reuse(benchmark: dict[str, Any], variant: str) -> None:
    from plasma_surrogate.preprocessing import runner as preprocessing_runner

    target = (ROOT / str(benchmark["output_dir"]) / "preprocessing").resolve()
    if (target / "validation/report.json").is_file():
        source = target
    elif variant == "D0_formal_dimension":
        source = FORMAL_DIMENSION_PREPROCESSING
    elif variant == "E0_formal_sdf":
        source = FORMAL_SDF_PREPROCESSING
    else:
        source = CAUSAL_PREPROCESSING
    if source.resolve() != target.resolve():
        _clone_preprocessing(source, target)

    def _reuse_run(self, *, cases, geometry_root, target_metadata=None):
        del self, cases, geometry_root, target_metadata
        return None

    preprocessing_runner.PreprocessRunner.run = _reuse_run


def _install_case_index_context() -> None:
    from plasma_surrogate.preprocessing.spatial_features import CaseSpatialFeatureSource

    original = CaseSpatialFeatureSource.batch
    if bool(getattr(original, "_v48_context_patch", False)):
        return

    def batch_with_context(self, indices):
        batch_context.set_indices(self._global_indices(indices))
        return original(self, indices)

    batch_with_context._v48_context_patch = True  # type: ignore[attr-defined]
    CaseSpatialFeatureSource.batch = batch_with_context


def _pair_response_epoch(
    *,
    model,
    cond_matrix: np.ndarray,
    y_field: np.ndarray,
    spatial_features,
    torch_optimizer,
    epoch_idx: int,
    pair_rows: list[dict[str, Any]],
    pair_weight: float,
    pair_cases_per_epoch: int,
    seed: int,
) -> dict[str, float]:
    if pair_weight <= 0.0 or torch_optimizer is None or spatial_features is None:
        return {"loss_aux_pair_response": 0.0, "pair_response_cases": 0.0}
    torch = model.torch
    global_indices = np.asarray(spatial_features.case_indices, dtype=np.int64)
    global_to_local = {int(value): index for index, value in enumerate(global_indices.tolist())}
    local_pairs = [
        (global_to_local[int(row["case_index"])], global_to_local[int(row["anchor_index"])])
        for row in pair_rows
        if int(row["case_index"]) in global_to_local and int(row["anchor_index"]) in global_to_local
    ]
    if not local_pairs:
        return {"loss_aux_pair_response": 0.0, "pair_response_cases": 0.0}
    pair_budget = min(len(local_pairs), max(1, int(pair_cases_per_epoch) // 2))
    rng = np.random.default_rng(int(seed) * 100_003 + int(epoch_idx))
    selected = rng.choice(len(local_pairs), size=pair_budget, replace=False)
    chosen = [local_pairs[int(index)] for index in np.asarray(selected).reshape(-1)]
    losses: list[float] = []
    model.net.train()
    # Four matched pairs produce eight full-grid cases, below the formal batch
    # memory footprint.  These are additional same-dataset contrastive steps;
    # no new COMSOL field is introduced.
    for start in range(0, len(chosen), 4):
        rows = chosen[start : start + 4]
        moved = np.asarray([item[0] for item in rows], dtype=np.int64)
        anchor = np.asarray([item[1] for item in rows], dtype=np.int64)
        both = np.concatenate((moved, anchor))
        spatial = spatial_features.batch(both)
        model.forward_raw(cond_matrix[both], training=True, spatial_features=spatial)
        prediction = model._torch_last_out[:, :4]
        target = torch.as_tensor(np.asarray(y_field[both, :4], dtype=np.float32), device=model.device)
        count = int(moved.size)
        pred_delta = prediction[:count] - prediction[count:]
        true_delta = target[:count] - target[count:]
        mask_np = spatial_features.raw_batch(both, ["mask_plasma"])[..., 0]
        mask = torch.as_tensor(
            np.minimum(mask_np[:count], mask_np[count:])[:, None],
            dtype=prediction.dtype,
            device=model.device,
        )
        weights = torch.tensor([1.0, 1.0, 0.35, 0.15], dtype=prediction.dtype, device=model.device)[None]
        active = torch.sum(mask, dim=(2, 3)).clamp_min(1.0)
        err_rms = torch.sqrt(torch.sum(torch.square(pred_delta - true_delta) * mask, dim=(2, 3)) / active + 1.0e-12)
        delta_rms = torch.sqrt(torch.sum(torch.square(true_delta) * mask, dim=(2, 3)) / active + 1.0e-12)
        anchor_rms = torch.sqrt(
            torch.sum(torch.square(target[count:]) * mask, dim=(2, 3)) / active + 1.0e-12
        )
        relative = err_rms / (delta_rms + 0.15 * anchor_rms + 1.0e-4)
        per_case = torch.sum(relative * weights, dim=1) / torch.sum(weights)
        tail_count = max(1, int(np.ceil(0.20 * count)))
        tail = torch.topk(per_case, k=tail_count, largest=True).values.mean()
        pred_flat = (pred_delta * mask).reshape(count, -1)
        true_flat = (true_delta * mask).reshape(count, -1)
        cosine = torch.nn.functional.cosine_similarity(pred_flat, true_flat, dim=1, eps=1.0e-8)
        pred_amp = torch.sqrt(torch.mean(torch.square(pred_flat), dim=1) + 1.0e-12)
        true_amp = torch.sqrt(torch.mean(torch.square(true_flat), dim=1) + 1.0e-12)
        amplitude = torch.abs(torch.log((pred_amp + 1.0e-4) / (true_amp + 1.0e-4))).mean()
        pair_loss = float(pair_weight) * (
            per_case.mean() + 0.50 * tail + 0.10 * amplitude + 0.05 * (1.0 - cosine.mean())
        )
        torch_optimizer.zero_grad(set_to_none=True)
        pair_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.net.parameters(), max_norm=5.0)
        torch_optimizer.step()
        losses.append(float(pair_loss.detach().cpu()))
        model._torch_last_in = None
        model._torch_last_out = None
    return {
        "loss_aux_pair_response": float(np.mean(losses)) if losses else 0.0,
        "pair_response_cases": float(2 * pair_budget),
    }


def _install_pair_training(benchmark: dict[str, Any]) -> None:
    metadata = dict(benchmark.get("metadata", {}) or {})
    pair_weight = float(metadata.get("pair_response_weight", 0.0))
    if pair_weight <= 0.0:
        return
    pair_path = ROOT / str(metadata["pair_map_path"])
    pair_payload = json.loads(pair_path.read_text(encoding="utf-8"))
    pair_rows = list(pair_payload["pairs"]["train"])
    pair_cases = int(metadata.get("pair_cases_per_epoch", 128))
    seed = int(benchmark["seed"])
    from plasma_surrogate.train import trainer

    original = trainer.train_one_epoch_unet

    def train_with_pairs(*args, **kwargs):
        stats = dict(original(*args, **kwargs))
        model = args[0] if args else kwargs["model"]
        cond = args[1] if len(args) > 1 else kwargs["cond_matrix"]
        targets = args[2] if len(args) > 2 else kwargs["y_field"]
        extra = _pair_response_epoch(
            model=model,
            cond_matrix=cond,
            y_field=targets,
            spatial_features=kwargs.get("spatial_features"),
            torch_optimizer=kwargs.get("torch_optimizer"),
            epoch_idx=int(kwargs.get("epoch_idx", 0)),
            pair_rows=pair_rows,
            pair_weight=pair_weight,
            pair_cases_per_epoch=pair_cases,
            seed=seed,
        )
        stats.update(extra)
        stats["aux"] = float(stats.get("aux", 0.0)) + float(extra["loss_aux_pair_response"])
        stats["total"] = float(stats.get("total", 0.0)) + float(extra["loss_aux_pair_response"])
        return stats

    trainer.train_one_epoch_unet = train_with_pairs


def _install_causal_factory(profile_channels: tuple[str, ...]) -> None:
    from dataclasses import replace

    from plasma_surrogate.features import structure_feature_registry
    from plasma_surrogate.models import checkpoint_grid, factory
    from plasma_surrogate.preprocessing import runner as preprocessing_runner

    formal_profile = "icp_coil_sdf_source_mean_vacuum_structure_v1"
    structure_feature_registry.FEATURE_PROFILE_CHANNELS[formal_profile] = profile_channels
    preprocessing_runner.ICP_SDF_MEAN_VACUUM_STRUCTURE_CASE_CHANNELS = tuple(
        name for name in profile_channels if name not in set(STATIC)
    )
    factory.UNOBaseline = CausalEMUNOBaseline
    factory.normalize_uno_cfg = normalize_causal_uno_cfg
    checkpoint_grid.UNOBaseline = CausalEMUNOBaseline
    checkpoint_grid.normalize_uno_cfg = normalize_causal_uno_cfg
    uno_spec = checkpoint_grid._CHECKPOINT_SPECS["u_no"]
    allowed = tuple(dict.fromkeys((*uno_spec.allowed_impl_versions, "isolated_icp_causal_response_v48")))
    checkpoint_grid._CHECKPOINT_SPECS["u_no"] = replace(uno_spec, allowed_impl_versions=allowed)
    _install_case_index_context()


def main(argv: list[str] | None = None) -> int:
    cli_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        config_path = Path(cli_argv[cli_argv.index("--config") + 1])
    except (ValueError, IndexError) as exc:
        raise ValueError("isolated v48 entry requires --config") from exc
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    benchmark = dict(payload.get("benchmark", payload))
    metadata = dict(benchmark.get("metadata", {}) or {})
    variant = str(metadata.get("v48_variant", ""))
    if not variant:
        raise ValueError("config metadata.v48_variant is required")
    if variant not in {"D0_formal_dimension", "E0_formal_sdf"}:
        profile_channels = tuple(metadata.get("experimental_profile_channels", CAUSAL_FEATURES))
        _install_causal_factory(profile_channels)
        aux_meta_path = ROOT / str(metadata["aux_target_metadata_path"])
        aux_meta = json.loads(aux_meta_path.read_text(encoding="utf-8"))
        batch_context.configure(ROOT / str(metadata["aux_target_path"]), aux_meta)
        _install_pair_training(benchmark)
    _install_preprocessing_reuse(benchmark, variant)
    from plasma_surrogate.cli.main import main as cli_main

    return int(cli_main(cli_argv))


if __name__ == "__main__":
    raise SystemExit(main())
