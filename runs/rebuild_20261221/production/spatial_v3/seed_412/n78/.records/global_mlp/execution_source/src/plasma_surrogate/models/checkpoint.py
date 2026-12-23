"""Persist effective model inputs and fitted state. Restore through the same constructors as training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO

import numpy as np

from plasma_surrogate.core.model_specs import get_model_spec, resolve_model_backend
from plasma_surrogate.models.deeponet.plasma_operator_torch import DeepONetPlasmaOperatorTorch
from plasma_surrogate.models.deeponet.pod_deeponet_torch import PODBasisBundle, PODField
from plasma_surrogate.models.factory import GRID_CONSTRUCTORS, build_model_from_name
from plasma_surrogate.models.heads.role_grouped import ROLE_GROUPED_OUTPUT_HEAD_MODELS


def _validate_checkpoint_extra_meta(extra_meta: dict[str, Any]) -> None:
    from plasma_surrogate.core.input_modes import input_mode_metadata_keys

    required = tuple(input_mode_metadata_keys())
    if not any(key in extra_meta for key in required):
        return
    missing = [key for key in required if key not in extra_meta]
    if missing:
        raise ValueError(f"checkpoint extra_meta missing required input-mode keys: {missing}")
    invalid: list[str] = []
    for key in required:
        value = extra_meta.get(key)
        if value is None:
            invalid.append(key)
            continue
        if isinstance(value, str) and not value.strip():
            invalid.append(key)
    if invalid:
        raise ValueError(f"checkpoint extra_meta has empty required input-mode keys: {invalid}")


def _make_checkpoint_meta(model: Any) -> dict[str, Any]:
    spec = get_model_spec(model.model_type)
    backend = resolve_model_backend(spec.name, model.backend)
    if spec.family == "deeponet_plasma":
        return {**model.to_meta(), "backend": backend}
    if not model.output_keys or len(model.output_keys) != model.out_channels:
        raise ValueError("checkpoint requires model.output_keys matching the output channels")

    if spec.name in GRID_CONSTRUCTORS:
        constructor, keys = GRID_CONSTRUCTORS[spec.name]
        if not isinstance(model, constructor):
            raise TypeError(f"{spec.name} checkpoint requires {constructor.__name__}")
        cfg = {key: getattr(model, key) for key in keys}
        cfg["rho_eff_head"] = model.with_rho_eff_head
        if spec.name in ROLE_GROUPED_OUTPUT_HEAD_MODELS:
            heads = dict(model.output_heads_effective)
            if model.target_groups_metadata:
                heads["target_groups"] = model.target_groups_metadata
            cfg["output_heads"] = heads
    else:
        cfg = dict(model.model_cfg)
        cfg.pop("backend", None)

    meta = {
        "model_type": spec.name, "backend": backend, "impl_version": model.impl_version,
        "model_cfg": cfg, "input_dim": model.input_dim, "grid_shape": list(model.grid_shape),
        "output_keys": model.output_keys, "out_channels": model.out_channels,
    }
    if spec.grid_torch:
        meta["input_feature_channels"] = model.input_feature_channels
    if isinstance(model, PODField):
        meta["basis_rank_by_var"] = model.basis_rank_by_var
    return meta


def _load_checkpoint_model(meta: dict[str, Any], state: dict[str, np.ndarray]) -> Any:
    spec = get_model_spec(meta["model_type"])
    resolve_model_backend(spec.name, meta["backend"])
    if spec.family == "deeponet_plasma":
        return DeepONetPlasmaOperatorTorch.from_meta(meta)
    keys = meta["output_keys"]
    if not keys or len(keys) != meta["out_channels"]:
        raise ValueError("checkpoint meta requires output_keys matching the output channels")
    cfg = meta["model_cfg"]
    basis = descriptor_stats = None
    if spec.family == "pod_deeponet" or spec.name == "coord_mlp_pod_residual":
        basis = PODBasisBundle.from_dicts(
            basis_by_var={key: state[f"torch::_pod_basis__{key}"] for key in keys},
            mean_by_var={key: state[f"torch::_pod_mean__{key}"] for key in keys},
            coeff_std_by_var={key: state[f"torch::_pod_coeff_std__{key}"] for key in keys},
            rank_by_var=meta["basis_rank_by_var"],
        )
        if spec.family == "pod_deeponet" and cfg["branch"]["descriptor"]["normalization"] == "train_zscore":
            descriptor_stats = {key: state[f"torch::_pod_descriptor_{key}"] for key in ("mean", "std")}

    model = build_model_from_name(
        model_name=spec.name, model_cfg=cfg, input_dim=meta["input_dim"],
        grid_shape=tuple(meta["grid_shape"]), out_channels=len(keys), output_keys=keys,
        unet_feature_channels=meta["input_feature_channels"] if spec.grid_torch else None,
        pod_basis_bundle=basis, pod_descriptor_normalization_stats=descriptor_stats,
    )
    if meta["impl_version"] != model.impl_version:
        raise ValueError(
            f"{spec.name} checkpoint impl_version={meta['impl_version']!r} conflicts with "
            f"the configured implementation {model.impl_version!r}"
        )
    return model


def _weights_digest(weights: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: weights.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _verify_weights(weights: BinaryIO, meta: dict[str, Any]) -> None:
    expected = meta["weights_sha256"]
    if _weights_digest(weights) != expected:
        raise ValueError("checkpoint weights.npz does not match meta.json")
    weights.seek(0)


def read_checkpoint_metadata(ckpt_dir: str | Path, *, verify_weights: bool = False) -> dict[str, Any]:
    ckpt_path = Path(ckpt_dir)
    with (ckpt_path / "meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    if verify_weights:
        with (ckpt_path / "weights.npz").open("rb") as weights:
            _verify_weights(weights, meta)
    return meta


def save_checkpoint(
    model: Any,
    ckpt_dir: str | Path,
    *,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    ckpt_path = Path(ckpt_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)

    meta = _make_checkpoint_meta(model)
    if extra_meta:
        _validate_checkpoint_extra_meta(dict(extra_meta))
        overlap = sorted(set(meta.keys()) & set(extra_meta.keys()))
        if overlap:
            raise ValueError(f"checkpoint extra_meta overlaps with model meta keys: {overlap}")
        meta = {**meta, **dict(extra_meta)}

    state = model.state_dict_numpy()
    with TemporaryDirectory(dir=ckpt_path) as temporary_dir:
        weights_path = Path(temporary_dir) / "weights.npz"
        meta_path = Path(temporary_dir) / "meta.json"
        np.savez_compressed(weights_path, **state)
        with weights_path.open("rb") as weights:
            meta["weights_sha256"] = _weights_digest(weights)
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, allow_nan=False)
        weights_path.replace(ckpt_path / "weights.npz")
        meta_path.replace(ckpt_path / "meta.json")
    return ckpt_path


def load_checkpoint(ckpt_dir: str | Path, *, metadata: dict[str, Any] | None = None) -> Any:
    ckpt_path = Path(ckpt_dir)
    meta = read_checkpoint_metadata(ckpt_path) if metadata is None else metadata
    with (ckpt_path / "weights.npz").open("rb") as weights_file:
        _verify_weights(weights_file, meta)
        with np.load(weights_file) as weights:
            state = dict(weights)
            model = _load_checkpoint_model(meta, state)
            model.load_state_dict_numpy(state)
    return model
