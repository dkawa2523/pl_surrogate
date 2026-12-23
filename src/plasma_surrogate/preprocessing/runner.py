"""Preprocessing runner for split/scaler/sampling artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from plasma_surrogate.core.task_spec import GridSpec, TaskSpec, build_grid_metadata

from plasma_surrogate.core.artifact_store import ArtifactStore
from plasma_surrogate.core.cond_utils import build_cond_matrix_with_axis
from plasma_surrogate.core.deeponet_contract import deeponet_task_hash
from plasma_surrogate.core.input_modes import (
    DESCRIPTOR_PROFILE_KEY,
    GEOMETRY_PROVIDER_MODE_EFFECTIVE_KEY,
    INPUT_MODE_EFFECTIVE_KEY,
    STRUCTURE_FEATURE_PROFILE_EFFECTIVE_KEY,
    TABLE_ONLY,
    TABLE_PLUS_STRUCTURE,
    attach_runtime_schema_hashes,
    build_input_mode_effective_metadata,
    build_runtime_schema_hashes,
)
from plasma_surrogate.core.target_roles import build_target_role_schema
from plasma_surrogate.data.geometry_context import GeometryContext
from plasma_surrogate.data.geometry_provider import build_geometry_provider
from plasma_surrogate.data.grid_fields import assemble_grid_targets, grid_target_names
from plasma_surrogate.features.structure_feature_registry import (
    PART_SDF_SUMMARY_CHANNELS,
    resolve_spatial_channels_for_feature_profile,
    validate_coord_feature_channels,
)
from plasma_surrogate.features.structure_descriptors import (
    build_case_structure_descriptor,
    build_structure_descriptor,
)
from plasma_surrogate.features.geometry_feature_store import geometry_source_hash, hash_array, hash_json
from plasma_surrogate.preprocessing.case_structure import (
    build_case_domain_maps,
    build_case_structure_feature_maps,
    load_case_structure_npz,
    resolve_case_input_fields,
    split_case_spatial_channels,
)
from plasma_surrogate.preprocessing.sampling import (
    build_deeponet_indices,
    build_flattened_coords,
    build_training_temporal_pairs,
)
from plasma_surrogate.preprocessing.scalers import Scaler, TransformBundle, fit_scalers_train_only
from plasma_surrogate.preprocessing.schema import AxisSchema, CondSchema
from plasma_surrogate.preprocessing.split_plan import SPLIT_NAMES, SplitPlan, SplitPlanBuilder, resolve_fit_split
from plasma_surrogate.preprocessing.spatial_features import (
    apply_distance_transform,
    coil_proximity_map,
    derive_geom_feature_maps,
    resolve_distance_transform_cfg,
    resolve_distance_transform_effective,
)


def _is_mask_like_channel(name: str) -> bool:
    return str(name).startswith("mask_") or str(name) in {
        "coil_proximity",
        # Mean-reduced equal-strength source is bounded in [0, 1].  Keeping
        # that physical range avoids the very large z-scores produced when a
        # sparse coil field is fitted only on plasma/boundary pixels.
        "part_source_mean",
        "part_second_proximity",
        "part_competition",
        "solid_proximity",
    }


def _load_case_structure_npz(
    case: dict[str, Any],
    *,
    shape: tuple[int, int],
    require_mask_plasma: bool = True,
    case_input_fields: tuple[str, ...] = (),
) -> dict[str, np.ndarray]:
    raw_path = case.get("structure_npz")
    if raw_path is None:
        raise ValueError(
            "case-specific structure feature profiles require "
            "dataset rows with structure_npz_column"
        )
    return load_case_structure_npz(
        str(raw_path),
        shape=shape,
        require_mask_plasma=require_mask_plasma,
        case_id=str(case.get("case_id")) if case.get("case_id") is not None else None,
        case_input_fields=case_input_fields,
    )


def _spatial_fit_mask(
    mask_plasma: np.ndarray,
    signed_distance: np.ndarray,
    *,
    scope: str,
    band: float,
) -> np.ndarray:
    if scope == "plasma_only":
        return mask_plasma > 0.5
    if scope == "plasma_plus_band":
        return signed_distance >= -band
    return np.ones_like(mask_plasma, dtype=bool)


def _build_split_spatial_feature_packs(
    *,
    cases: list[dict[str, Any]],
    channels: list[str],
    coord_rows: np.ndarray,
    shape: tuple[int, int],
    coil_tau: float,
    case_varying_domain: bool = False,
    case_input_fields: dict[str, str] | None = None,
    base_mask_plasma: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    field_names = tuple(case_input_fields or {})
    feature_profile, static_channels, case_channels = split_case_spatial_channels(
        channels, case_varying_domain=case_varying_domain, case_input_fields=field_names
    )

    static_map: dict[str, np.ndarray] | None = None
    case_data = np.empty((len(cases), len(case_channels), *shape), dtype=np.float32)
    if not np.isfinite(coil_tau) or coil_tau <= 0:
        raise ValueError("preprocessing.coord_features.coil_proximity_tau_fixed must be finite and > 0")
    for idx, case in enumerate(cases):
        structure = _load_case_structure_npz(
            case, shape=shape, case_input_fields=field_names,
            require_mask_plasma=case_varying_domain,
        )
        mask_plasma = structure.get("mask_plasma", base_mask_plasma)
        if mask_plasma is None:
            raise ValueError("Spatial features require the case domain or shared base mask")
        domain_maps = build_case_domain_maps(mask_plasma, coord_rows)
        if case_varying_domain and not np.any(mask_plasma > 0.5):
            raise ValueError(f"case_varying_domain requires a nonempty mask_plasma for case={case.get('case_id')!r}")
        if static_map is None:
            static_map = {name: domain_maps[name] for name in static_channels}
        else:
            changed = [
                name for name in static_channels if not np.array_equal(domain_maps[name], static_map[name])
            ]
            if changed:
                raise ValueError(
                    f"{feature_profile} compact packs require fixed static geometry features; "
                    f"case={case.get('case_id')} changed={changed}"
                )

        fmap = build_case_structure_feature_maps(
            structure,
            case_channels,
            feature_profile=feature_profile,
            case_id=str(case.get("case_id")) if case.get("case_id") is not None else None,
            domain_maps=domain_maps if case_varying_domain else None,
            case_input_fields=field_names,
        )
        if "coil_proximity" in case_channels:
            fmap["coil_proximity"] = coil_proximity_map(fmap["distance_coil"], coil_tau)
        for column, name in enumerate(case_channels):
            case_data[idx, column] = fmap[name]
    if static_map is None:
        raise ValueError("cannot build compact spatial pack from empty cases")
    static_data = np.empty((len(static_channels), *shape), dtype=np.float32)
    for column, name in enumerate(static_channels):
        static_data[column] = static_map[name]
    if not np.all(np.isfinite(static_data)) or not np.all(np.isfinite(case_data)):
        raise ValueError("compact case spatial feature packs contain non-finite values")
    channel_stats: dict[str, dict[str, Any]] = {}
    for channel_idx, name in enumerate(static_channels):
        values = np.asarray(static_data[channel_idx], dtype=np.float32)
        channel_stats[name] = {
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "case_varying": False,
        }
    for channel_idx, name in enumerate(case_channels):
        values = np.asarray(case_data[:, channel_idx], dtype=np.float32)
        channel_stats[name] = {
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "case_varying": bool(
                int(values.shape[0]) > 1
                and any(not np.array_equal(values[0], values[idx]) for idx in range(1, int(values.shape[0])))
            ),
        }
    for name in {"boundary_band", "solid_proximity", "coil_proximity"} & set(channel_stats):
        stats = channel_stats[name]
        if float(stats["min"]) < -1.0e-6 or float(stats["max"]) > 1.0 + 1.0e-6:
            raise ValueError(f"bounded spatial feature {name!r} must lie in [0,1]; got={stats}")
    meta = {
        "case_ids": [str(c["case_id"]) for c in cases],
        "feature_profile": feature_profile,
        "logical_channels": list(channels),
        "static_channels": list(static_channels),
        "case_channels": list(case_channels),
        "static_shape": [int(v) for v in static_data.shape],
        "case_shape": [int(v) for v in case_data.shape],
        "logical_shape": [int(len(cases)), int(len(channels)), int(shape[0]), int(shape[1])],
        "storage": "split_static_case",
        "case_feature_varies": any(stats["case_varying"] for stats in channel_stats.values()),
        "channel_stats": channel_stats,
    }
    if case_varying_domain:
        meta["case_varying_domain"] = True
    if case_input_fields:
        meta["case_input_fields"] = case_input_fields
    if "coil_proximity" in case_channels:
        meta["coil_proximity_tau"] = coil_tau
        meta["coil_proximity_tau_source"] = "fixed_nonlearned"
    return static_data, case_data, meta


@dataclass
class PreprocessOutput:
    split: dict[str, list[str]]
    hashes: dict[str, str]


def _fit_scope(cfg: dict[str, Any], section: str, default_mask: str) -> tuple[str, str, float]:
    prefix = f"preprocessing.coord_features.{section}"
    scope = str(cfg.get("fit_scope", "train_split")).strip().lower()
    mask = str(cfg.get("mask_scope", default_mask)).strip().lower()
    band = float(cfg.get("chamber_band_px", 2.0))
    if scope not in {"train_split", "all"}:
        raise ValueError(f"{prefix}.fit_scope must be one of: train_split, all")
    if mask not in {"all", "plasma_only", "plasma_plus_band"}:
        raise ValueError(f"{prefix}.mask_scope must be one of: all, plasma_only, plasma_plus_band")
    if not np.isfinite(band) or band < 0:
        raise ValueError(f"{prefix}.chamber_band_px must be finite and >= 0")
    return scope, mask, band


def _percentile(raw: float, *, key: str) -> float:
    if 0.0 < raw <= 1.0:
        return raw * 100.0
    if 1.0 < raw <= 100.0:
        return raw
    raise ValueError(f"preprocessing.coord_features.distance_transform_stats.{key} must be in (0,1] or (1,100]")


def _coord_range(rows: np.ndarray) -> dict[str, list[float]]:
    return {
        axis: [float(np.min(column)), float(np.max(column))]
        for axis, column in zip(("x", "y"), rows.T)
    }


def allows_full_domain_geometry(
    cfg: dict[str, Any], *, feature_profile: str = "none", descriptor_profile: str = "none"
) -> bool:
    """Whether preprocessing only needs a declared full-grid coordinate support."""
    scalers = dict(cfg.get("scalers", {}))
    transforms = dict(scalers.get("target_transforms", {}))
    fit_default = str(scalers.get("y_fit_policy", "all"))
    if descriptor_profile != "none" or not transforms or any(
        str(dict(spec).get("fit_scope", fit_default)) != "all" for spec in transforms.values()
    ):
        return False
    features = dict(cfg.get("coord_features", {}))
    if not bool(features.get("enabled", False)):
        return True
    if bool(features.get("case_varying_domain", False)):
        return False
    channels = features.get("channels")
    if channels is None:
        profile = features.get("channels_from_profile", feature_profile)
        channels = resolve_spatial_channels_for_feature_profile(profile) if profile != "none" else tuple(dict(features.get("case_input_fields", {})))
    domain_channels = {"mask_plasma", "distance_signed", "distance_any", "normal_x", "normal_y", "curvature_proxy", "boundary_band"}
    if set(channels).intersection(domain_channels):
        return False
    for section in ("scaling", "distance_transform_stats"):
        if dict(features.get(section, {})).get("mask_scope") in {"plasma_only", "plasma_plus_band"}:
            return False
    return True


class PreprocessRunner:
    """Preprocessing runner that writes the shared mainline artifacts."""

    def __init__(
        self,
        cfg: dict[str, Any],
        output_dir: str | Path,
        *,
        runtime_cfg: dict[str, Any] | None = None,
        coord_distance_transform_cfg: dict[str, Any] | None = None,
    ):
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.store = ArtifactStore(self.output_dir)
        self.coord_distance_transform_cfg = resolve_distance_transform_cfg(coord_distance_transform_cfg)
        self.runtime_input_mode_meta = build_input_mode_effective_metadata({"runtime": runtime_cfg or {}})
        self.input_mode_effective = self.runtime_input_mode_meta[INPUT_MODE_EFFECTIVE_KEY]
        self.feature_profile = self.runtime_input_mode_meta[STRUCTURE_FEATURE_PROFILE_EFFECTIVE_KEY]
        self.descriptor_profile = self.runtime_input_mode_meta.get(DESCRIPTOR_PROFILE_KEY, "none")
        self._validate_table_only_contract()

    @staticmethod
    def _coord_feature_usage(coord_features_cfg: dict[str, Any]) -> str:
        usage = str(coord_features_cfg.get("usage", "model_input")).strip().lower()
        if usage not in {"model_input", "supervision_only"}:
            raise ValueError(
                "preprocessing.coord_features.usage must be one of: "
                "model_input, supervision_only"
            )
        return usage

    def _validate_table_only_contract(self) -> None:
        if self.input_mode_effective != TABLE_ONLY:
            return
        coord_features_cfg = dict(self.cfg.get("coord_features", {}))
        usage = self._coord_feature_usage(coord_features_cfg)
        channels_from_profile = str(coord_features_cfg.get("channels_from_profile", "")).strip().lower()
        if channels_from_profile and usage != "supervision_only":
            raise ValueError(
                "runtime.input_mode=table_only allows preprocessing.coord_features.channels_from_profile "
                "only when usage=supervision_only"
            )
        if usage == "supervision_only" and not (channels_from_profile or coord_features_cfg.get("channels")):
            raise ValueError(
                "preprocessing.coord_features.usage=supervision_only requires channels or channels_from_profile"
            )
        if usage == "supervision_only" and not bool(coord_features_cfg.get("enabled", False)):
            raise ValueError(
                "preprocessing.coord_features.usage=supervision_only requires enabled=true"
            )

    def _build_descriptor_artifact(
        self,
        *,
        geom: Any,
        descriptor_profile: str,
        cases: list[dict[str, Any]],
    ) -> dict[str, Any]:
        case_structure_flags = [case.get("structure_npz") is not None for case in cases]
        case_specific = any(case_structure_flags)
        if case_specific and not all(case_structure_flags):
            missing = [str(case.get("case_id")) for case, present in zip(cases, case_structure_flags) if not present]
            raise ValueError(
                "case-specific structure descriptor requires structure_npz for every case; "
                f"missing_cases={missing[:8]}"
            )
        if case_specific:
            shape = geom.mask_plasma.shape
            case_descriptors = []
            case_ids: list[str] = []
            for case in cases:
                case_id = str(case.get("case_id"))
                structure = _load_case_structure_npz(case, shape=shape)
                case_descriptor = build_case_structure_descriptor(
                    descriptor_profile,
                    geom,
                    structure,
                    case_id=case_id,
                    expected_feature_names=case_descriptors[0].feature_names if case_descriptors else None,
                )
                case_descriptors.append(case_descriptor)
                case_ids.append(case_id)
            descriptor = case_descriptors[0]
            payload = descriptor.to_npz_payload()
            meta_payload = descriptor.to_meta_dict()
            vectors = np.stack(
                [np.asarray(item.vector, dtype=np.float32) for item in case_descriptors],
                axis=0,
            ).astype(np.float32)
            if vectors.shape != (len(cases), int(descriptor.vector.shape[0])):
                raise RuntimeError(
                    "case-specific structure descriptor matrix shape mismatch: "
                    f"got={vectors.shape}, expected={(len(cases), int(descriptor.vector.shape[0]))}"
                )
            if len(set(case_ids)) != len(case_ids):
                raise ValueError("case-specific structure descriptor case_ids must be unique")
            payload.update(
                {
                    "vectors": vectors,
                    "case_ids": np.asarray(case_ids, dtype=str),
                    "n_parts_by_case": np.asarray(
                        [int(item.n_parts) for item in case_descriptors], dtype=np.int64
                    ),
                    "n_part_slots_by_case": np.asarray(
                        [int(item.n_part_slots) for item in case_descriptors], dtype=np.int64
                    ),
                }
            )
            active_counts = [int(item.n_parts) for item in case_descriptors]
            slot_counts = [int(item.n_part_slots) for item in case_descriptors]
            meta_payload.update(
                {
                    "case_specific": True,
                    "coord_grid_hash": hash_array(geom.coord_grid),
                    "case_count": int(len(case_ids)),
                    "case_ids": case_ids,
                    "row_order": "dataset_case_order",
                    "n_parts_by_case_min": int(min(active_counts)),
                    "n_parts_by_case_max": int(max(active_counts)),
                    "n_part_slots_by_case": sorted(set(slot_counts)),
                }
            )
        else:
            descriptor = build_structure_descriptor(descriptor_profile, geom)
            payload = descriptor.to_npz_payload()
            meta_payload = descriptor.to_meta_dict()
            meta_payload.update(
                {
                    "case_specific": False,
                    "case_count": 0,
                    "case_ids": [],
                    "row_order": "static_provider_geometry",
                }
            )
        pack_rel = "features/structure_descriptor_pack.npz"
        meta_rel = self._save_pack(pack_rel, meta_payload, **payload)
        return {
            "structure_descriptor_pack_path": pack_rel,
            "structure_descriptor_pack_meta_path": meta_rel,
            "structure_descriptor_dim": int(meta_payload["descriptor_dim"]),
            "structure_descriptor_n_parts": int(meta_payload["n_parts"]),
            "structure_descriptor_n_part_slots": int(meta_payload["n_part_slots"]),
            "structure_descriptor_case_specific": bool(meta_payload["case_specific"]),
            "structure_descriptor_case_count": int(meta_payload["case_count"]),
        }

    def _resolve_coord_feature_channels(self, coord_features_cfg: dict[str, Any]) -> list[str]:
        usage = self._coord_feature_usage(coord_features_cfg)
        explicit = coord_features_cfg.get("channels")
        declared_fields = coord_features_cfg.get("case_input_fields", {})
        field_names = tuple(declared_fields) if isinstance(declared_fields, dict) else ()
        if explicit is not None:
            if "channels_from_profile" in coord_features_cfg:
                raise ValueError("preprocessing.coord_features must choose channels or channels_from_profile")
            return list(validate_coord_feature_channels(explicit, case_input_fields=field_names))
        if self.input_mode_effective == TABLE_PLUS_STRUCTURE:
            runtime_profile = self.feature_profile
            channels_from_profile = str(coord_features_cfg.get("channels_from_profile", "")).strip().lower()
            if channels_from_profile and channels_from_profile != runtime_profile:
                raise ValueError(
                    "preprocessing.coord_features.channels_from_profile must match runtime.structure.feature_profile "
                    f"for table_plus_structure: expected={runtime_profile!r}, got={channels_from_profile!r}"
                )
            if runtime_profile != "none":
                return list(resolve_spatial_channels_for_feature_profile(runtime_profile))
            if bool(coord_features_cfg.get("enabled", False)) and field_names:
                return list(field_names)
            if bool(coord_features_cfg.get("enabled", False)):
                raise ValueError("preprocessing.coord_features requires channels or a runtime.structure.feature_profile")
            return ["x", "y"]

        if usage == "supervision_only":
            profile = str(coord_features_cfg.get("channels_from_profile", "")).strip().lower()
            if not profile:
                raise ValueError(
                    "preprocessing.coord_features.usage=supervision_only requires channels_from_profile"
                )
            return list(resolve_spatial_channels_for_feature_profile(profile))

        coord_feature_channels_raw = coord_features_cfg.get(
            "channels",
            ["x", "y", "distance_signed", "distance_any", "mask_plasma"],
        )
        return list(validate_coord_feature_channels(coord_feature_channels_raw))

    def _save_split_artifacts(self, plan: SplitPlan) -> None:
        # Remove stale memberships when reusing the same run directory.
        payloads = {**plan.memberships, "structure_holdout_meta": plan.structure_holdout_meta}
        for name in (*SPLIT_NAMES, "structure_holdout_meta", "interp_marginal", "interp_overlap"):
            path = f"split/split_{name}_v1.json"
            if payloads.get(name):
                self.store.save_json(path, payloads[name])
            else:
                (self.store.root / path).unlink(missing_ok=True)

    def _save_transform_bundle(
        self, name: str, transforms: TransformBundle, train_ids: list[str], active: np.ndarray,
        conditions: np.ndarray, order: list[str],
    ) -> None:
        # The optimization bounds must come from this checkpoint's training rows.
        stats = {
            key: {
                "mean": float(np.mean(col)),
                "std": float(np.std(col)),
                "min": float(np.min(col)),
                "max": float(np.max(col)),
            }
            for key, col in zip(order, conditions.T)
        }
        root = f"scalers/by_split/{name}"
        self.store.save_json(f"{root}/cond_scaler.json", {
            **transforms.cond_scaler.to_dict(),
            "cond_dim": transforms.cond_dim,
            "cond_stats": stats,
            "fit_split": name,
            "fit_train_case_count": len(train_ids),
            "fit_train_case_ids_hash": hash_json({"case_ids": sorted(train_ids)}),
            "mask_applied": transforms.mask_applied,
            "mask_active_ratio": float(np.mean(active > 0.5)),
            "target_transforms": transforms.target_transforms,
            "fit_policy": transforms.fit_policy,
        })
        self.store.save_json(f"{root}/y_scalers.json", {
            key: value.to_dict() for key, value in transforms.y_scalers.items()
        })

    def _save_pack(self, path: str, meta: dict[str, Any], **arrays: np.ndarray) -> str:
        self.store.save_npz(path, **arrays)
        pack = Path(path)
        meta_path = str(pack.with_name(f"{pack.stem}_meta.json"))
        self.store.save_json(meta_path, meta)
        return meta_path

    def _prepare_spatial_features(
        self,
        cases: list[dict[str, Any]],
        geom: GeometryContext,
        coord_rows: np.ndarray,
        distance_signed: np.ndarray,
        train_by_split: dict[str, np.ndarray],
        fit_split: str,
    ) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
        """Build shared or case maps once. Fit only the requested splits from those raw maps."""
        cfg = dict(self.cfg.get("coord_features", {}))
        enabled = bool(cfg.get("enabled", False))
        scaling = dict(cfg.get("scaling", {}))
        scaling_enabled = bool(scaling.get("enabled", False))
        default_mode = str(scaling.get("mode", "zscore")).strip().lower()
        if default_mode not in {"none", "zscore", "minmax"}:
            raise ValueError("preprocessing.coord_features.scaling.mode must be one of: none, zscore, minmax")
        default_mask = "all" if geom.domain_kind == "all_domain" else "plasma_plus_band"
        fit_scope, mask_scope, band = _fit_scope(scaling, "scaling", default_mask)
        channels = self._resolve_coord_feature_channels(cfg)
        case_input_fields = resolve_case_input_fields(cfg.get("case_input_fields", {}))
        if case_input_fields:
            if (
                not enabled
                or self.input_mode_effective != TABLE_PLUS_STRUCTURE
                or self._coord_feature_usage(cfg) != "model_input"
            ):
                raise ValueError("preprocessing.coord_features.case_input_fields requires enabled table_plus_structure model inputs")
            if scaling_enabled and fit_scope != "train_split":
                raise ValueError("preprocessing.coord_features.case_input_fields requires scaling.fit_scope=train_split")
            channels.extend(name for name in case_input_fields if name not in channels)
        raw_channel_modes = scaling.get("channel_modes", {})
        if not isinstance(raw_channel_modes, dict):
            raise ValueError("preprocessing.coord_features.scaling.channel_modes must be a mapping")
        if raw_channel_modes and not (enabled and scaling_enabled):
            raise ValueError("preprocessing.coord_features.scaling.channel_modes requires enabled features and scaling")
        channel_modes = {}
        for name, value in raw_channel_modes.items():
            if name not in channels:
                raise ValueError(f"preprocessing.coord_features.scaling.channel_modes contains unused channel {name!r}")
            mode = str(value).strip().lower()
            if not isinstance(value, str) or mode not in {"none", "zscore", "minmax"}:
                raise ValueError(
                    f"preprocessing.coord_features.scaling.channel_modes[{name!r}] must be none, zscore, or minmax"
                )
            channel_modes[name] = mode
        feature_scaler_modes = {
            name: channel_modes.get(name, "none" if _is_mask_like_channel(name) else default_mode)
            for name in channels
        }
        scaler_mode_label = default_mode
        if channel_modes:
            if all(mode == "none" for mode in feature_scaler_modes.values()):
                scaler_mode_label = "none"
            elif scaler_mode_label == "none":
                scaler_mode_label = "custom"

        varying = cfg.get("case_varying_domain", False)
        if not isinstance(varying, bool):
            raise ValueError("preprocessing.coord_features.case_varying_domain must be a boolean")
        has_structure = any(case.get("structure_npz") is not None for case in cases)
        use_case_features = enabled and has_structure and (
            self.input_mode_effective == TABLE_PLUS_STRUCTURE or self._coord_feature_usage(cfg) == "supervision_only"
        )
        if case_input_fields and not has_structure:
            raise ValueError("preprocessing.coord_features.case_input_fields requires dataset rows with structure_npz_column")
        if varying and not use_case_features:
            raise ValueError(
                "preprocessing.coord_features.case_varying_domain requires enabled compact grid features "
                "and dataset rows with structure_npz_column"
            )
        shape = geom.mask_plasma.shape
        coord_path = static_path = case_path = static_meta_path = case_meta_path = ""
        coord_meta = {}
        case_meta = {}
        scaling_meta = {"enabled": scaling_enabled, "mode": scaler_mode_label}
        if use_case_features and (varying or case_input_fields or split_case_spatial_channels(channels)[2]):
            static, by_case, case_meta = _build_split_spatial_feature_packs(
                cases=cases, channels=channels, coord_rows=coord_rows, shape=shape,
                coil_tau=float(cfg.get("coil_proximity_tau_fixed", max(shape))),
                case_varying_domain=varying,
                case_input_fields=case_input_fields,
                base_mask_plasma=geom.mask_plasma,
            )
            if cfg.get("require_case_variation") and not case_meta["case_feature_varies"]:
                raise ValueError(
                    "preprocessing.coord_features.require_case_variation=true but all case-specific "
                    "structure feature maps are identical; verify structure_npz routing and source geometry"
                )
            case_meta["scaling"] = {**scaling_meta, "fit_scope": fit_scope, "mask_scope": mask_scope}
            static_path = str(cfg.get("static_output", "features/static_spatial_feature_pack.npz"))
            case_path = str(cfg.get("case_structure_output", "features/case_structure_feature_pack.npz"))
            static_meta_path = self._save_pack(
                static_path, case_meta, data=static, channels=np.asarray(case_meta["static_channels"]),
            )
            case_meta_path = self._save_pack(
                case_path, case_meta, data=by_case, channels=np.asarray(case_meta["case_channels"]),
                case_ids=np.asarray(case_meta["case_ids"]),
            )
            maps = dict(zip(case_meta["static_channels"], static))
            maps.update({name: by_case[:, i] for i, name in enumerate(case_meta["case_channels"])})
        else:
            parts = geom.regions.get("part_mask_stack") if set(channels).intersection(PART_SDF_SUMMARY_CHANNELS) else None
            raw_maps = derive_geom_feature_maps(
                coord_xy=coord_rows,
                distance_signed=distance_signed,
                distance_any=geom.distance_any,
                mask_plasma=geom.mask_plasma,
                h=shape[0], w=shape[1],
                part_mask_stack=parts,
            )
            maps = {name: array.reshape(shape) for name, array in raw_maps.items()}
            missing = [name for name in channels if name not in maps]
            if missing:
                raise ValueError(
                    "preprocessing.coord_features requested channels that are unavailable for the current geometry: "
                    f"{missing}"
                )
            if enabled:
                coord_path = str(cfg.get("output", "features/coord_feature_pack.npz"))
                data = np.stack([maps[name] for name in channels])
                coord_meta = {
                    "enabled": True,
                    "channels": channels,
                    "shape": list(data.shape),
                    "coord_source": geom.coord_source,
                    "scaling": scaling_meta,
                }
                self._save_pack(coord_path, coord_meta, data=data, channels=np.asarray(channels))

        fit = {**scaling_meta, "fit_scope": fit_scope, "mask_scope": mask_scope, "chamber_band_px": band}
        stats = self._fit_spatial_transforms(
            maps, case_meta, feature_scaler_modes, fit, train_by_split, fit_split, default_mask,
        )
        schemas = {
            "coord_feature_pack_meta": coord_meta,
            "static_spatial_feature_pack_meta": case_meta,
            "case_structure_feature_pack_meta": case_meta,
        }
        report = {
            "coord_features_enabled": enabled,
            "coord_feature_channels": channels,
            "coord_feature_pack_path": coord_path,
            "coord_feature_scaling_enabled": scaling_enabled,
            "coord_feature_scaling_mode": scaler_mode_label,
            "case_spatial_pack_used": bool(case_meta),
            "case_spatial_feature_storage": case_meta.get("storage", ""),
            "case_spatial_feature_shape": case_meta.get("logical_shape", []),
            "static_spatial_feature_pack_path": static_path,
            "static_spatial_feature_pack_meta_path": static_meta_path,
            "static_spatial_feature_shape": case_meta.get("static_shape", []),
            "case_structure_feature_pack_path": case_path,
            "case_structure_feature_pack_meta_path": case_meta_path,
            "case_structure_feature_shape": case_meta.get("case_shape", []),
            "distance_transform_stats_path": f"scalers/by_split/{fit_split}/distance_transform_stats.json",
            "distance_transform_stats_enabled": stats["enabled"],
            "distance_transform_tau_auto": {k: stats[k] for k in ("signed_tanh_tau_auto", "proximity_tau_auto")},
            "distance_transform_quantiles": {k: stats[k] for k in ("signed_quantile", "proximity_quantile")},
        }
        return maps["mask_plasma"], schemas, report

    def _fit_spatial_transforms(
        self,
        maps: dict[str, np.ndarray],
        case_meta: dict[str, Any],
        modes: dict[str, str],
        scaling: dict[str, Any],
        train_by_split: dict[str, np.ndarray],
        fit_split: str,
        default_mask: str,
    ) -> dict[str, Any]:
        """Fit distances and post-transform scaling on the actual shared or per-case support."""
        cfg = dict(self.cfg.get("coord_features", {}).get("distance_transform_stats", {}))
        scope, mask_scope, band = _fit_scope(cfg, "distance_transform_stats", default_mask)
        signed_q = float(cfg.get("signed_quantile", 0.75))
        proximity_q = float(cfg.get("proximity_quantile", 0.50))
        signed_pct = _percentile(signed_q, key="signed_quantile")
        proximity_pct = _percentile(proximity_q, key="proximity_quantile")
        varying = case_meta.get("case_varying_domain", False)
        if varying:
            scope = "train_split"
        scaler_scope = "train_split" if case_meta else scaling["fit_scope"]
        scaler_mask = scaling["mask_scope"] if varying or scaling["fit_scope"] != "all" else "all"
        stats_scope = mask_scope if case_meta or scope != "all" else "all"
        fixed_stats = None

        for split, indices in train_by_split.items():
            def selected(name: str) -> np.ndarray:
                values = maps[name]
                return values[indices] if values.ndim == 3 else values

            mask = selected("mask_plasma")
            signed = selected("distance_signed")
            if fixed_stats is None:
                active = _spatial_fit_mask(mask, signed, scope=stats_scope, band=band)
                if not np.any(active):
                    raise ValueError("preprocessing.coord_features.distance_transform_stats fit mask is empty")
                signed_tau = float(max(np.percentile(np.abs(signed[active]), signed_pct), 1e-3))
                proximity_tau = float(max(np.percentile(selected("distance_any")[active], proximity_pct), 1e-3))
                stats = {
                    "enabled": bool(cfg.get("enabled", False)),
                    "fit_scope": scope,
                    "mask_scope": mask_scope,
                    "chamber_band_px": band,
                    "signed_quantile": signed_q,
                    "proximity_quantile": proximity_q,
                    "signed_tanh_tau_auto": signed_tau,
                    "proximity_tau_auto": proximity_tau,
                }
                if case_meta:
                    stats["coil_proximity_tau"] = case_meta.get("coil_proximity_tau", proximity_tau)
                    stats["source"] = "case_structure_feature_pack" if varying else "static_spatial_feature_pack"
                if not varying:
                    fixed_stats = stats
            else:
                stats = fixed_stats
            if split == fit_split:
                primary_stats = stats

            fit_mask = _spatial_fit_mask(mask, signed, scope=scaler_mask, band=scaling["chamber_band_px"])
            if not np.any(fit_mask):
                raise ValueError("coord feature scaler fit mask is empty")
            transform, source = resolve_distance_transform_effective(self.coord_distance_transform_cfg, stats=stats)
            fitted = {}
            for name, mode in modes.items():
                if not scaling["enabled"] or mode == "none":
                    fitted[name] = {"type": "none"}
                    continue
                values, active = np.broadcast_arrays(selected(name), fit_mask)
                transformed, _ = apply_distance_transform(values[active, None], channels=[name], cfg=transform)
                fitted[name] = Scaler.fit(mode, transformed).to_dict()
            root = f"scalers/by_split/{split}"
            membership = {"fit_split": split, "fit_train_case_count": len(indices)}
            self.store.save_json(f"{root}/distance_transform_stats.json", {**stats, **membership, "train_only": True})
            self.store.save_json(f"{root}/coord_feature_scaler.json", {
                **scaling,
                **membership,
                "contract_version": 3,
                "input_space": "post_distance_transform",
                "distance_transform_effective": transform,
                "distance_transform_source": source,
                "fit_scope": scaler_scope,
                "fit_scope_configured": scaling["fit_scope"],
                "train_only": scaler_scope == "train_split",
                "channels": fitted,
            })
        return primary_stats

    def _save_deeponet_sampling(
        self, geom: GeometryContext, grid_spec: dict[str, Any],
    ) -> tuple[dict[str, str], dict[str, Any]]:
        sampling_cfg = self.cfg.get("sampling", {})
        if not isinstance(sampling_cfg, dict):
            raise ValueError("preprocessing.sampling must be a mapping")
        if unknown := set(sampling_cfg) - {"deeponet"}:
            raise ValueError(f"preprocessing.sampling has unsupported settings: {sorted(unknown)}")
        cfg = sampling_cfg.get("deeponet", {})
        tasks = {"default": cfg} if cfg.get("enabled", False) else {}
        tasks.update({str(name): task for name, task in cfg.get("tasks", {}).items()})
        manifest = "sampling/deeponet/task_hashes.json"
        if not tasks:
            (self.output_dir / manifest).unlink(missing_ok=True)
            return {}, {}

        h, w = geom.mask_plasma.shape
        primary_task = next(
            (name for name in ("default", "poisson_head", "boundary_operator") if name in tasks), min(tasks)
        )
        primary_meta = {}
        hashes = {}
        for name, task in sorted(tasks.items()):
            if not name.strip() or name in {".", ".."} or Path(name).name != name:
                raise ValueError(f"sampling.deeponet.tasks requires a task name, got {name!r}")
            path = "sampling.deeponet" if task is cfg else f"sampling.deeponet.tasks.{name}"
            if not isinstance(task, dict):
                raise ValueError(f"{path} must be a mapping")
            order = str(task.get("flatten_order", "C"))
            if order not in {"C", "F"}:
                raise ValueError(f"{path}.flatten_order must be 'C' or 'F'")
            if task.get("strategy", "uniform_fixed") != "uniform_fixed":
                raise ValueError(f"{path}.strategy must be uniform_fixed, got {task['strategy']!r}")
            sampling = {
                "n_sensors": int(task.get("n_sensors", 32)),
                "n_queries": int(task.get("n_queries", 64)),
                "seed": int(task.get("seed", 0)),
            }
            indices = build_deeponet_indices(n_points=h * w, **sampling)
            payload = {
                "sensor_indices": indices["sensor_indices"].tolist(),
                "query_indices": indices["query_indices"].tolist(),
                "seed": sampling["seed"],
                "strategy": "uniform_fixed",
            }
            meta = {
                "flatten_order": order,
                "grid_shape": [h, w],
                "n_points": h * w,
                "coord_system": grid_spec["coord_system"],
                "coord_source": grid_spec["coord_source"],
                "task": name,
                "sampling_spec": {**sampling, "strategy": "uniform_fixed"},
            }
            if name == "boundary_operator" or "primary_qoi_key" in task:
                payload["primary_qoi_key"] = str(task.get("primary_qoi_key", "Gamma_i"))
            if name == "boundary_operator":
                meta["boundary_sampling_spec"] = {**meta["sampling_spec"], "primary_qoi_key": payload["primary_qoi_key"]}

            hashes[name] = deeponet_task_hash(name, payload, meta)
            task_dir = Path("sampling/deeponet") / name
            self.store.save_json(task_dir / "sensor_query_index.json", payload)
            self.store.save_json(task_dir / "index_meta.json", meta)
            coords = build_flattened_coords(geom.coord_grid, order=order)
            np.save(self.output_dir / task_dir / "sensor_coords.npy", coords[indices["sensor_indices"]])
            np.save(self.output_dir / task_dir / "query_coords.npy", coords[indices["query_indices"]])
            if name == primary_task:
                primary_meta = meta

        self.store.save_json(manifest, hashes)
        return hashes, primary_meta

    def run(
        self,
        cases: list[dict[str, Any]],
        geometry_root: str | Path,
        target_metadata: list[dict[str, Any]] | None = None,
        *, split_names: tuple[str, ...] | None = None,
    ) -> PreprocessOutput:
        split_cfg = self.cfg.get("split", {})
        scaler_fit_split = resolve_fit_split(self.cfg)
        if split_names is None:
            split_names = (scaler_fit_split,)
        cond_order = list(self.cfg.get("cond_order", []))
        if not cond_order:
            cond_order = sorted(cases[0]["cond"].keys())
        cond_schema = CondSchema(order=cond_order)
        axis_schema = AxisSchema.from_dict(self.cfg.get("axis_schema", {"mode": "steady"}))
        split_plan = SplitPlanBuilder(split_cfg).build(cases=cases, cond_order=cond_order, split_names=split_names)
        splits = split_plan.memberships
        if scaler_fit_split not in splits:
            raise ValueError(
                f"preprocessing.scalers.fit_split={scaler_fit_split!r} is unavailable; available={sorted(splits)}"
            )
        split_for_scalers = splits[scaler_fit_split]
        cond_matrix = build_cond_matrix_with_axis(cases, cond_schema, axis_schema)

        y_vars = grid_target_names(cases)
        coord_grid_source = str(self.cfg.get("coord_grid_source", "normalized"))
        distance_contract_cfg = dict(self.cfg.get("distance_contract", {}))
        distance_requirement = distance_contract_cfg.get("require_negative_outside", "error")
        distance_contract_mode = str(distance_requirement).strip().lower()
        if isinstance(distance_requirement, bool):
            distance_contract_mode = "error" if distance_requirement else "off"
        if distance_contract_mode not in {"error", "off"}:
            raise ValueError(
                "preprocessing.distance_contract.require_negative_outside must be one of: error, off"
            )
        provider_mode = self.runtime_input_mode_meta[GEOMETRY_PROVIDER_MODE_EFFECTIVE_KEY]
        descriptor_profile = self.descriptor_profile
        geom_provider = build_geometry_provider(
            geometry_root,
            provider_mode=provider_mode,
            coord_grid_source=coord_grid_source,
            grid_shape=tuple(np.asarray(cases[0]["y"][y_vars[0]]).shape[-2:]),
            allow_full_domain=allows_full_domain_geometry(
                self.cfg, feature_profile=self.feature_profile, descriptor_profile=descriptor_profile
            ),
        )
        geom_ref: dict[str, Any] = {"geom_id": "default"}
        if (
            self.input_mode_effective == TABLE_PLUS_STRUCTURE
            and descriptor_profile != "none"
            and provider_mode == "parametric_parts"
        ):
            # Use default parametric-parts reconstruction so descriptor lane receives part masks.
            geom_ref["geom_param"] = {}
        geom = geom_provider.get(geom_ref)
        # Descriptor reconstruction uses this same provider's reference assets.
        base_geometry_hash = geometry_source_hash(geom_provider.get() if "geom_param" in geom_ref else geom)
        grid_shape = geom.mask_plasma.shape
        grid_spec = build_grid_metadata(
            grid_shape,
            geom.coord_source,
            dict(self.cfg.get("grid_spec", {})),
            coord_grid_hash=hash_array(geom.coord_grid),
        )
        grid_spec["domain_kind"] = geom.domain_kind
        roles = build_target_role_schema(target_metadata, y_vars=y_vars)
        task = TaskSpec(GridSpec(**grid_spec), base_geometry_hash, roles["targets"])
        target_fields = assemble_grid_targets(cases, task.output_layout)
        y_by_var = {name: target_fields[:, index] for index, name in enumerate(y_vars)}
        coord_rows = geom.coord_grid.reshape(2, -1).T

        scaler_cfg = dict(self.cfg.get("scalers", {}))
        case_to_idx = {c["case_id"]: i for i, c in enumerate(cases)}
        train_by_split = {
            name: np.asarray([case_to_idx[cid] for cid in membership["train"]], dtype=np.int64)
            for name, membership in splits.items()
        }
        train_indices = train_by_split[scaler_fit_split]
        y_fit_policy = str(scaler_cfg.get("y_fit_policy", "all"))
        target_transforms_cfg = dict(scaler_cfg.get("target_transforms", {}))
        if "target_transform_policy" in scaler_cfg:
            raise ValueError(
                "preprocessing.scalers.target_transform_policy is removed; "
                "use preprocessing.scalers.target_transforms.<var>"
            )
        if len(target_transforms_cfg) == 0:
            raise ValueError(
                "preprocessing.scalers.target_transforms is required. "
                "Define per-var config: value_transform/scaler/fit_scope/clip for each target var."
            )
        missing_transform_vars = [name for name in y_vars if name not in target_transforms_cfg]
        if missing_transform_vars:
            raise ValueError(
                "preprocessing.scalers.target_transforms is incomplete. "
                f"Missing vars: {missing_transform_vars}"
            )
        cond_scaler_type = str(scaler_cfg.get("cond") or "zscore")
        y_scaler_type = str(scaler_cfg.get("target") or "zscore")

        self._save_split_artifacts(split_plan)
        self.store.save_json("schema.json", {
            **task.to_dict(),
            "cond_schema": cond_schema.to_dict(),
            "axis_schema": axis_schema.to_dict(),
        })
        schemas = {
            "output_layout": task.output_layout, "target_role_schema": roles,
            "cond_schema": cond_schema.to_dict(), "axis_schema": axis_schema.to_dict(),
        }
        distance_signed = geom.distance_signed
        scaler_mask, feature_schemas, feature_report = self._prepare_spatial_features(
            cases, geom, coord_rows, distance_signed, train_by_split, scaler_fit_split,
        )
        schemas.update(feature_schemas)
        for name, indices in train_by_split.items():
            fitted = fit_scalers_train_only(
                cond_matrix, y_by_var, indices,
                mask_plasma=scaler_mask,
                scaler_fit_policy=y_fit_policy,
                cond_scaler_type=cond_scaler_type,
                y_scaler_type=y_scaler_type,
                target_transforms=target_transforms_cfg,
            )
            active = scaler_mask[indices] if scaler_mask.ndim == 3 else scaler_mask
            self._save_transform_bundle(
                name, fitted, splits[name]["train"], active, cond_matrix[indices], cond_schema.order,
            )
            if name == scaler_fit_split:
                transforms = fitted

        temporal_pairs = build_training_temporal_pairs(
            cases, split_for_scalers["train"], axis_mode=axis_schema.mode
        )
        phase_pairs = temporal_pairs if axis_schema.mode == "phase_sincos" else []
        time_pairs = temporal_pairs if axis_schema.mode == "time" else []
        time_axis_deltas = [float(cases[right]["axis"]) - float(cases[left]["axis"]) for left, right in time_pairs]
        pair_scope = {
            "fit_split": scaler_fit_split,
            "partition": "train",
            "index_basis": "dataset_order",
            "trajectory_key": "base_case_id",
        }
        self.store.save_json(
            "sampling/pairs/phase_wrap_pairs.json",
            {**pair_scope, "pairs": phase_pairs, "axis_unit": "cycle"},
        )
        self.store.save_json(
            "sampling/pairs/time_adj_pairs.json",
            {
                **pair_scope,
                "pairs": time_pairs,
                "axis_unit": axis_schema.unit,
                "axis_deltas": time_axis_deltas,
            },
        )
        deeponet_task_hashes, deeponet_index_meta = self._save_deeponet_sampling(geom, grid_spec)
        deeponet_index_hash = deeponet_task_hashes[deeponet_index_meta["task"]] if deeponet_index_meta else ""

        y_stats = {}
        for var in y_vars:
            # Density magnitudes are O(1e18); float32 variance reduction can overflow even
            # though every source value is finite.  Statistics are reporting artifacts, so
            # reduce in float64 and preserve the exact training split.
            vals = np.asarray(y_by_var[var][train_indices], dtype=np.float64).reshape(-1)
            y_stats[var] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
        self.store.save_json("stats/y_stats.json", y_stats)
        split_hash = split_plan.digest(scaler_fit_split)
        sampling_hash = hash_json(
            {
                "phase_pairs": phase_pairs,
                "time_pairs": time_pairs,
                **({"time_axis_unit": axis_schema.unit, "time_axis_deltas": time_axis_deltas}
                   if axis_schema.mode == "time" else {}),
                "deeponet_index_hash": deeponet_index_hash,
                "deeponet_index_meta": deeponet_index_meta,
                "deeponet_task_hashes": deeponet_task_hashes,
            }
        )
        self.store.save_json(
            "validation/repro_hashes.json",
            {
                "split_hash": split_hash,
                "sampling_hash": sampling_hash,
                "deeponet_index_hash": deeponet_index_hash,
                "deeponet_task_hashes": deeponet_task_hashes,
            },
        )
        outside = geom.mask_plasma <= 0.5
        if np.any(outside):
            negative_ratio = float(np.mean((distance_signed[outside] < 0.0).astype(np.float32)))
        else:
            negative_ratio = None
        distance_contract_status = "ok" if negative_ratio is not None else "not_applicable_no_outside_cells"
        if negative_ratio is not None and negative_ratio <= 0.0:
            distance_contract_status = "invalid_no_negative_outside"
            if distance_contract_mode == "error":
                raise ValueError("distance contract violation: outside signed-distance has no negative values")
        descriptor_artifact_meta = {
            "structure_descriptor_pack_path": "",
            "structure_descriptor_pack_meta_path": "",
            "structure_descriptor_dim": 0,
            "structure_descriptor_n_parts": 0,
            "structure_descriptor_n_part_slots": 0,
            "structure_descriptor_case_specific": False,
            "structure_descriptor_case_count": 0,
        }
        if self.input_mode_effective == TABLE_PLUS_STRUCTURE and descriptor_profile != "none":
            descriptor_artifact_meta = self._build_descriptor_artifact(
                geom=geom,
                descriptor_profile=descriptor_profile,
                cases=cases,
            )
            schemas["structure_descriptor_pack_meta"] = self.store.load_json(
                descriptor_artifact_meta["structure_descriptor_pack_meta_path"]
            )
        runtime_schema_hashes = build_runtime_schema_hashes(schemas)
        self.store.save_json("validation/runtime_schema_hashes.json", {**runtime_schema_hashes, "version": 2})
        self.runtime_input_mode_meta = attach_runtime_schema_hashes(
            self.runtime_input_mode_meta, schema_hashes=runtime_schema_hashes,
        )
        self.store.save_json("validation/report.json", {
            "status": "ok",
            "n_cases": len(cases),
            "coord_grid_source": geom.coord_source,
            "coord_grid_source_requested": coord_grid_source,
            "coord_grid_source_applied": geom.coord_source,
            "distance_signed_negative_ratio": negative_ratio,
            "distance_contract_status": distance_contract_status,
            "coord_value_range_raw": _coord_range(coord_rows),
            "scaler_fit_split": scaler_fit_split,
            "scaler_fit_train_case_count": len(train_indices),
            "protocol_scaler_fit_splits": sorted(splits),
            "structure_holdout": split_plan.structure_holdout_meta,
            "target_value_transform_effective": {
                name: spec["value_transform"] for name, spec in transforms.target_transforms.items()
            },
            **feature_report,
            **descriptor_artifact_meta,
            **self.runtime_input_mode_meta,
        })

        return PreprocessOutput(
            split=split_for_scalers,
            hashes={
                "split_hash": split_hash,
                "sampling_hash": sampling_hash,
                "deeponet_index_hash": deeponet_index_hash,
                **runtime_schema_hashes,
            },
        )
