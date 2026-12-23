"""Inference-time spatial feature construction."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.data.geometry_context import GeometryContext
from plasma_surrogate.features.structure_feature_registry import validate_coord_feature_channels
from plasma_surrogate.preprocessing.case_structure import (
    build_case_domain_maps,
    build_case_structure_feature_maps,
)
from plasma_surrogate.preprocessing.spatial_features import (
    apply_coord_feature_scaling,
    apply_distance_transform,
    build_case_spatial_features,
    coil_proximity_map,
    derive_geom_feature_maps,
    distance_to_mask,
    part_sdf_maps_from_stack,
    resolve_distance_transform_cfg,
    resolve_distance_transform_effective,
)


class InferenceFeatureBuilder:
    def __init__(
        self,
        *,
        geometry_provider: Any,
        coord_feature_scaler: dict[str, Any] | None,
        coord_feature_pack: dict[str, Any] | None,
        coord_distance_transform_stats: dict[str, Any] | None,
        grid_input_features_cfg: dict[str, Any] | None,
        static_spatial_feature_pack: dict[str, Any] | None = None,
        case_structure_feature_pack_meta: dict[str, Any] | None = None,
    ):
        self.geometry_provider = geometry_provider
        self.coord_feature_scaler = dict(coord_feature_scaler or {})
        self.coord_feature_pack = dict(coord_feature_pack or {})
        self.coord_distance_transform_stats = dict(coord_distance_transform_stats or {})
        self.grid_input_features_cfg = dict(grid_input_features_cfg or {})
        self.static_spatial_feature_pack = dict(static_spatial_feature_pack or {})
        self.case_structure_feature_pack_meta = dict(case_structure_feature_pack_meta or {})

    @staticmethod
    def coord_xy_from_geom(geom: GeometryContext) -> np.ndarray:
        raw_coord = np.asarray(geom.coord_grid, dtype=np.float32)
        if raw_coord.ndim != 3:
            raise ValueError(f"geom.coord_grid must be rank-3, got {raw_coord.shape}")
        if raw_coord.shape[0] == 2:
            return raw_coord.reshape(2, -1).T.astype(np.float32)
        if raw_coord.shape[-1] == 2:
            return raw_coord.reshape(-1, 2).astype(np.float32)
        raise ValueError(
            "geom.coord_grid shape mismatch: "
            f"expected (2,H,W) or (H,W,2), got {raw_coord.shape}"
        )

    @staticmethod
    def resolve_coord_feature_channels(model: Any, *, case_input_fields: tuple[str, ...] = ()) -> list[str]:
        raw = getattr(model, "input_feature_channels", None)
        if not isinstance(raw, list) or len(raw) == 0:
            raise ValueError("Spatial models require input_feature_channels in checkpoint metadata")
        channels = [str(v) for v in raw]
        try:
            return list(validate_coord_feature_channels(channels, case_input_fields=case_input_fields))
        except ValueError as exc:
            raise ValueError(f"Unsupported coord feature channels in checkpoint metadata: {channels}") from exc

    def require_coord_feature_scaling_enabled(self) -> None:
        raw = dict(self.coord_feature_scaler or {})
        enabled = bool(raw.get("enabled", False))
        mode = str(raw.get("mode", "none")).strip().lower()
        if (not enabled) or mode == "none":
            raise ValueError(
                "coord_mlp requires preprocessing.coord_features.scaling.enabled=true "
                "(mode must not be none) for inference"
            )

    def build_grid_feature_rows(
        self,
        geom: GeometryContext,
        channels: list[str],
        *,
        case_structure: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        h, w = geom.mask_plasma.shape
        cfg = dict(self.grid_input_features_cfg or {})
        mode = str(cfg.get("mode", "geom_feature_pack")).strip().lower()
        if mode != "geom_feature_pack":
            raise ValueError("train.<grid_model>.input_features.mode must be geom_feature_pack")
        distance_transform_cfg = resolve_distance_transform_cfg(dict(cfg.get("distance_transform") or {}))
        distance_transform_cfg, _ = resolve_distance_transform_effective(
            distance_transform_cfg,
            stats=self.coord_distance_transform_stats,
        )
        if self.static_spatial_feature_pack or self.case_structure_feature_pack_meta:
            return self._build_case_grid_feature_rows(geom, channels, case_structure, distance_transform_cfg)
        if getattr(self.geometry_provider, "supports_geom_param", False):
            rows = self._build_runtime_coord_feature_rows(geom, channels)
        else:
            rows = self._rows_from_pack(pack=self.coord_feature_pack, channels=channels, h=h, w=w)
            if rows is None:
                raise ValueError("input-feature contract requires preprocessing coord_feature_pack")

        rows, _ = apply_distance_transform(rows, channels=channels, cfg=distance_transform_cfg)
        scaled, _, _ = apply_coord_feature_scaling(
            rows,
            channels=channels,
            coord_feature_scaler_artifact=self.coord_feature_scaler,
            distance_transform_cfg=distance_transform_cfg,
        )
        return scaled

    def _build_case_grid_feature_rows(
        self,
        geom: GeometryContext,
        channels: list[str],
        case_structure: dict[str, np.ndarray] | None,
        distance_transform_cfg: dict[str, Any],
    ) -> np.ndarray:
        meta = self.case_structure_feature_pack_meta
        static_pack = self.static_spatial_feature_pack
        feature_profile = str(meta.get("feature_profile", ""))
        if not feature_profile or not static_pack or not {"static_channels", "case_channels"} <= meta.keys():
            raise ValueError("compact grid inference requires saved static and case spatial feature metadata")
        h, w = geom.mask_plasma.shape
        static_names = list(meta["static_channels"])
        static_pack_names = list(np.asarray(static_pack.get("channels", [])).reshape(-1))
        static_data = np.asarray(static_pack.get("data"), dtype=np.float32)
        if static_pack_names != static_names or static_data.shape != (len(static_names), h, w):
            raise ValueError(f"{feature_profile} saved static spatial pack has incompatible channels or shape")
        case_channels = [name for name in meta["case_channels"] if name in channels]
        if case_channels and case_structure is None:
            raise ValueError(f"{feature_profile} requires geom.structure_npz for case grid features {case_channels}")
        if case_structure is not None:
            mask = case_structure.get("mask_plasma")
            if mask is None:
                if meta.get("case_varying_domain"):
                    raise ValueError("geom.structure_npz requires mask_plasma for case_varying_domain")
                mask = geom.mask_plasma
            domain_maps = build_case_domain_maps(
                mask, self.coord_xy_from_geom(geom)
            )
            changed = [
                name for name, saved in zip(static_names, static_data, strict=True)
                if name not in domain_maps or not np.array_equal(domain_maps[name], saved)
            ]
            if changed:
                raise ValueError(
                    f"{feature_profile} requires fixed static geometry features; "
                    f"geom.structure_npz has incompatible geometry: changed={changed}"
                )

        case_data = np.empty((1, len(case_channels), h, w), dtype=np.float32)
        if case_channels and case_structure is not None:
            case_maps = build_case_structure_feature_maps(
                case_structure,
                case_channels,
                feature_profile=feature_profile,
                domain_maps=domain_maps if meta.get("case_varying_domain") else None,
                case_input_fields=tuple(meta.get("case_input_fields", {})),
            )
            if "coil_proximity" in case_channels:
                tau = meta.get("coil_proximity_tau")
                if not isinstance(tau, (int, float)) or not np.isfinite(tau) or tau <= 0.0:
                    raise ValueError(f"{feature_profile} requires a finite positive saved coil_proximity_tau")
                case_maps["coil_proximity"] = coil_proximity_map(case_maps["distance_coil"], tau)
            for index, name in enumerate(case_channels):
                case_data[0, index] = case_maps[name]
        source, reason = build_case_spatial_features(
            channels=channels,
            static_pack=static_pack,
            case_pack={"channels": case_channels, "data": case_data},
            h=h,
            w=w,
            distance_transform_cfg=distance_transform_cfg,
            coord_feature_scaler_artifact=self.coord_feature_scaler,
        )
        if source is None:
            raise ValueError(f"{feature_profile} could not build checkpoint grid input features: {reason}")
        return source.batch(np.asarray([0], dtype=np.int64)).reshape(-1, len(channels))

    @staticmethod
    def _rows_from_pack(
        *,
        pack: dict[str, Any],
        channels: list[str],
        h: int,
        w: int,
    ) -> np.ndarray | None:
        if not pack:
            return None
        data = np.asarray(pack.get("data"), dtype=np.float32) if "data" in pack else None
        raw_channels = pack.get("channels")
        if data is None or raw_channels is None or data.ndim != 3 or data.shape[1:] != (h, w):
            return None
        pack_channels = [str(v) for v in np.asarray(raw_channels).reshape(-1).tolist()]
        pack_map = {name: data[i] for i, name in enumerate(pack_channels) if i < data.shape[0]}
        if not all(name in pack_map for name in channels):
            return None
        stacked = np.stack([pack_map[name] for name in channels], axis=0).astype(np.float32)
        return stacked.reshape(len(channels), -1).T.astype(np.float32)

    def _build_runtime_coord_feature_rows(self, geom: GeometryContext, channels: list[str]) -> np.ndarray:
        h, w = geom.mask_plasma.shape
        coord_xy = InferenceFeatureBuilder.coord_xy_from_geom(geom)
        distance_any = np.asarray(geom.distance_any, dtype=np.float32).reshape(-1)
        raw_signed = getattr(geom, "distance_signed", None)
        if raw_signed is None:
            mask_tmp = np.asarray(geom.mask_plasma, dtype=np.float32).reshape(-1)
            distance_signed = np.where(mask_tmp > 0.5, distance_any, -distance_any).astype(np.float32)
        else:
            distance_signed = np.asarray(raw_signed, dtype=np.float32).reshape(-1)
        mask_plasma = np.asarray(geom.mask_plasma, dtype=np.float32).reshape(-1)
        regions = dict(getattr(geom, "regions", {}) or {})
        part_stack = regions.get("part_mask_stack")
        mapping = derive_geom_feature_maps(
            coord_xy=coord_xy,
            distance_signed=distance_signed,
            distance_any=distance_any,
            mask_plasma=mask_plasma,
            h=h,
            w=w,
            part_mask_stack=np.asarray(part_stack, dtype=np.float32) if part_stack is not None else None,
        )
        solid_union = regions.get("solid_union_mask")
        if solid_union is not None:
            mask_coil = (np.asarray(solid_union, dtype=np.float32) > 0.5).astype(np.float32)
            distance_coil = distance_to_mask(mask_coil).astype(np.float32)
            coil_tau = float(
                self.coord_distance_transform_stats.get(
                    "coil_proximity_tau",
                    self.coord_distance_transform_stats.get("proximity_tau_auto", max(h, w)),
                )
            )
            coil_tau = max(coil_tau, 1.0e-3)
            mapping["mask_coil"] = mask_coil.reshape(-1).astype(np.float32)
            mapping["distance_coil"] = distance_coil.reshape(-1).astype(np.float32)
            mapping["coil_proximity"] = coil_proximity_map(distance_coil, coil_tau).reshape(-1)
        if part_stack is not None:
            for name, arr in part_sdf_maps_from_stack(np.asarray(part_stack, dtype=np.float32)).items():
                mapping[name] = np.asarray(arr, dtype=np.float32).reshape(-1)
        return np.stack([np.asarray(mapping[name], dtype=np.float32) for name in channels], axis=1).astype(np.float32)


__all__ = ["InferenceFeatureBuilder"]
