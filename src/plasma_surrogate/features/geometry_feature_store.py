"""Featurization cache for deterministic geometry-derived artifacts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from plasma_surrogate.core.physics_numeric import DEFAULT_EXTENSION_ITERS, harmonic_extension
from plasma_surrogate.data.geometry_context import GeometryContext
from plasma_surrogate.data.geometry_provider import GeometryProviderLike, normalize_geom_ref


_REGION_FEATURES = ("mask_bulk", "phi_bc_ext")


def hash_bytes(payload: bytes) -> str:
    return hashlib.sha1(payload).hexdigest()


def hash_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(arr))
    return hash_bytes(a.tobytes())


def hash_json(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hash_bytes(canonical.encode("utf-8"))


def geometry_source_hash(ctx: GeometryContext) -> str:
    """Identify the loaded base arrays that feed spatial features and diagnostics."""
    sources = {
        "coord_grid": ctx.coord_grid,
        "mask_plasma": ctx.mask_plasma,
        "distance_any": ctx.distance_any,
        "distance_signed": ctx.distance_signed,
        "dist0": ctx.dist0,
        "eps": ctx.eps,
        "bc_dir_mask": ctx.bc_dir_mask,
        "bc_dir_value": ctx.bc_dir_value,
        "wafer_mask": ctx.regions.get("wafer_mask"),
    }
    return hash_json({
        "coord_source": ctx.coord_source,
        "domain_kind": ctx.domain_kind,
        "permittivity_source": ctx.permittivity_source,
        "arrays": {
            name: None if arr is None else [str(arr.dtype), list(arr.shape), hash_array(arr)]
            for name, arr in sources.items()
        },
    })


class GeometryFeatureStore:
    def __init__(self, root: str | Path, delta_bulk: float = 3.0, strict_hash_check: bool = True):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.delta_bulk = float(delta_bulk)
        self.strict_hash_check = bool(strict_hash_check)
        self.cache_root = self.root / "geometry_cache"
        self.cache_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def geom_key(geom_ref: dict[str, Any]) -> str:
        ref = normalize_geom_ref(geom_ref)
        if "alternative_id" in ref:
            return f"alt_{hash_json(ref)[:16]}"
        if "geom_param" in ref:
            return f"param_{hash_json(ref)[:16]}"
        return ref["geom_id"]

    def _dir(self, geom_ref: dict[str, Any]) -> Path:
        d = self.cache_root / self.geom_key(geom_ref)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _meta_path(self, geom_ref: dict[str, Any]) -> Path:
        return self._dir(geom_ref) / "meta.json"

    def _build_payload(self, ctx: GeometryContext) -> dict[str, np.ndarray]:
        bc_mask = np.zeros_like(ctx.mask_plasma, dtype=np.float32) if ctx.bc_dir_mask is None else np.asarray(ctx.bc_dir_mask, dtype=np.float32)
        bc_value = np.zeros_like(ctx.mask_plasma, dtype=np.float32) if ctx.bc_dir_value is None else np.asarray(ctx.bc_dir_value, dtype=np.float32)
        active = (ctx.mask_plasma > 0.5).astype(np.float32)
        mask_bulk = ((ctx.distance_any > self.delta_bulk) & (ctx.mask_plasma > 0.5)).astype(np.float32)
        if float(np.sum(mask_bulk)) <= 0:
            mask_bulk = active.astype(np.float32)

        phi_bc_ext = harmonic_extension((bc_mask > 0.5).astype(np.float32), bc_value, active)

        channel_names = np.array(
            ["coord_x", "coord_y", "mask_plasma", "distance_any", "dist0", "eps", "phi_bc_ext"],
            dtype=np.str_,
        )
        x_grid = np.stack(
            [
                ctx.coord_grid[0],
                ctx.coord_grid[1],
                ctx.mask_plasma,
                ctx.distance_any,
                ctx.dist0,
                ctx.eps,
                phi_bc_ext,
            ],
            axis=0,
        ).astype(np.float32)

        return {
            "distance_any": ctx.distance_any.astype(np.float32),
            "dist0": ctx.dist0.astype(np.float32),
            "mask_bulk": mask_bulk.astype(np.float32),
            "bc_dir_mask": bc_mask.astype(np.float32),
            "bc_dir_value": bc_value.astype(np.float32),
            "eps": ctx.eps.astype(np.float32),
            "phi_bc_ext": phi_bc_ext,
            "x_grid": x_grid,
            "channel_names": channel_names,
        }

    def prepare(
        self,
        geom_ref: dict[str, Any],
        axis_value: float,
        axis_mode: str,
        geometry_provider: GeometryProviderLike,
        force: bool = False,
    ) -> dict[str, Any]:
        ctx = geometry_provider.get(geom_ref)
        return self._prepare_context(geom_ref, axis_value, axis_mode, ctx, force=force)

    def _prepare_context(
        self,
        geom_ref: dict[str, Any],
        axis_value: float,
        axis_mode: str,
        ctx: GeometryContext,
        *,
        force: bool = False,
    ) -> dict[str, Any]:
        meta_path = self._meta_path(geom_ref)
        cache_dir = meta_path.parent
        source_hash = geometry_source_hash(ctx)
        axis_value = float(axis_value)
        hashes: dict[str, str] = {}
        if meta_path.exists() and not force:
            with meta_path.open("r", encoding="utf-8") as f:
                cached = json.load(f)
            cached_hashes = cached.get("hashes", {})
            if (
                cached.get("source_hash") == source_hash
                and cached.get("delta_bulk") == self.delta_bulk
                and cached.get("extension_iters") == DEFAULT_EXTENSION_ITERS
                and cached_hashes
                and all((cache_dir / f"{name}.npy").is_file() for name in cached_hashes)
            ):
                if cached.get("axis_mode") == axis_mode and cached.get("axis_value") == axis_value:
                    return cached
                hashes.update(cached_hashes)
        payload = {} if hashes else self._build_payload(ctx)
        payload.update({
            "axis_value": np.array([axis_value], dtype=np.float32),
            "axis_mode_code": np.array([0.0 if axis_mode == "steady" else 1.0], dtype=np.float32),
        })
        hashes.update({name: hash_array(arr) for name, arr in payload.items()})
        meta = {
            "geom_ref": geom_ref,
            "axis_mode": axis_mode,
            "axis_value": axis_value,
            "hashes": hashes,
            "feature_hash": hash_json(hashes),
            "delta_bulk": self.delta_bulk,
            "extension_iters": DEFAULT_EXTENSION_ITERS,
            "source_hash": source_hash,
        }
        with TemporaryDirectory(dir=cache_dir) as directory:
            staged = Path(directory)
            for name, arr in payload.items():
                np.save(staged / f"{name}.npy", arr, allow_pickle=False)
            with (staged / meta_path.name).open("w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, sort_keys=True, allow_nan=False)
            for name in payload:
                (staged / f"{name}.npy").replace(cache_dir / f"{name}.npy")
            (staged / meta_path.name).replace(meta_path)
        return meta

    def load_meta(self, geom_ref: dict[str, Any]) -> dict[str, Any]:
        with self._meta_path(geom_ref).open("r", encoding="utf-8") as f:
            return json.load(f)

    def load_feature(self, geom_ref: dict[str, Any], name: str) -> np.ndarray:
        return np.load(self._dir(geom_ref) / f"{name}.npy")

    def get_context(
        self,
        geom_ref: dict[str, Any],
        axis_value: float,
        axis_mode: str,
        geometry_provider: GeometryProviderLike,
    ) -> GeometryContext:
        ctx = geometry_provider.get(geom_ref)
        meta = self._prepare_context(geom_ref, axis_value, axis_mode, ctx)
        regions = dict(ctx.regions)
        for name in _REGION_FEATURES:
            arr = self.load_feature(geom_ref, name)
            digest = hash_array(arr)
            if digest != meta["hashes"].get(name):
                if self.strict_hash_check:
                    raise ValueError(f"Feature hash mismatch for {name}: {digest} != {meta['hashes'].get(name)}")
                payload = self._build_payload(ctx)
                regions.update({key: payload[key] for key in _REGION_FEATURES})
                return replace(ctx, regions=regions)
            regions[name] = arr.astype(np.float32)
        return replace(ctx, regions=regions)
