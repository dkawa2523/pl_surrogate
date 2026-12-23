"""Geometry providers for fixed and parametric runtime modes."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from plasma_surrogate.data.geometry_context import (
    GeometryContext,
    build_coord_grid,
    build_distance_fields,
    build_signed_distance_fields,
)


PROVIDER_MODE_FIXED = "fixed"
PROVIDER_MODE_PARAMETRIC_PARTS = "parametric_parts"
PROVIDER_MODES: tuple[str, str] = (PROVIDER_MODE_FIXED, PROVIDER_MODE_PARAMETRIC_PARTS)

_PART_PARAM_RE = re.compile(r"^part\.(?P<part_id>[A-Za-z0-9_\-]+)\.(?P<name>tx|ty|scale_x|scale_y|rotation_deg|fillet)$")
_LAYOUT_PARAM_RE = re.compile(r"^layout\.(?P<part_id>[A-Za-z0-9_\-]+)\.(?P<name>r_center|z_center|width|height)$")
_GAP_PARAM_RE = re.compile(r"^gap\.(?P<name>[A-Za-z0-9_\-]+)$")
_OFFSET_PARAM_RE = re.compile(r"^offset\.(?P<name>x|y|tx|ty)$")


class GeometryProviderLike(Protocol):
    provider_mode: str
    supports_geom_param: bool

    def get(self, geom_ref: dict[str, object] | None = None) -> GeometryContext:
        ...


def normalize_provider_mode(provider_mode: Any) -> str:
    mode = str(provider_mode if provider_mode is not None else PROVIDER_MODE_FIXED).strip().lower()
    if mode not in set(PROVIDER_MODES):
        raise ValueError(f"provider_mode must be one of {list(PROVIDER_MODES)}; got={provider_mode!r}")
    return mode


def normalize_geom_ref(geom_ref: dict[str, object] | None) -> dict[str, Any]:
    if geom_ref is None:
        return {"geom_id": "default"}
    if not isinstance(geom_ref, dict):
        raise TypeError("geom_ref must be dict when provided")
    unknown = sorted(set(geom_ref) - {"geom_id", "alternative_id", "geom_param"})
    if unknown:
        raise ValueError(f"geom_ref has unsupported settings: {unknown}")
    out: dict[str, Any] = {"geom_id": str(geom_ref.get("geom_id", "default"))}
    selected_raw = geom_ref.get("alternative_id")
    if selected_raw is not None:
        selected = str(selected_raw).strip()
        if not selected:
            raise ValueError("geom_ref.alternative_id must be a non-empty string")
        out["alternative_id"] = selected
    if "geom_param" in geom_ref:
        raw = geom_ref["geom_param"]
        if not isinstance(raw, dict):
            raise TypeError("geom_param must be dict")
        params: dict[str, float] = {}
        for key, value in raw.items():
            name = str(key).strip()
            if not name:
                raise ValueError("geom_param keys must be non-empty strings")
            fval = float(value)
            if not np.isfinite(fval):
                raise ValueError(f"geom_param[{name!r}] must be finite; got={value!r}")
            params[name] = fval
        out["geom_param"] = {k: params[k] for k in sorted(params.keys())}
    return out


def _coordinate_grid(root: Path, shape: tuple[int, int], source: str) -> np.ndarray:
    """Read only the declared coordinate encoding, independently of domain data."""
    if source == "normalized":
        coord = build_coord_grid(shape)
    elif source == "coord_grid":
        path = root / "coord_grid.npy"
        if not path.is_file():
            raise FileNotFoundError(f"preprocessing.coord_grid_source={source!r} is unavailable at {root}")
        coord = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    elif source == "rz_linear":
        paths = root / "r_coords.npy", root / "z_coords.npy"
        if not all(path.is_file() for path in paths):
            raise FileNotFoundError(f"preprocessing.coord_grid_source={source!r} is unavailable at {root}")
        r, z = (np.asarray(np.load(path, allow_pickle=False), dtype=np.float32).reshape(-1) for path in paths)
        if (len(z), len(r)) != tuple(shape):
            raise ValueError(f"r/z coordinate dimensions must match the field grid {shape}")
        rr, zz = np.meshgrid(r, z, indexing="xy")
        coord = np.stack([rr, zz], axis=0)
    else:
        raise ValueError("coord_grid_source must be coord_grid, rz_linear, or normalized")
    if coord.shape != (2, *shape) and coord.shape == (*shape, 2):
        coord = np.moveaxis(coord, -1, 0)
    if coord.shape != (2, *shape) or not np.isfinite(coord).all():
        raise ValueError("geometry coordinates must be finite and match the grid as [2,H,W] or [H,W,2]")
    return coord


class FixedGeometryProvider:
    """v1 fixed geometry provider."""

    provider_mode: str = PROVIDER_MODE_FIXED
    supports_geom_param: bool = False

    def __init__(self, dataset_root: str | Path, *, coord_grid_source: str = "normalized"):
        root = Path(dataset_root)
        if (root / "mask_plasma.npy").is_file():
            self.geometry_root, self.dataset_root = root, root.parent
        else:
            self.geometry_root, self.dataset_root = root / "geometry", root
        self.coord_grid_source = str(coord_grid_source).strip().lower()
        if self.coord_grid_source not in {"coord_grid", "rz_linear", "normalized"}:
            raise ValueError(
                "coord_grid_source must be one of: coord_grid, rz_linear, normalized"
            )
        self._ctx: GeometryContext | None = None

    def _load_array(self, rel_path: str, default: np.ndarray | None = None) -> np.ndarray | None:
        path = self.geometry_root / rel_path
        if path.exists():
            return np.load(path)
        return default

    def _build(self) -> GeometryContext:
        mask = self._load_array("mask_plasma.npy")
        if mask is None:
            raise FileNotFoundError(f"geometry plasma mask is required: {self.geometry_root / 'mask_plasma.npy'}")
        mask = mask.astype(np.float32)

        eps = self._load_array("eps.npy", default=np.ones_like(mask, dtype=np.float32))
        if eps is None:
            eps = np.ones_like(mask, dtype=np.float32)

        bc_dir_mask = self._load_array("bc_dir_mask.npy")
        bc_dir_value = self._load_array("bc_dir_value.npy")

        distance_any = self._load_array("distance_any.npy")
        dist0 = self._load_array("dist0.npy")
        distance_signed = self._load_array("distance_signed.npy")

        if distance_signed is None:
            if distance_any is not None:
                distance_signed = np.where(mask > 0.5, distance_any, -distance_any).astype(np.float32)
            else:
                distance_signed = build_signed_distance_fields(mask).astype(np.float32)
        else:
            distance_signed = np.asarray(distance_signed, dtype=np.float32)
            if distance_signed.shape != mask.shape:
                raise ValueError(
                    f"geometry/distance_signed.npy shape mismatch: expected {tuple(mask.shape)}, got {tuple(distance_signed.shape)}"
                )

        if distance_any is None:
            distance_any = np.abs(distance_signed).astype(np.float32)
        else:
            distance_any = np.asarray(distance_any, dtype=np.float32)
            if distance_any.shape != mask.shape:
                raise ValueError(
                    f"geometry/distance_any.npy shape mismatch: expected {tuple(mask.shape)}, got {tuple(distance_any.shape)}"
                )

        if dist0 is None:
            distance_seeds = np.zeros_like(mask) if bc_dir_mask is None else bc_dir_mask
            _, dist0 = build_distance_fields(mask, distance_seeds)
        else:
            dist0 = np.asarray(dist0, dtype=np.float32)
            if dist0.shape != mask.shape:
                raise ValueError(
                    f"geometry/dist0.npy shape mismatch: expected {tuple(mask.shape)}, got {tuple(dist0.shape)}"
                )

        coord_source = self.coord_grid_source
        coord = _coordinate_grid(self.geometry_root, tuple(mask.shape), coord_source)

        regions = {}
        wafer = self._load_array("wafer_mask.npy")
        if wafer is not None:
            regions["wafer_mask"] = wafer.astype(np.float32)

        return GeometryContext(
            mask_plasma=mask,
            distance_any=distance_any.astype(np.float32),
            dist0=dist0.astype(np.float32),
            eps=eps.astype(np.float32),
            coord_grid=coord.astype(np.float32),
            distance_signed=distance_signed.astype(np.float32),
            regions=regions,
            ops={"hx": 1.0, "hy": 1.0},
            bc_dir_mask=None if bc_dir_mask is None else bc_dir_mask.astype(np.float32),
            bc_dir_value=None if bc_dir_value is None else bc_dir_value.astype(np.float32),
            coord_source=coord_source,
            permittivity_source="provided" if (self.geometry_root / "eps.npy").is_file() else "unit",
        )

    def get(self, geom_ref: dict[str, object] | None = None) -> GeometryContext:
        norm = normalize_geom_ref(geom_ref)
        if "geom_param" in norm:
            raise ValueError("provider_mode=fixed does not allow geom_ref.geom_param")
        if "alternative_id" in norm:
            raise ValueError("provider_mode=fixed does not allow geom_ref.alternative_id")
        if self._ctx is None:
            self._ctx = self._build()
        return self._ctx


class ParametricPartsGeometryProvider:
    """Manifest-strict provider that rebuilds geometry context from part parameters."""

    provider_mode: str = PROVIDER_MODE_PARAMETRIC_PARTS
    supports_geom_param: bool = True

    def __init__(self, dataset_root: str | Path, *, coord_grid_source: str = "normalized"):
        self._base_provider = FixedGeometryProvider(dataset_root, coord_grid_source=coord_grid_source)
        self.geometry_root = self._base_provider.geometry_root
        self.dataset_root = self._base_provider.dataset_root
        self._manifest_path = self.geometry_root / "parts_manifest.json"
        self._parts_pack_path = self.geometry_root / "parts_pack.npz"
        self._manifest: dict[str, Any] | None = None
        self._part_ids: list[str] | None = None
        self._mask_stack: np.ndarray | None = None
        self._param_specs: dict[str, dict[str, Any]] | None = None
        self._ctx_cache: dict[str, GeometryContext] = {}

    @staticmethod
    def _iter_neighbors(arr: np.ndarray) -> list[np.ndarray]:
        p = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
        return [
            p[:-2, :-2],
            p[:-2, 1:-1],
            p[:-2, 2:],
            p[1:-1, :-2],
            p[1:-1, 1:-1],
            p[1:-1, 2:],
            p[2:, :-2],
            p[2:, 1:-1],
            p[2:, 2:],
        ]

    @classmethod
    def _dilate_binary(cls, mask: np.ndarray, steps: int) -> np.ndarray:
        out = (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.float32)
        for _ in range(max(0, int(steps))):
            neigh = cls._iter_neighbors(out)
            out = np.maximum.reduce(neigh).astype(np.float32)
        return out

    @classmethod
    def _erode_binary(cls, mask: np.ndarray, steps: int) -> np.ndarray:
        out = (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.float32)
        for _ in range(max(0, int(steps))):
            neigh = cls._iter_neighbors(out)
            out = np.minimum.reduce(neigh).astype(np.float32)
        return out

    @classmethod
    def _morph_binary(cls, mask: np.ndarray, delta: float, scale_ref: int) -> np.ndarray:
        steps = int(round(abs(float(delta)) * float(max(1, int(scale_ref)))))
        if steps <= 0:
            return (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.float32)
        if float(delta) > 0.0:
            return cls._dilate_binary(mask, steps)
        return cls._erode_binary(mask, steps)

    @staticmethod
    def _center_of_mask(mask: np.ndarray) -> tuple[float, float]:
        yy, xx = np.nonzero(mask > 0.5)
        if len(xx) == 0:
            return 0.5, 0.5
        h, w = mask.shape
        cx = float(np.mean(xx)) / float(max(w - 1, 1))
        cy = float(np.mean(yy)) / float(max(h - 1, 1))
        return cx, cy

    @staticmethod
    def _warp_mask_affine(
        mask: np.ndarray,
        *,
        tx: float,
        ty: float,
        scale_x: float,
        scale_y: float,
        rotation_deg: float,
    ) -> np.ndarray:
        src = (np.asarray(mask, dtype=np.float32) > 0.5).astype(np.float32)
        h, w = src.shape
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)
        yv, xv = np.meshgrid(yy, xx, indexing="ij")
        cx, cy = ParametricPartsGeometryProvider._center_of_mask(src)
        sx = float(scale_x)
        sy = float(scale_y)
        if sx <= 0.0 or sy <= 0.0:
            raise ValueError("part scale_x/scale_y must be > 0")
        theta = np.deg2rad(float(rotation_deg))
        c = float(np.cos(theta))
        s = float(np.sin(theta))
        x_rel = xv - np.float32(cx) - np.float32(tx)
        y_rel = yv - np.float32(cy) - np.float32(ty)
        x_rot = c * x_rel + s * y_rel
        y_rot = -s * x_rel + c * y_rel
        x_src = x_rot / np.float32(sx) + np.float32(cx)
        y_src = y_rot / np.float32(sy) + np.float32(cy)
        ix = np.clip(np.rint(x_src * np.float32(max(w - 1, 1))).astype(np.int64), 0, max(w - 1, 0))
        iy = np.clip(np.rint(y_src * np.float32(max(h - 1, 1))).astype(np.int64), 0, max(h - 1, 0))
        return src[iy, ix].astype(np.float32)

    @staticmethod
    def _rect_mask_from_layout(
        coord_grid: np.ndarray,
        *,
        r_center: float,
        z_center: float,
        width: float,
        height: float,
    ) -> np.ndarray:
        coord = np.asarray(coord_grid, dtype=np.float32)
        if coord.ndim != 3 or coord.shape[0] < 2:
            raise ValueError(f"coord_grid must be [2,H,W] for layout params, got {coord.shape}")
        w = float(width)
        h = float(height)
        if w < 0.0 or h < 0.0:
            raise ValueError("layout width/height must be >= 0")
        if w == 0.0 or h == 0.0:
            return np.zeros(coord.shape[1:], dtype=np.float32)
        rr = coord[0]
        zz = coord[1]
        return ((np.abs(rr - float(r_center)) <= 0.5 * w) & (np.abs(zz - float(z_center)) <= 0.5 * h)).astype(np.float32)

    def _load_manifest_and_pack(self, base_ctx: GeometryContext) -> None:
        if self._manifest is not None and self._part_ids is not None and self._mask_stack is not None and self._param_specs is not None:
            return
        if not self._manifest_path.exists():
            raise FileNotFoundError(f"provider_mode=parametric_parts requires {self._manifest_path}")
        if not self._parts_pack_path.exists():
            raise FileNotFoundError(f"provider_mode=parametric_parts requires {self._parts_pack_path}")
        manifest = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("parts_manifest.json must be a JSON object")
        part_semantics = str(manifest.get("part_semantics", "simultaneous")).strip().lower()
        if part_semantics not in {"simultaneous", "alternatives"}:
            raise ValueError(
                "parts_manifest.json part_semantics must be one of: simultaneous, alternatives; "
                f"got={part_semantics!r}"
            )
        param_specs_raw = manifest.get("param_specs")
        if not isinstance(param_specs_raw, dict) or len(param_specs_raw) == 0:
            raise ValueError("parts_manifest.json must include non-empty param_specs object")
        manifest_part_ids_raw = manifest.get("part_ids")
        manifest_part_ids: list[str] | None = None
        if manifest_part_ids_raw is not None:
            if not isinstance(manifest_part_ids_raw, list):
                raise ValueError("parts_manifest.json part_ids must be a list when provided")
            manifest_part_ids = [str(v).strip() for v in manifest_part_ids_raw]
            if any(not v for v in manifest_part_ids):
                raise ValueError("parts_manifest.json part_ids must not contain empty strings")
            if len(set(manifest_part_ids)) != len(manifest_part_ids):
                raise ValueError("parts_manifest.json part_ids must be unique")
        with np.load(self._parts_pack_path, allow_pickle=True) as pack:
            if "mask_stack" not in pack:
                raise ValueError("parts_pack.npz must include mask_stack")
            mask_stack = np.asarray(pack["mask_stack"], dtype=np.float32)
            if mask_stack.ndim != 3:
                raise ValueError("parts_pack.npz mask_stack must be [P,H,W]")
            if not np.all(np.isfinite(mask_stack)):
                raise ValueError("parts_pack.npz mask_stack must contain only finite values")
            if tuple(mask_stack.shape[1:]) != tuple(base_ctx.mask_plasma.shape):
                raise ValueError(
                    "parts_pack.npz mask_stack spatial shape mismatch: "
                    f"expected={tuple(base_ctx.mask_plasma.shape)} got={tuple(mask_stack.shape[1:])}"
                )
            if "part_ids" in pack:
                part_ids = [str(v).strip() for v in np.asarray(pack["part_ids"]).reshape(-1).tolist()]
            else:
                part_ids = [str(v).strip() for v in list(manifest.get("part_ids", []))]
            if any(not v for v in part_ids):
                raise ValueError("parts_pack part_ids must not contain empty strings")
            if len(set(part_ids)) != len(part_ids):
                raise ValueError("parts_pack part_ids must be unique")
            if manifest_part_ids is not None and part_ids and part_ids != manifest_part_ids:
                raise ValueError(
                    "parts_manifest.json part_ids and parts_pack.npz part_ids must match exactly; "
                    f"manifest={manifest_part_ids}, pack={part_ids}"
                )
            if len(part_ids) != int(mask_stack.shape[0]):
                raise ValueError(
                    "parts_pack.npz part_ids length mismatch with mask_stack[0]: "
                    f"{len(part_ids)} != {int(mask_stack.shape[0])}"
                )
        if part_semantics == "alternatives":
            default_alternative_id = str(manifest.get("default_alternative_id", part_ids[0] if part_ids else "")).strip()
            if default_alternative_id not in set(part_ids):
                raise ValueError(
                    "parts_manifest.json default_alternative_id must reference part_ids; "
                    f"got={default_alternative_id!r}, known={part_ids}"
                )
        part_set = set(part_ids)
        specs: dict[str, dict[str, Any]] = {}
        for key, raw_spec in param_specs_raw.items():
            name = str(key).strip()
            if not name:
                raise ValueError("parts_manifest param_specs keys must be non-empty strings")
            spec = dict(raw_spec) if isinstance(raw_spec, dict) else {"default": raw_spec}
            part_match = _PART_PARAM_RE.match(name)
            layout_match = _LAYOUT_PARAM_RE.match(name)
            if part_match is not None:
                part_id = str(part_match.group("part_id"))
                if part_id not in part_set:
                    raise ValueError(
                        f"parts_manifest param key references unknown part id: {name!r}; known={sorted(part_set)}"
                    )
            elif layout_match is not None:
                part_id = str(layout_match.group("part_id"))
                if part_id not in part_set:
                    raise ValueError(
                        f"parts_manifest layout key references unknown part id: {name!r}; known={sorted(part_set)}"
                    )
            elif _GAP_PARAM_RE.match(name) is not None:
                pass
            elif _OFFSET_PARAM_RE.match(name) is not None:
                pass
            else:
                raise ValueError(
                    "parts_manifest param key is unsupported. "
                    "Use part.<id>.(tx|ty|scale_x|scale_y|rotation_deg|fillet), "
                    "layout.<id>.(r_center|z_center|width|height), gap.<name>, or offset.(x|y|tx|ty). "
                    f"got={name!r}"
                )
            spec_min = None
            spec_max = None
            if "min" in spec:
                spec_min = float(spec["min"])
                if not np.isfinite(spec_min):
                    raise ValueError(f"parts_manifest param_specs[{name!r}].min must be finite")
            if "max" in spec:
                spec_max = float(spec["max"])
                if not np.isfinite(spec_max):
                    raise ValueError(f"parts_manifest param_specs[{name!r}].max must be finite")
            if spec_min is not None and spec_max is not None and spec_min > spec_max:
                raise ValueError(
                    f"parts_manifest param_specs[{name!r}] requires min <= max; got min={spec_min}, max={spec_max}"
                )
            if "default" in spec:
                spec_default = float(spec["default"])
                if not np.isfinite(spec_default):
                    raise ValueError(f"parts_manifest param_specs[{name!r}].default must be finite")
                if spec_min is not None and spec_default < spec_min:
                    raise ValueError(
                        f"parts_manifest param_specs[{name!r}].default must be >= min ({spec_min}); got {spec_default}"
                    )
                if spec_max is not None and spec_default > spec_max:
                    raise ValueError(
                        f"parts_manifest param_specs[{name!r}].default must be <= max ({spec_max}); got {spec_default}"
                    )
            specs[name] = spec
        self._manifest = manifest
        self._part_ids = part_ids
        self._mask_stack = mask_stack
        self._param_specs = specs

    def _resolve_effective_params(self, requested: dict[str, float]) -> dict[str, float]:
        if self._param_specs is None:
            raise RuntimeError("param specs are not loaded")
        out: dict[str, float] = {}
        for key, spec in self._param_specs.items():
            part_match = _PART_PARAM_RE.match(key)
            default = spec.get("default")
            if default is None and part_match is not None:
                attr = str(part_match.group("name"))
                default = 1.0 if attr in {"scale_x", "scale_y"} else 0.0
            if default is None:
                default = 0.0
            out[key] = float(default)
        unknown = sorted(set(requested.keys()) - set(out.keys()))
        if unknown:
            raise ValueError(
                "geom_param contains keys not declared in parts_manifest.param_specs: "
                f"{unknown}"
            )
        for key, value in requested.items():
            out[key] = float(value)
        for key, value in out.items():
            if not np.isfinite(value):
                raise ValueError(f"geom_param[{key!r}] must be finite; got={value!r}")
            spec = self._param_specs[key]
            if "min" in spec and value < float(spec["min"]):
                raise ValueError(f"geom_param[{key!r}] must be >= {float(spec['min'])}; got={value}")
            if "max" in spec and value > float(spec["max"]):
                raise ValueError(f"geom_param[{key!r}] must be <= {float(spec['max'])}; got={value}")
        return out

    def _build_context_for_params(
        self,
        *,
        base_ctx: GeometryContext,
        params: dict[str, float],
        geom_id: str,
        alternative_id: str | None = None,
    ) -> GeometryContext:
        if self._part_ids is None or self._mask_stack is None:
            raise RuntimeError("parts data is not loaded")
        h, w = base_ctx.mask_plasma.shape
        global_tx = float(params.get("offset.x", params.get("offset.tx", 0.0)))
        global_ty = float(params.get("offset.y", params.get("offset.ty", 0.0)))
        per_part_masks: list[np.ndarray] = []
        manifest = dict(self._manifest or {})
        part_semantics = str(manifest.get("part_semantics", "simultaneous")).strip().lower()
        selected_id: str | None = None
        indexed_parts = list(enumerate(self._part_ids))
        structure_mask_base: np.ndarray | None = None
        mask_sources: list[tuple[str, str, np.ndarray]] = []
        if part_semantics == "alternatives":
            selected_id = str(
                alternative_id
                or (geom_id if geom_id in set(self._part_ids) else "")
                or manifest.get("default_alternative_id", self._part_ids[0] if self._part_ids else "")
            ).strip()
            if selected_id not in set(self._part_ids):
                raise ValueError(
                    f"unknown alternative structure id={selected_id!r}; known={self._part_ids}"
                )
            selected_idx = self._part_ids.index(selected_id)
            indexed_parts = [(selected_idx, selected_id)]
            structure_map = manifest.get("structure_npz_by_alternative", {})
            if isinstance(structure_map, dict) and selected_id in structure_map:
                structure_path = Path(str(structure_map[selected_id]))
                if not structure_path.is_absolute():
                    structure_path = self.dataset_root / structure_path
                if not structure_path.exists():
                    raise FileNotFoundError(
                        f"structure npz not found for alternative={selected_id!r}: {structure_path}"
                    )
                with np.load(structure_path, allow_pickle=True) as structure:
                    if "part_mask_stack" not in structure.files or "mask_plasma" not in structure.files:
                        raise ValueError(
                            "alternative structure npz must include mask_plasma and part_mask_stack: "
                            f"{structure_path}"
                        )
                    selected_stack = np.asarray(structure["part_mask_stack"], dtype=np.float32)
                    structure_mask_base = np.asarray(structure["mask_plasma"], dtype=np.float32)
                    if "part_ids" in structure.files:
                        selected_part_ids = [
                            str(v).strip() for v in np.asarray(structure["part_ids"]).reshape(-1).tolist()
                        ]
                    else:
                        selected_part_ids = [f"{selected_id}_{idx:02d}" for idx in range(selected_stack.shape[0])]
                if selected_stack.ndim != 3 or tuple(selected_stack.shape[1:]) != (h, w):
                    raise ValueError(
                        f"alternative structure part_mask_stack must be [P,{h},{w}]; got={selected_stack.shape}"
                    )
                if structure_mask_base.shape != (h, w):
                    raise ValueError(
                        f"alternative structure mask_plasma must be [{h},{w}]; got={structure_mask_base.shape}"
                    )
                if len(selected_part_ids) != selected_stack.shape[0] or any(not v for v in selected_part_ids):
                    raise ValueError("alternative structure part_ids must match part_mask_stack slots")
                if not np.all(np.isfinite(selected_stack)) or not np.all(np.isfinite(structure_mask_base)):
                    raise ValueError("alternative structure npz arrays must contain only finite values")
                mask_sources = [
                    (selected_part_ids[idx], selected_id, selected_stack[idx])
                    for idx in range(selected_stack.shape[0])
                ]
        elif alternative_id is not None:
            raise ValueError(
                "geom_ref.alternative_id requires "
                "parts_manifest.json part_semantics='alternatives'"
            )
        if not mask_sources:
            mask_sources = [
                (part_id, part_id, self._mask_stack[idx]) for idx, part_id in indexed_parts
            ]
        region_part_ids = [region_part_id for region_part_id, _, _ in mask_sources]
        for region_part_id, param_part_id, source_mask in mask_sources:
            layout_prefix = f"layout.{param_part_id}."
            has_layout = any((layout_prefix + key) in params for key in ("r_center", "z_center", "width", "height"))
            if has_layout:
                missing = [key for key in ("r_center", "z_center", "width", "height") if (layout_prefix + key) not in params]
                if missing:
                    raise ValueError(
                        f"layout params for {param_part_id} require r_center/z_center/width/height; missing={missing}"
                    )
                per_part_masks.append(
                    self._rect_mask_from_layout(
                        base_ctx.coord_grid,
                        r_center=float(params[layout_prefix + "r_center"]),
                        z_center=float(params[layout_prefix + "z_center"]),
                        width=float(params[layout_prefix + "width"]),
                        height=float(params[layout_prefix + "height"]),
                    ).astype(np.float32)
                )
                continue
            prefix = f"part.{param_part_id}."
            tx = float(params.get(prefix + "tx", 0.0)) + global_tx
            ty = float(params.get(prefix + "ty", 0.0)) + global_ty
            sx = float(params.get(prefix + "scale_x", 1.0))
            sy = float(params.get(prefix + "scale_y", 1.0))
            rot = float(params.get(prefix + "rotation_deg", 0.0))
            fillet = float(params.get(prefix + "fillet", 0.0))
            warped = self._warp_mask_affine(
                source_mask,
                tx=tx,
                ty=ty,
                scale_x=sx,
                scale_y=sy,
                rotation_deg=rot,
            )
            warped = self._morph_binary(warped, delta=fillet, scale_ref=max(h, w))
            per_part_masks.append(warped.astype(np.float32))
        union_solid = np.maximum.reduce(per_part_masks).astype(np.float32) if per_part_masks else np.zeros((h, w), dtype=np.float32)
        gap_delta = float(sum(value for key, value in params.items() if _GAP_PARAM_RE.match(key) is not None))
        if gap_delta != 0.0:
            union_solid = self._morph_binary(union_solid, delta=gap_delta, scale_ref=max(h, w))
        mask_base_source = base_ctx.mask_plasma if structure_mask_base is None else structure_mask_base
        mask_base = (np.asarray(mask_base_source, dtype=np.float32) > 0.5).astype(np.float32)
        plasma_mode = str(manifest.get("plasma_mode", "subtract_solid")).strip().lower()
        if plasma_mode == "preserve":
            mask_plasma = mask_base.astype(np.float32)
        elif plasma_mode in {"subtract_solid", "solid_exclusion"}:
            mask_plasma = (mask_base * (1.0 - union_solid)).astype(np.float32)
        else:
            raise ValueError(
                "parts_manifest.json plasma_mode must be one of: preserve, subtract_solid; "
                f"got={plasma_mode!r}"
            )
        if float(np.sum(mask_plasma)) <= 0.0:
            raise ValueError("parametric_parts geom_param produced empty plasma region")
        distance_signed = build_signed_distance_fields(mask_plasma).astype(np.float32)
        bc_mask = (
            np.zeros_like(mask_plasma, dtype=np.float32)
            if base_ctx.bc_dir_mask is None
            else np.asarray(base_ctx.bc_dir_mask, dtype=np.float32)
        )
        distance_any, dist0 = build_distance_fields(mask_plasma, bc_mask)
        regions = dict(base_ctx.regions or {})
        regions["solid_union_mask"] = union_solid.astype(np.float32)
        regions["part_mask_stack"] = np.stack(per_part_masks, axis=0).astype(np.float32) if per_part_masks else np.zeros((0, h, w), dtype=np.float32)
        regions["part_ids"] = np.asarray(region_part_ids, dtype=object)
        if selected_id is not None:
            regions["alternative_id"] = np.asarray(selected_id)
        regions["part_semantics"] = np.asarray(part_semantics)
        effective_params = dict(params)
        regions["geom_param_values"] = np.array([params[k] for k in sorted(params.keys())], dtype=np.float32)
        regions["geom_param_keys"] = np.array(sorted(params.keys()), dtype=object)
        regions["geom_param_effective_values"] = np.array(
            [effective_params[k] for k in sorted(effective_params.keys())],
            dtype=np.float32,
        )
        regions["geom_param_effective_keys"] = np.array(sorted(effective_params.keys()), dtype=object)
        return GeometryContext(
            mask_plasma=mask_plasma.astype(np.float32),
            distance_any=np.asarray(distance_any, dtype=np.float32),
            dist0=np.asarray(dist0, dtype=np.float32),
            eps=np.asarray(base_ctx.eps, dtype=np.float32),
            coord_grid=np.asarray(base_ctx.coord_grid, dtype=np.float32),
            distance_signed=np.asarray(distance_signed, dtype=np.float32),
            regions=regions,
            ops=dict(base_ctx.ops or {"hx": 1.0, "hy": 1.0}),
            bc_dir_mask=None if base_ctx.bc_dir_mask is None else np.asarray(base_ctx.bc_dir_mask, dtype=np.float32),
            bc_dir_value=None if base_ctx.bc_dir_value is None else np.asarray(base_ctx.bc_dir_value, dtype=np.float32),
            coord_source=str(base_ctx.coord_source),
            domain_kind=base_ctx.domain_kind,
            permittivity_source=base_ctx.permittivity_source,
        )

    @staticmethod
    def _cache_key(*, geom_id: str, params: dict[str, float], alternative_id: str | None = None) -> str:
        payload = json.dumps(
            {
                "geom_id": str(geom_id),
                "alternative_id": None if alternative_id is None else str(alternative_id),
                "geom_param": {k: float(params[k]) for k in sorted(params.keys())},
            },
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
        )
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def get(self, geom_ref: dict[str, object] | None = None) -> GeometryContext:
        norm = normalize_geom_ref(geom_ref)
        base_ctx = self._base_provider.get({"geom_id": str(norm.get("geom_id", "default"))})
        alternative_id = str(norm["alternative_id"]) if "alternative_id" in norm else None
        if "geom_param" not in norm and alternative_id is None:
            if not self._manifest_path.exists():
                return base_ctx
            manifest_preview = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            if str(dict(manifest_preview).get("part_semantics", "simultaneous")).strip().lower() != "alternatives":
                return base_ctx
        self._load_manifest_and_pack(base_ctx)
        manifest = dict(self._manifest or {})
        part_semantics = str(manifest.get("part_semantics", "simultaneous")).strip().lower()
        if part_semantics != "alternatives" and "geom_param" not in norm and alternative_id is None:
            return base_ctx
        if part_semantics == "alternatives" and alternative_id is None:
            geom_id = str(norm.get("geom_id", "default"))
            if self._part_ids is not None and geom_id in set(self._part_ids):
                alternative_id = geom_id
            else:
                alternative_id = str(manifest.get("default_alternative_id", "")).strip() or None
        params = self._resolve_effective_params(dict(norm.get("geom_param", {})))
        cache_key = self._cache_key(
            geom_id=str(norm.get("geom_id", "default")),
            params=params,
            alternative_id=alternative_id,
        )
        if cache_key not in self._ctx_cache:
            self._ctx_cache[cache_key] = self._build_context_for_params(
                base_ctx=base_ctx,
                params=params,
                geom_id=str(norm.get("geom_id", "default")),
                alternative_id=alternative_id,
            )
        return self._ctx_cache[cache_key]


class FullGridGeometryProvider:
    """Declared normalized grid support without a measured plasma geometry."""

    provider_mode = PROVIDER_MODE_FIXED
    supports_geom_param = False

    def __init__(self, shape: tuple[int, int], *, geometry_root: Path, coord_source: str):
        mask = np.ones(shape, dtype=np.float32)
        distance, dist0 = build_distance_fields(mask)
        self._ctx = GeometryContext(
            mask_plasma=mask,
            distance_any=distance,
            dist0=dist0,
            eps=np.ones(shape, dtype=np.float32),
            coord_grid=_coordinate_grid(geometry_root, shape, coord_source),
            distance_signed=build_signed_distance_fields(mask),
            coord_source=coord_source,
            domain_kind="all_domain",
            permittivity_source="unit",
        )

    def get(self, geom_ref: dict[str, object] | None = None) -> GeometryContext:
        ref = normalize_geom_ref(geom_ref)
        if "geom_param" in ref or "alternative_id" in ref:
            raise ValueError("An all-domain grid has no alternative or parametric geometry")
        return self._ctx


def build_geometry_provider(
    dataset_root: str | Path,
    *,
    provider_mode: Any = PROVIDER_MODE_FIXED,
    coord_grid_source: str = "normalized",
    grid_shape: tuple[int, int] | None = None,
    allow_full_domain: bool = False,
) -> GeometryProviderLike:
    mode = normalize_provider_mode(provider_mode)
    if mode == PROVIDER_MODE_FIXED:
        root = Path(dataset_root)
        has_mask = (root / "mask_plasma.npy").is_file() or (root / "geometry" / "mask_plasma.npy").is_file()
        if allow_full_domain and not has_mask:
            if grid_shape is None:
                raise ValueError("An all-domain grid requires a known grid shape")
            coordinate_assets = ("coord_grid.npy", "r_coords.npy", "z_coords.npy")
            coordinate_root = root if any((root / name).is_file() for name in coordinate_assets) else root / "geometry"
            return FullGridGeometryProvider(tuple(grid_shape), geometry_root=coordinate_root, coord_source=coord_grid_source)
        return FixedGeometryProvider(dataset_root, coord_grid_source=coord_grid_source)
    if mode == PROVIDER_MODE_PARAMETRIC_PARTS:
        return ParametricPartsGeometryProvider(dataset_root, coord_grid_source=coord_grid_source)
    raise ValueError(f"Unsupported provider_mode: {provider_mode!r}")


__all__ = [
    "GeometryProviderLike",
    "PROVIDER_MODE_FIXED",
    "PROVIDER_MODE_PARAMETRIC_PARTS",
    "PROVIDER_MODES",
    "FixedGeometryProvider",
    "ParametricPartsGeometryProvider",
    "build_geometry_provider",
    "normalize_geom_ref",
    "normalize_provider_mode",
]
