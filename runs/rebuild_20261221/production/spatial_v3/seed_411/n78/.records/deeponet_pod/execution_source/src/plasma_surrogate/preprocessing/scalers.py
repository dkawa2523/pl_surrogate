"""Simple scalers and fitting helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Scaler:
    """Fitted affine transform. Min/max retains the measured extrema even on constant columns."""

    kind: str
    offset: np.ndarray
    scale: np.ndarray
    maximum: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.offset.shape != self.scale.shape or not np.all(np.isfinite(self.offset)):
            raise ValueError(f"{self.kind} scaler has invalid fitted coefficients")
        if not np.all(np.isfinite(self.scale) & (self.scale > 0)):
            raise ValueError(f"{self.kind} scaler requires a finite positive scale")

    @classmethod
    def fit(cls, kind: str, values: np.ndarray) -> "Scaler":
        x = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(x)):
            raise ValueError(f"{kind} scaler cannot fit non-finite values")
        kind = kind.strip().lower()
        if kind == "none":
            return cls(kind, np.array(0.), np.array(1.))
        if kind == "zscore":
            center, scale = x.mean(axis=0), x.std(axis=0)
        elif kind == "robust":
            low, center, high = np.quantile(x, [0.25, 0.5, 0.75], axis=0)
            scale = high - low
        elif kind == "minmax":
            return cls._minmax(x.min(axis=0), x.max(axis=0))
        else:
            raise ValueError(f"Unknown scaler type: {kind!r}")
        return cls(kind, center, np.where(scale < 1e-12, 1.0, scale))

    @classmethod
    def _minmax(cls, lo: np.ndarray, hi: np.ndarray) -> "Scaler":
        if lo.shape != hi.shape or np.any(hi < lo):
            raise ValueError("minmax scaler requires matching min <= max")
        span = hi - lo
        return cls("minmax", lo, np.where(span < 1e-12, 1.0, span), hi)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - self.offset) / self.scale

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        restored = np.asarray(values, dtype=np.float64) * self.scale + self.offset
        if not np.all(np.isfinite(restored)):
            raise ValueError(f"{self.kind} inverse_transform produced non-finite values")
        return restored

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "none":
            return {"type": "none"}
        a, b = _COEFFICIENTS[self.kind]
        second = self.maximum if self.kind == "minmax" else self.scale
        return {"type": self.kind, a: self.offset.tolist(), b: second.tolist()}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Scaler":
        kind = str(raw.get("type", "")).strip().lower()
        if kind == "none":
            return cls(kind, np.array(0.), np.array(1.))
        if kind not in _COEFFICIENTS:
            raise ValueError(f"Unknown scaler type: {kind!r}")
        a, b = _COEFFICIENTS[kind]
        if a not in raw or b not in raw:
            raise ValueError(f"{kind} scaler requires fitted {a} and {b}")
        first, second = (np.asarray(raw[key], dtype=np.float64) for key in (a, b))
        return cls._minmax(first, second) if kind == "minmax" else cls(kind, first, second)


_COEFFICIENTS = {"zscore": ("mean", "std"), "robust": ("median", "iqr"), "minmax": ("min", "max")}
_ALLOWED_VALUE_TRANSFORMS = {"identity", "log10", "log10_floor", "log1p", "signed_log1p"}
_ALLOWED_SCALERS = {"none", *_COEFFICIENTS}
_ALLOWED_FIT_SCOPES = {"all", "plasma_only"}
_ALLOWED_CLIP_MODES = {"none", "quantile", "physical_bounds"}


def _to_float32_checked(values: np.ndarray, *, label: str) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.asarray(values, dtype=np.float64).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{label} produced non-finite float32 values")
    return out


def _normalize_target_transform_spec(
    var: str,
    raw: dict[str, Any] | None,
    *,
    default_scaler: str,
    default_fit_scope: str,
) -> dict[str, Any]:
    spec = raw or {}
    unknown = set(spec) - {"value_transform", "scaler", "fit_scope", "clip", "floor"}
    if unknown:
        raise ValueError(f"target_transforms.{var} has unsupported keys: {sorted(unknown)}")
    value_transform = str(spec.get("value_transform", "identity")).strip().lower()
    if value_transform not in _ALLOWED_VALUE_TRANSFORMS:
        raise ValueError(f"target_transforms.{var}.value_transform must be one of: {sorted(_ALLOWED_VALUE_TRANSFORMS)}")
    scaler_kind = str(spec.get("scaler", default_scaler)).strip().lower()
    if scaler_kind not in _ALLOWED_SCALERS:
        raise ValueError(f"target_transforms.{var}.scaler must be one of: {sorted(_ALLOWED_SCALERS)}")
    fit_scope = str(spec.get("fit_scope", default_fit_scope)).strip().lower()
    if fit_scope not in _ALLOWED_FIT_SCOPES:
        raise ValueError(f"target_transforms.{var}.fit_scope must be one of: {sorted(_ALLOWED_FIT_SCOPES)}")
    floor_raw = spec.get("floor", 0.0)
    floor = 0.0 if floor_raw is None else float(floor_raw)
    if not np.isfinite(floor):
        raise ValueError(f"target_transforms.{var}.floor must be finite")
    clip_raw = dict(spec.get("clip", {}))
    clip_mode = str(clip_raw.get("mode", "none")).strip().lower()
    if clip_mode not in _ALLOWED_CLIP_MODES:
        raise ValueError(f"target_transforms.{var}.clip.mode must be one of: {sorted(_ALLOWED_CLIP_MODES)}")
    clip_spec: dict[str, Any] = {"mode": clip_mode}
    if clip_mode == "quantile":
        q_low = float(clip_raw.get("q_low", 0.01))
        q_high = float(clip_raw.get("q_high", 0.99))
        if not (0.0 <= q_low < q_high <= 1.0):
            raise ValueError(f"target_transforms.{var}.clip requires 0 <= q_low < q_high <= 1")
        clip_spec["q_low"] = q_low
        clip_spec["q_high"] = q_high
    elif clip_mode == "physical_bounds":
        if "min" not in clip_raw or "max" not in clip_raw:
            raise ValueError(f"target_transforms.{var}.clip physical_bounds requires min and max")
        physical_min = float(clip_raw["min"])
        physical_max = float(clip_raw["max"])
        if not np.isfinite(physical_min) or not np.isfinite(physical_max) or physical_min >= physical_max:
            raise ValueError(
                f"target_transforms.{var}.clip physical_bounds requires finite min < max"
            )
        transformed = _apply_value_transform(
            np.asarray([[physical_min], [physical_max]], dtype=np.float64),
            mode=value_transform,
            var=var,
            floor=floor,
        ).reshape(-1)
        clip_spec.update(
            {
                "min": physical_min,
                "max": physical_max,
                "clip_low": float(transformed[0]),
                "clip_high": float(transformed[1]),
            }
        )
    return {
        "value_transform": value_transform,
        "scaler": scaler_kind,
        "fit_scope": fit_scope,
        "clip": clip_spec,
        "floor": floor,
    }


def _apply_value_transform(
    values: np.ndarray,
    *,
    mode: str,
    var: str,
    floor: float = 0.0,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if mode == "identity":
        return arr
    if mode == "log10":
        if np.any(arr <= 0.0):
            raise ValueError(f"target_transforms.{var}.value_transform=log10 requires strictly positive values")
        return np.log10(arr.astype(np.float64)).astype(np.float32)
    if mode == "log10_floor":
        f = max(float(floor), 1.0e-30)
        return np.log10(np.maximum(arr.astype(np.float64), f)).astype(np.float32)
    if mode == "log1p":
        x = arr.astype(np.float64)
        x = np.maximum(x, float(floor))
        if np.any(x <= -1.0):
            raise ValueError(f"target_transforms.{var}.value_transform=log1p requires values > -1")
        return np.log1p(x).astype(np.float32)
    if mode == "signed_log1p":
        x = arr.astype(np.float64)
        return (np.sign(x) * np.log1p(np.abs(x))).astype(np.float32)
    raise ValueError(f"Unsupported value_transform: {mode}")


def _apply_inverse_value_transform(
    values: np.ndarray,
    *,
    mode: str,
    floor: float = 0.0,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if mode == "identity":
        return arr
    if mode in {"log10", "log10_floor"}:
        with np.errstate(over="ignore", invalid="ignore"):
            out = np.power(10.0, arr)
        floor_eff = max(float(floor), 1.0e-30) if mode == "log10_floor" else float(floor)
        out = np.maximum(out, floor_eff)
        if not np.all(np.isfinite(out)):
            raise ValueError(f"target inverse value_transform={mode} produced non-finite values")
        return out
    if mode == "log1p":
        with np.errstate(over="ignore", invalid="ignore"):
            out = np.expm1(arr)
        out = np.maximum(out, float(floor))
        return out
    if mode == "signed_log1p":
        with np.errstate(over="ignore", invalid="ignore"):
            return np.sign(arr) * np.expm1(np.abs(arr))
    raise ValueError(f"Unsupported value_transform: {mode}")


def _clip_target(values: np.ndarray, var: str, clip: dict[str, Any]) -> np.ndarray:
    mode = clip.get("mode", "none")
    if mode == "none":
        return values
    if mode not in _ALLOWED_CLIP_MODES:
        raise ValueError(f"target_transforms.{var}.clip mode is invalid: {mode!r}")
    if "clip_low" not in clip or "clip_high" not in clip:
        raise ValueError(f"target_transforms.{var}.clip {mode} artifact is missing fitted clip_low/clip_high")
    lo, hi = float(clip["clip_low"]), float(clip["clip_high"])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo > hi:
        raise ValueError(f"target_transforms.{var}.clip has invalid fitted bounds: {lo}, {hi}")
    return np.clip(values, lo, hi)


def _transform_target(
    values: np.ndarray, var: str, scaler: Scaler, spec: dict[str, Any], *, inverse: bool = False,
) -> np.ndarray:
    mode = spec.get("value_transform", "identity")
    floor = float(spec.get("floor") or 0.0)
    clip = spec.get("clip", {})
    flat = np.asarray(values).reshape(-1, 1)
    if not np.all(np.isfinite(flat)):
        raise ValueError(f"target '{var}' transform input contains non-finite values")
    if inverse:
        # Clip predictions before exponentiation in the same space as during fit.
        clipped = _clip_target(scaler.inverse_transform(flat), var, clip)
        out = _apply_inverse_value_transform(clipped, mode=mode, floor=floor)
    else:
        transformed = _apply_value_transform(flat, mode=mode, var=var, floor=floor)
        out = scaler.transform(_clip_target(transformed, var, clip))
    return _to_float32_checked(out.reshape(np.shape(values)), label=f"target '{var}' transform")


@dataclass
class TransformBundle:
    """Train-only fitted conditions and targets in schema order."""

    cond_scaler: Scaler
    y_scalers: dict[str, Scaler]
    y_order: list[str]
    cond_dim: int
    fit_policy: str = "all"
    mask_applied: bool = False
    target_transforms: dict[str, dict[str, Any]] = field(default_factory=dict)

    def transform_cond(self, cond_matrix: np.ndarray) -> np.ndarray:
        arr = np.asarray(cond_matrix, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"transform_cond expects cond_matrix with shape [N,D], got ndim={arr.ndim}")
        if arr.shape[1] != self.cond_dim:
            raise ValueError(f"transform_cond cond feature dim mismatch: expected {self.cond_dim}, got {arr.shape[1]}")
        return _to_float32_checked(self.cond_scaler.transform(arr), label="transform_cond")

    def _apply_var(self, var: str, values: np.ndarray, *, inverse: bool = False) -> np.ndarray:
        if var not in self.y_scalers:  # Auxiliary model heads are already in physical units.
            return np.asarray(values, dtype=np.float32)
        return _transform_target(values, var, self.y_scalers[var], self.target_transforms.get(var, {}), inverse=inverse)

    def transform_field_dict(self, fields: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {var: self._apply_var(var, val) for var, val in fields.items()}

    def inverse_field_dict(self, fields: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {var: self._apply_var(var, val, inverse=True) for var, val in fields.items()}

    def transform_fields(self, fields: np.ndarray) -> np.ndarray:
        arr = np.asarray(fields, dtype=np.float32).copy()
        for i, var in enumerate(self.y_order):
            arr[:, i] = self._apply_var(var, arr[:, i])
        return arr

    def to_dict(self) -> dict[str, Any]:
        return {
            "cond_scaler": self.cond_scaler.to_dict(),
            "y_scalers": {k: v.to_dict() for k, v in self.y_scalers.items()},
            "y_order": list(self.y_order),
            "cond_dim": self.cond_dim,
            "fit_policy": str(self.fit_policy),
            "mask_applied": bool(self.mask_applied),
            "target_transforms": dict(self.target_transforms),
        }

    @classmethod
    def from_dict(
        cls,
        cond_scaler: dict[str, Any],
        y_scalers: dict[str, dict[str, Any]],
        y_order: list[str] | None = None,
        cond_dim: int | None = None,
        fit_policy: str | None = None,
        mask_applied: bool | None = None,
        target_transforms: dict[str, dict[str, Any]] | None = None,
    ) -> "TransformBundle":
        dim = cond_dim if cond_dim is not None else cond_scaler.get("cond_dim")
        if dim is None:
            raise ValueError("TransformBundle.from_dict requires cond_dim")
        return cls(
            cond_scaler=Scaler.from_dict(cond_scaler),
            y_scalers={k: Scaler.from_dict(v) for k, v in y_scalers.items()},
            y_order=list(y_order if y_order is not None else y_scalers),
            cond_dim=int(dim),
            fit_policy=fit_policy or cond_scaler.get("fit_policy", "all"),
            mask_applied=mask_applied if mask_applied is not None else cond_scaler.get("mask_applied", False),
            target_transforms=target_transforms if target_transforms is not None else cond_scaler.get("target_transforms", {}),
        )


def transform_target_with_artifact(
    values: np.ndarray,
    *,
    var: str,
    scaler_artifact: dict[str, Any] | None,
    transform_artifact: dict[str, Any] | None,
) -> np.ndarray:
    """Apply a fitted target transform to physical values for metric evaluation."""

    scaler = Scaler.from_dict(scaler_artifact or {"type": "none"})
    return _transform_target(values, var, scaler, transform_artifact or {})


def _normalize_case_plasma_mask(
    mask_plasma: np.ndarray | None,
    *,
    n_cases: int,
) -> np.ndarray:
    """Validate and materialize a case-aligned binary plasma mask.

    ``[H,W]`` and ``[1,H,W]`` are static contracts and are broadcast over the
    dataset case axis.  ``[N,H,W]`` is kept case-specific.  Returning one
    canonical shape keeps the train-only selection below explicit and prevents
    NumPy's boolean-index broadcasting from silently mixing case masks.
    """

    if mask_plasma is None:
        raise ValueError("fit_scope='plasma_only' requires mask_plasma")
    try:
        mask = np.asarray(mask_plasma, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("mask_plasma must be a numeric array") from exc
    if mask.ndim == 2:
        mask = mask[None, ...]
    elif mask.ndim != 3:
        raise ValueError(
            "mask_plasma must be [H,W], [1,H,W], or case-aligned [N,H,W], "
            f"got {mask.shape}"
        )
    if int(mask.shape[1]) <= 0 or int(mask.shape[2]) <= 0:
        raise ValueError(f"mask_plasma spatial dimensions must be non-empty, got {mask.shape}")
    if int(mask.shape[0]) not in {1, int(n_cases)}:
        raise ValueError(
            "mask_plasma case axis must be 1 or match the dataset case count: "
            f"mask_cases={int(mask.shape[0])}, n_cases={int(n_cases)}"
        )
    if not np.all(np.isfinite(mask)):
        raise ValueError("mask_plasma contains non-finite values")
    is_binary = np.isclose(mask, 0.0, rtol=0.0, atol=1.0e-6) | np.isclose(
        mask,
        1.0,
        rtol=0.0,
        atol=1.0e-6,
    )
    if not np.all(is_binary):
        invalid = mask[~is_binary]
        raise ValueError(
            "mask_plasma must be binary with values 0 or 1; "
            f"invalid_min={float(np.min(invalid))}, invalid_max={float(np.max(invalid))}"
        )
    binary = mask > 0.5
    if np.any(np.count_nonzero(binary, axis=(1, 2)) == 0):
        raise ValueError("mask_plasma contains a case with no active cells")
    return np.broadcast_to(binary, (n_cases, *binary.shape[1:]))


def fit_scalers_train_only(
    cond_matrix: np.ndarray,
    y_by_var: dict[str, np.ndarray],
    train_indices: np.ndarray,
    mask_plasma: np.ndarray | None = None,
    scaler_fit_policy: str = "all",
    cond_scaler_type: str = "zscore",
    y_scaler_type: str = "zscore",
    target_transforms: dict[str, Any] | None = None,
) -> TransformBundle:
    """Fit cond/y scalers on train split only."""

    tr = np.asarray(train_indices, dtype=np.int64)
    if tr.size == 0:
        raise ValueError("train_indices must not be empty")

    cond_values = np.asarray(cond_matrix, dtype=np.float32)
    if cond_values.ndim != 2:
        raise ValueError(f"cond_matrix must be [N,D], got {cond_values.shape}")
    n_cases = int(cond_values.shape[0])
    if np.any(tr < 0) or np.any(tr >= n_cases):
        raise IndexError(f"train_indices must be within [0, {n_cases}), got {tr.tolist()}")

    cond_scaler = Scaler.fit(cond_scaler_type, cond_values[tr])

    fit_policy = str(scaler_fit_policy).strip().lower()
    if fit_policy not in {"all", "plasma_only"}:
        raise ValueError(f"Unknown scaler_fit_policy: {scaler_fit_policy}")
    raw_transforms = target_transforms or {}
    resolved_target_transforms = {}
    train_mask = None
    y_scalers = {}
    for var, values in y_by_var.items():
        spec = _normalize_target_transform_spec(
            var, raw_transforms.get(var), default_scaler=y_scaler_type, default_fit_scope=fit_policy,
        )
        values_all = np.asarray(values, dtype=np.float32)
        if values_all.ndim < 1 or int(values_all.shape[0]) != n_cases:
            raise ValueError(
                f"target {var!r} case axis must match cond_matrix: "
                f"target_shape={values_all.shape}, n_cases={n_cases}"
            )
        sampled_all = values_all[tr]
        if spec["fit_scope"] == "plasma_only":
            if train_mask is None:
                train_mask = _normalize_case_plasma_mask(mask_plasma, n_cases=n_cases)[tr]
            if sampled_all.ndim < 3:
                raise ValueError(
                    f"target {var!r} fit_scope='plasma_only' requires spatial values [N,...,H,W], "
                    f"got {values_all.shape}"
                )
            if tuple(values_all.shape[-2:]) != tuple(train_mask.shape[-2:]):
                raise ValueError(
                    f"target {var!r} spatial shape does not match mask_plasma: "
                    f"target={tuple(values_all.shape[-2:])}, mask={tuple(train_mask.shape[-2:])}"
                )
            broadcast_shape = (len(tr), *([1] * (sampled_all.ndim - 3)), *train_mask.shape[-2:])
            active = np.broadcast_to(train_mask.reshape(broadcast_shape), sampled_all.shape)
            sampled = sampled_all[active].reshape(-1, 1)
            if sampled.size == 0:
                raise ValueError(f"target {var!r} plasma-only scaler fit selection is empty")
        else:
            sampled = sampled_all.reshape(-1, 1)
        transformed = _apply_value_transform(sampled, mode=spec["value_transform"], var=var, floor=spec["floor"])
        clip = spec["clip"]
        if clip["mode"] == "quantile":
            lo, hi = np.quantile(transformed.astype(np.float64), [clip["q_low"], clip["q_high"]])
            clip.update(clip_low=float(lo), clip_high=float(hi))
        y_scalers[var] = Scaler.fit(spec["scaler"], _clip_target(transformed, var, clip))
        resolved_target_transforms[var] = spec

    return TransformBundle(
        cond_scaler=cond_scaler,
        y_scalers=y_scalers,
        y_order=list(y_by_var.keys()),
        cond_dim=int(cond_values.shape[1]),
        fit_policy=fit_policy,
        mask_applied=train_mask is not None,
        target_transforms=resolved_target_transforms,
    )
