"""Objective registry for inference optimization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ObjectiveEvaluation:
    objective_value: float
    search_value: float
    feasible: bool
    violated_constraints: list[str]
    objective_mode: str
    constraint_violation_total: float = 0.0
    term_values: dict[str, float] = field(default_factory=dict)
    term_contributions: dict[str, float] = field(default_factory=dict)
    constraint_values: dict[str, float] = field(default_factory=dict)

    @property
    def parts(self) -> dict[str, float]:
        return {
            "objective_total": self.objective_value,
            **{f"objective_term_{key}": value for key, value in self.term_contributions.items()},
        }


def finite_metric(value: Any) -> float | None:
    """Interpret a scalar quantity of interest or diagnostic for scoring or summary."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _metric_value(result: Any, key: str) -> float:
    for group in ("qoi", "diagnostics"):
        value = finite_metric((getattr(result, group, None) or {}).get(key))
        if value is not None:
            return value
    raise ValueError(f"objective metric key not found or non-finite: {key!r}")


def objective_mode_from_config(objective_cfg: dict[str, Any] | None = None) -> str:
    """Return the validated product objective mode."""

    if objective_cfg is not None and not isinstance(objective_cfg, dict):
        raise ValueError("inference.optimize.objective must be a mapping")
    cfg = objective_cfg or {}
    unknown = sorted(set(cfg) - {"mode", "terms"})
    if unknown:
        raise ValueError(f"inference.optimize.objective has unsupported settings: {unknown}")
    mode = str(cfg.get("mode", "weighted_sum")).strip().lower() or "weighted_sum"
    if mode != "weighted_sum":
        raise ValueError("objective.mode must be: weighted_sum")
    return mode


def _weighted_sum(
    result: Any, cfg: dict[str, Any],
) -> tuple[float, dict[str, float], dict[str, float]]:
    raw_terms = cfg.get("terms")
    if raw_terms is None:
        raw_terms = [{"key": "uniformity", "direction": "min", "weight": 1.0}]
    if not isinstance(raw_terms, list) or not raw_terms:
        raise ValueError("objective.terms must be a non-empty list")
    total = 0.0
    values = {}
    contributions = {}
    for item in raw_terms:
        if not isinstance(item, dict):
            raise ValueError("objective.terms[] must be a mapping")
        unknown = sorted(set(item) - {"key", "weight", "direction", "scale", "transform"})
        if unknown:
            raise ValueError(f"objective.terms[] has unsupported settings: {unknown}")
        key = str(item.get("key", "")).strip()
        if not key:
            raise ValueError("objective.terms[].key must be non-empty")
        direction = str(item.get("direction", "min")).strip().lower()
        if direction not in {"min", "max"}:
            raise ValueError("objective.terms[].direction must be one of: min, max")
        weight = float(item.get("weight", 1.0))
        if not np.isfinite(weight) or weight < 0.0:
            raise ValueError("objective.terms[].weight must be finite and >= 0")
        scale = float(item.get("scale", 1.0))
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("objective.terms[].scale must be finite and > 0")
        transform = str(item.get("transform", "identity") or "identity").strip().lower()
        if transform not in {"identity", "log1p_abs"}:
            raise ValueError("objective.terms[].transform must be one of: identity, log1p_abs")
        raw = _metric_value(result, key)
        transformed = float(np.log1p(abs(raw))) if transform == "log1p_abs" else raw
        values[key] = transformed / scale
        contribution = (weight if direction == "min" else -weight) * values[key]
        # Multiple weighted terms may refer to the same measured quantity.
        contributions[key] = contributions.get(key, 0.0) + contribution
        total += contribution
    return total, values, contributions


def _constraint_scale(bound: float) -> float:
    magnitude = abs(float(bound))
    return magnitude if magnitude > 1.0e-12 else 1.0


def _evaluate_constraints(result: Any, constraints_cfg: Any) -> tuple[bool, list[str], dict[str, float], float]:
    if constraints_cfg is None:
        constraints: list[Any] = []
    elif isinstance(constraints_cfg, list):
        constraints = constraints_cfg
    else:
        raise ValueError("inference.optimize.constraints must be a list")
    violated: list[str] = []
    values: dict[str, float] = {}
    violation_total = 0.0
    for item in constraints:
        if not isinstance(item, dict):
            raise ValueError("constraints[] must be a mapping")
        unknown = sorted(set(item) - {"key", "upper", "lower"})
        if unknown:
            raise ValueError(f"constraints[] has unsupported settings: {unknown}")
        key = str(item.get("key", "")).strip()
        if not key:
            raise ValueError("constraints[].key must be non-empty")
        value = _metric_value(result, key)
        values[key] = float(value)
        has_upper = item.get("upper") is not None
        has_lower = item.get("lower") is not None
        if not (has_upper or has_lower):
            raise ValueError(f"constraint for {key!r} requires upper or lower")
        if has_upper:
            upper = float(item["upper"])
            if not np.isfinite(upper):
                raise ValueError(f"constraint upper must be finite for {key!r}")
            if value > upper:
                violated.append(key)
                violation_total += (value - upper) / _constraint_scale(upper)
        if has_lower:
            lower = float(item["lower"])
            if not np.isfinite(lower):
                raise ValueError(f"constraint lower must be finite for {key!r}")
            if value < lower:
                if key not in violated:
                    violated.append(key)
                violation_total += (lower - value) / _constraint_scale(lower)
    return len(violated) == 0, violated, values, float(violation_total)


def evaluate_objective(
    result: Any,
    objective_cfg: dict[str, Any] | None = None,
    constraints_cfg: Any = None,
) -> ObjectiveEvaluation:
    """Evaluate a lower-better optimization objective from inference outputs."""

    mode = objective_mode_from_config(objective_cfg)

    objective_value, term_values, term_contributions = _weighted_sum(result, objective_cfg or {})
    feasible, violated, constraint_values, violation_total = _evaluate_constraints(result, constraints_cfg)
    search_value = float(objective_value) + 1.0e6 * float(violation_total)
    return ObjectiveEvaluation(
        objective_value=float(objective_value),
        search_value=float(search_value),
        feasible=feasible,
        violated_constraints=violated,
        objective_mode=mode,
        constraint_violation_total=float(violation_total),
        term_values=term_values,
        term_contributions=term_contributions,
        constraint_values=constraint_values,
    )


__all__ = ["ObjectiveEvaluation", "evaluate_objective", "objective_mode_from_config"]
