"""Simple optimization loop for inference objective."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from plasma_surrogate.data.geometry_provider import normalize_geom_ref
from plasma_surrogate.infer.objectives import (
    ObjectiveEvaluation,
    evaluate_objective,
    finite_metric,
    objective_mode_from_config,
)

_PART_KEY_RE = re.compile(r"^part\.[A-Za-z0-9_\-]+\.(tx|ty|scale_x|scale_y|rotation_deg|fillet)$")
_LAYOUT_KEY_RE = re.compile(r"^layout\.[A-Za-z0-9_\-]+\.(r_center|z_center|width|height)$")
_GAP_KEY_RE = re.compile(r"^gap\.[A-Za-z0-9_\-]+$")
_OFFSET_KEY_RE = re.compile(r"^offset\.(x|y|tx|ty)$")


def _normalize_search_space(
    space: dict[str, tuple[float, float]] | None,
    *,
    label: str,
    allow_empty: bool,
    check_geom_keys: bool = False,
) -> dict[str, tuple[float, float]]:
    if space is not None and not isinstance(space, dict):
        raise ValueError(f"{label} must be a mapping")
    raw = space or {}
    if not raw and not allow_empty:
        raise ValueError(f"{label} must be non-empty")
    out: dict[str, tuple[float, float]] = {}
    for key, bounds in raw.items():
        name = str(key).strip()
        if not isinstance(key, str) or not name or name in out:
            raise ValueError(f"{label} keys must be unique, non-empty strings")
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f"{label}[{name!r}] must be [lo, hi]")
        try:
            lo, hi = map(float, bounds)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}[{name!r}] requires numeric bounds") from exc
        if (not np.isfinite(lo)) or (not np.isfinite(hi)):
            raise ValueError(f"{label}[{name!r}] bounds must be finite; got={bounds!r}")
        if lo > hi:
            raise ValueError(f"{label}[{name!r}] requires lo <= hi; got={bounds!r}")
        if check_geom_keys:
            if (
                _PART_KEY_RE.match(name) is None
                and _LAYOUT_KEY_RE.match(name) is None
                and _GAP_KEY_RE.match(name) is None
                and _OFFSET_KEY_RE.match(name) is None
            ):
                raise ValueError(
                    f"{label} keys must be low-dimensional geometry params: "
                    "part.<id>.(tx|ty|scale_x|scale_y|rotation_deg|fillet), "
                    "layout.<id>.(r_center|z_center|width|height), gap.<name>, offset.(x|y|tx|ty). "
                    f"got={name!r}"
                )
        out[name] = (lo, hi)
    return {k: out[k] for k in sorted(out.keys())}


def cond_space_from_stats(
    cond_order: list[str],
    cond_stats: dict[str, Any] | None,
    *,
    cfg_key: str = "inference.optimize.space",
) -> dict[str, tuple[float, float]]:
    """Build safe condition bounds from preprocessing stats."""

    stats_map = dict(cond_stats or {})
    out: dict[str, tuple[float, float]] = {}
    missing: list[str] = []
    for key in cond_order:
        stats = stats_map.get(key)
        if not isinstance(stats, dict) or "min" not in stats or "max" not in stats:
            missing.append(str(key))
            continue
        lo = float(stats["min"])
        hi = float(stats["max"])
        if (not np.isfinite(lo)) or (not np.isfinite(hi)) or lo > hi:
            raise ValueError(f"{cfg_key} stats for {key!r} must provide finite min <= max")
        out[str(key)] = (lo, hi)
    if missing:
        raise ValueError(
            f"{cfg_key} is required because preprocessing cond_stats is missing bounds for: {missing}"
        )
    return {k: out[k] for k in sorted(out.keys())}


def trial_geometry(geom_ref: dict[str, Any], geom_param: dict[str, float]) -> dict[str, Any]:
    if geom_param:
        geom_ref = {**geom_ref, "geom_param": geom_param}
    return normalize_geom_ref(geom_ref)


@dataclass
class OptimizeResult:
    best_cond: dict[str, float]
    best_geom_param: dict[str, float]
    trials: list[dict[str, Any]]
    backend: str = "random"
    backend_cfg: dict[str, Any] = field(default_factory=dict)
    objective_mode: str = "weighted_sum"
    objective_value: float | None = None
    search_value: float | None = None
    feasible: bool = True
    violated_constraints: list[str] = field(default_factory=list)
    constraint_violation_total: float | None = None
    output_cfg: dict[str, Any] = field(default_factory=dict)
    invalid_trial_count: int = 0

    @property
    def status(self) -> str:
        if self.feasible and self.objective_value is not None and np.isfinite(float(self.objective_value)):
            return "succeeded"
        if any(np.isfinite(_trial_objective_value(trial)) for trial in self.trials):
            return "no_feasible"
        return "failed"


def _trial_record(
    *,
    cond: dict[str, float],
    geom_param: dict[str, float],
    evaluation: ObjectiveEvaluation,
    result: Any,
) -> dict[str, Any]:
    record = {
        "cond": cond,
        "geom_param": geom_param,
        "case_key": str(getattr(result, "case_key", "")),
        "artifacts": dict(getattr(result, "artifacts", {})),
        "objective_value": float(evaluation.objective_value),
        "search_value": float(evaluation.search_value),
        "objective_mode": str(evaluation.objective_mode),
        "feasible": bool(evaluation.feasible),
        "violated_constraints": list(evaluation.violated_constraints),
        "constraint_violation_total": float(evaluation.constraint_violation_total),
    }
    for prefix, metrics in (("qoi", getattr(result, "qoi", {})), ("diagnostic", getattr(result, "diagnostics", {}))):
        for key, raw_value in (metrics or {}).items():
            scalar = finite_metric(raw_value)
            if scalar is not None:
                record[f"{prefix}_{key}"] = scalar
    record.update(evaluation.parts)
    record.update({f"constraint_{key}": value for key, value in evaluation.constraint_values.items()})
    return record


def _trial_error_record(
    *,
    cond: dict[str, float],
    geom_param: dict[str, float],
    error: Exception,
) -> dict[str, Any]:
    return {
        "cond": cond,
        "geom_param": geom_param,
        "objective_value": float("inf"),
        "search_value": float("inf"),
        "feasible": False,
        "violated_constraints": ["trial_error"],
        "constraint_violation_total": float("inf"),
        "error": str(error),
    }


def _normalize_output_cfg(output_cfg: dict[str, Any] | None) -> dict[str, Any]:
    if output_cfg is not None and not isinstance(output_cfg, dict):
        raise ValueError("inference.optimize.output must be a mapping")
    raw = output_cfg or {}
    unknown = sorted(set(raw) - {"save_fields", "top_k"})
    if unknown:
        raise ValueError(f"inference.optimize.output has unsupported settings: {unknown}")
    mode = str(raw.get("save_fields", "all")).strip().lower() or "all"
    if mode not in {"all", "top_k", "none"}:
        raise ValueError("inference.optimize.output.save_fields must be one of: all, top_k, none")
    top_k = int(raw.get("top_k", 3))
    if top_k < 1:
        raise ValueError("inference.optimize.output.top_k must be >= 1")
    return {"save_fields": mode, "top_k": int(top_k)}


def _trial_objective_value(record: dict[str, Any]) -> float:
    value = finite_metric(record.get("objective_value"))
    return value if value is not None else float("inf")


def _trial_search_value(record: dict[str, Any]) -> float:
    value = finite_metric(record["search_value"])
    return value if value is not None else float("inf")


def _trial_rank(record: dict[str, Any]) -> tuple[bool, float]:
    return not record["feasible"], _trial_search_value(record)


def _result_from_trials(
    *,
    trials: list[dict[str, Any]],
    backend: str,
    backend_cfg: dict[str, Any] | None,
    objective_cfg: dict[str, Any] | None,
    output_cfg: dict[str, Any],
) -> OptimizeResult:
    best = min(trials, key=_trial_rank)
    objective_value = _trial_objective_value(best)
    search_value = _trial_search_value(best)
    objective_mode = objective_mode_from_config(objective_cfg)
    feasible = bool(best.get("feasible", False) and np.isfinite(objective_value))
    return OptimizeResult(
        best_cond=dict(best.get("cond", {}) or {}) if feasible else {},
        best_geom_param=dict(best.get("geom_param", {}) or {}) if feasible else {},
        objective_value=float(objective_value) if feasible else None,
        search_value=float(search_value) if feasible else None,
        feasible=feasible,
        violated_constraints=[str(v) for v in list(best.get("violated_constraints", []) or [])] if feasible else [],
        constraint_violation_total=finite_metric(best.get("constraint_violation_total")) if feasible else None,
        trials=trials,
        backend=backend,
        backend_cfg=dict(backend_cfg or {}),
        objective_mode=str(best.get("objective_mode", objective_mode) or objective_mode),
        output_cfg=dict(output_cfg),
        invalid_trial_count=sum(not np.isfinite(_trial_objective_value(trial)) for trial in trials),
    )


def _sample_uniform(
    rng: np.random.Generator,
    space: dict[str, tuple[float, float]],
) -> dict[str, float]:
    return {k: float(rng.uniform(v[0], v[1])) for k, v in space.items()}


def _normalize_initial_cond(
    raw: Any,
    space: dict[str, tuple[float, float]],
    *,
    label: str = "backend_cfg.initial_cond",
) -> dict[str, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a mapping with one value per condition search key")
    expected = set(space)
    actual = {str(key) for key in raw}
    if actual != expected:
        raise ValueError(
            f"{label} keys must exactly match the condition search space; "
            f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )
    out: dict[str, float] = {}
    for key, bounds in space.items():
        value = float(raw[key])
        lo, hi = float(bounds[0]), float(bounds[1])
        if not np.isfinite(value) or value < lo or value > hi:
            raise ValueError(f"{label}[{key!r}] must be finite and inside [{lo}, {hi}]; got={value!r}")
        out[key] = value
    return out


def _shrink_space_around(
    center: dict[str, float],
    space: dict[str, tuple[float, float]],
    *,
    radius_frac: float,
) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    radius = max(float(radius_frac), 0.0)
    for key, bounds in space.items():
        lo, hi = float(bounds[0]), float(bounds[1])
        width = hi - lo
        c = float(center.get(key, 0.5 * (lo + hi)))
        half = 0.5 * width * radius
        out[key] = (max(lo, c - half), min(hi, c + half))
    return out


_Space = dict[str, tuple[float, float]]
_Evaluate = Callable[[dict[str, float], dict[str, float]], dict[str, Any]]


def _check_backend_keys(cfg: dict[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(cfg) - allowed)
    if unknown:
        raise ValueError(f"inference.optimize.backend_cfg has unsupported settings: {unknown}")


def _run_optuna(
    evaluate: _Evaluate, space: _Space, geom_space: _Space, n_trials: int, seed: int, cfg: dict[str, Any],
) -> str:
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover - env dependent
        raise RuntimeError("optuna backend is not available; install optuna to use backend='optuna'") from exc

    sampler_name = str(cfg.get("sampler", "tpe")).strip().lower() or "tpe"
    if sampler_name not in {"random", "tpe", "cmaes"}:
        raise ValueError("backend_cfg.sampler must be one of: random, tpe, cmaes")
    options = {"sampler", "initial_cond"}
    if sampler_name == "tpe":
        options.update({"n_startup_trials", "multivariate"})
    elif sampler_name == "cmaes":
        options.update({"n_startup_trials", "x0", "sigma0", "popsize"})
    _check_backend_keys(cfg, options)
    initial_cond = _normalize_initial_cond(cfg.get("initial_cond"), space)
    if sampler_name == "random":
        sampler = optuna.samplers.RandomSampler(seed=seed)
    elif sampler_name == "tpe":
        sampler = optuna.samplers.TPESampler(
            seed=seed,
            n_startup_trials=int(cfg.get("n_startup_trials", 5)),
            multivariate=bool(cfg.get("multivariate", False)),
        )
    else:
        try:
            import cmaes  # noqa: F401
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "CMA-ES sampler requires the optional 'cmaes' package; install the optuna extra"
            ) from exc
        x0_raw = cfg.get("x0", initial_cond)
        x0 = _normalize_initial_cond(x0_raw, space, label="backend_cfg.x0")
        sampler = optuna.samplers.CmaEsSampler(
            x0=x0,
            sigma0=None if cfg.get("sigma0") is None else float(cfg["sigma0"]),
            n_startup_trials=int(cfg.get("n_startup_trials", 1)),
            seed=seed,
            restart_strategy=None,
            popsize=None if cfg.get("popsize") is None else int(cfg["popsize"]),
        )
    study = optuna.create_study(direction="minimize", sampler=sampler)
    if initial_cond is not None:
        study.enqueue_trial(initial_cond)

    def objective(trial: Any) -> float:
        cond = {key: trial.suggest_float(key, *bounds) for key, bounds in space.items()}
        geom = {key: trial.suggest_float(key, *bounds) for key, bounds in geom_space.items()}
        return _trial_search_value(evaluate(cond, geom))

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return sampler_name


def _csv_candidates(
    path: Path, space: _Space, geom_space: _Space, n_trials: int, deduplicate: bool,
) -> list[tuple[dict[str, float], dict[str, float]]]:
    """Validate the entire CSV before evaluating the first candidate."""
    if not path.is_file():
        raise FileNotFoundError(f"csv backend file not found: {path}")
    bounds = {**space, **geom_space}
    candidates = []
    seen: set[tuple[float, ...]] = set()
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("csv backend requires header row")
        missing = [k for k in bounds if k not in reader.fieldnames]
        if missing:
            raise ValueError(f"csv backend missing required columns: {missing}")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("csv backend requires unique column names")
        for row in reader:
            values = {}
            for key, (lo, hi) in bounds.items():
                try:
                    value = float(row[key])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"csv backend invalid value for column '{key}': {row.get(key)!r}") from exc
                if not np.isfinite(value):
                    raise ValueError(f"csv backend non-finite value for column '{key}': {value!r}")
                if not lo <= value <= hi:
                    raise ValueError(f"csv backend row {reader.line_num} column {key!r} outside [{lo}, {hi}]: {value}")
                values[key] = value
            signature = tuple(values.values())
            if len(candidates) >= n_trials or (deduplicate and signature in seen):
                continue
            seen.add(signature)
            candidates.append(({k: values[k] for k in space}, {k: values[k] for k in geom_space}))
    if not candidates:
        raise ValueError("csv backend produced no candidate rows")
    return candidates


def _run_two_stage(
    evaluate: _Evaluate, space: _Space, geom_space: _Space, n_trials: int, seed: int, cfg: dict[str, Any],
) -> None:
    rng = np.random.default_rng(seed)
    n_initial = max(1, min(n_trials, int(cfg.get("n_initial", n_trials // 2))))
    top_k = max(1, int(cfg.get("top_k", 8)))
    per_seed = max(1, int(cfg.get("local_trials_per_seed", 8)))
    radius = float(cfg.get("local_radius_frac", 0.25))
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError("backend_cfg.local_radius_frac must be finite and >= 0")

    seeds = []
    for _ in range(n_initial):
        record = evaluate(_sample_uniform(rng, space), _sample_uniform(rng, geom_space))
        if np.isfinite(_trial_search_value(record)):
            seeds.append(record)

    remaining = n_trials - n_initial
    for record in sorted(seeds, key=_trial_rank)[:top_k]:
        if remaining == 0:
            break
        local = _shrink_space_around(record["cond"], space, radius_frac=radius)
        local_geom = _shrink_space_around(record["geom_param"], geom_space, radius_frac=radius)
        for _ in range(min(remaining, per_seed)):
            evaluate(_sample_uniform(rng, local), _sample_uniform(rng, local_geom))
            remaining -= 1


def optimize(
    predict: Callable[..., Any],
    space: dict[str, tuple[float, float]],
    geom_space: dict[str, tuple[float, float]] | None,
    n_trials: int,
    geom_ref: dict[str, Any],
    axis: dict[str, Any] | None = None,
    seed: int = 0,
    backend: str = "random",
    backend_cfg: dict[str, Any] | None = None,
    objective_cfg: dict[str, Any] | None = None,
    constraints_cfg: Any = None,
    output_cfg: dict[str, Any] | None = None,
) -> OptimizeResult:
    n_trials = int(n_trials)
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    space = _normalize_search_space(space, label="inference.optimize.space", allow_empty=False)
    geom_space = _normalize_search_space(
        geom_space, label="inference.optimize.geom_space", allow_empty=True, check_geom_keys=True,
    )
    if geom_space and "geom_param" in geom_ref:
        raise ValueError("inference.optimize.geom.geom_param cannot be combined with inference.optimize.geom_space")
    overlap = sorted(space.keys() & geom_space.keys())
    if overlap:
        raise ValueError(f"space and geom_space keys must be disjoint; overlap={overlap}")
    axis = axis or {"mode": "steady", "value": 0.0}
    output = _normalize_output_cfg(output_cfg)
    trials: list[dict[str, Any]] = []

    def evaluate(cond: dict[str, float], geom_param: dict[str, float]) -> dict[str, Any]:
        try:
            result = predict(
                cond=cond, geom=trial_geometry(geom_ref, geom_param), axis=axis,
                save_outputs=output["save_fields"] == "all",
            )
            evaluation = evaluate_objective(result, objective_cfg=objective_cfg, constraints_cfg=constraints_cfg)
            if not np.isfinite(evaluation.objective_value):
                raise ValueError("objective value must be finite")
        except ValueError as exc:
            record = _trial_error_record(cond=cond, geom_param=geom_param, error=exc)
        else:
            record = _trial_record(cond=cond, geom_param=geom_param, evaluation=evaluation, result=result)
        trials.append(record)
        return record

    key = str(backend).lower()
    if backend_cfg is not None and not isinstance(backend_cfg, dict):
        raise ValueError("inference.optimize.backend_cfg must be a mapping")
    cfg = dict(backend_cfg or {})
    if key == "random":
        _check_backend_keys(cfg, {"initial_cond"})
        rng = np.random.default_rng(seed)
        initial = _normalize_initial_cond(cfg.get("initial_cond"), space)
        for index in range(n_trials):
            cond = initial if index == 0 and initial is not None else _sample_uniform(rng, space)
            evaluate(cond, _sample_uniform(rng, geom_space))
        cfg["effective_sampler"] = "random"
    elif key == "optuna":
        cfg["effective_sampler"] = _run_optuna(evaluate, space, geom_space, n_trials, seed, cfg)
    elif key == "csv":
        _check_backend_keys(cfg, {"csv_path", "deduplicate"})
        if not cfg.get("csv_path"):
            raise ValueError("csv backend requires backend_cfg.csv_path")
        path = Path(str(cfg["csv_path"]))
        deduplicate = bool(cfg.get("deduplicate", True))
        candidates = _csv_candidates(path, space, geom_space, n_trials, deduplicate)
        for cond, geom_param in candidates:
            evaluate(cond, geom_param)
        cfg = {"csv_path": str(path), "deduplicate": deduplicate, "n_candidates": len(candidates)}
    elif key == "two_stage":
        _check_backend_keys(cfg, {"n_initial", "top_k", "local_trials_per_seed", "local_radius_frac"})
        _run_two_stage(evaluate, space, geom_space, n_trials, seed, cfg)
    else:
        raise ValueError(f"Unsupported optimize backend: {backend}")
    return _result_from_trials(
        trials=trials, backend=key, backend_cfg=cfg, objective_cfg=objective_cfg, output_cfg=output,
    )
