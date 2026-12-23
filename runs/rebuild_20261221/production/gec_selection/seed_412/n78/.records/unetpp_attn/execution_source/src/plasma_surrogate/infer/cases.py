"""Parse inference requests for standalone runs and benchmark probes."""

from __future__ import annotations

import csv
from math import isfinite
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from plasma_surrogate.infer.optimize import cond_space_from_stats
from plasma_surrogate.preprocessing.schema import AxisSchema, CondSchema

if TYPE_CHECKING:
    from plasma_surrogate.infer.engine import Predictor


@dataclass(frozen=True)
class InferenceCase:
    case_id: str
    cond: dict[str, Any]
    geom: dict[str, Any]
    axis: dict[str, Any]


def default_axis(axis_schema: AxisSchema) -> dict[str, Any]:
    return {"mode": str(axis_schema.mode), "value": 0.0}


def parse_single_case(
    single_cfg: dict[str, Any] | None,
    *,
    cond_schema: CondSchema,
    axis_schema: AxisSchema,
    config_dir: str | Path | None = None,
) -> InferenceCase:
    cfg = dict(single_cfg or {})
    unsupported = sorted(set(cfg) - {"enabled", "case_id", "cond", "geom", "axis"})
    if unsupported:
        raise ValueError(f"inference.single has unsupported settings: {unsupported}")
    if "cond" not in cfg:
        raise ValueError("inference.single.cond is required")
    cond = cfg["cond"]
    return InferenceCase(
        case_id=str(cfg.get("case_id", "single")),
        cond=_validated_cond(cond, cond_schema=cond_schema, label="inference.single.cond"),
        geom=_validated_geom(cfg.get("geom"), label="inference.single.geom", config_dir=config_dir),
        axis=_validated_axis(cfg.get("axis"), axis_schema=axis_schema),
    )


def parse_batch_cases(
    batch_cfg: dict[str, Any] | None,
    *,
    cond_schema: CondSchema,
    axis_schema: AxisSchema,
    config_dir: str | Path | None = None,
) -> list[InferenceCase]:
    cfg = dict(batch_cfg or {})
    unsupported = sorted(set(cfg) - {"enabled", "conds", "cases", "csv", "geom", "axis"})
    if unsupported:
        raise ValueError(f"inference.batch has unsupported settings: {unsupported}")
    cases: list[InferenceCase] = []
    shared_axis = _validated_axis(cfg.get("axis"), axis_schema=axis_schema)
    shared_geom = _validated_geom(cfg.get("geom"), label="inference.batch.geom", config_dir=config_dir)
    if "conds" in cfg and ("cases" in cfg or "csv" in cfg):
        raise ValueError("inference.batch must choose conds or cases/csv; inputs cannot be silently ignored")

    if "cases" in cfg:
        raw_cases = cfg["cases"]
        if not isinstance(raw_cases, list):
            raise ValueError("inference.batch.cases must be a list")
        for idx, raw in enumerate(raw_cases):
            if not isinstance(raw, dict):
                raise ValueError(f"inference.batch.cases[{idx}] must be a mapping")
            cases.append(_case_from_mapping(
                raw, idx=idx, cond_schema=cond_schema, axis_schema=axis_schema, config_dir=config_dir,
                shared_axis=shared_axis, shared_geom=shared_geom,
            ))

    if "csv" in cfg:
        if not isinstance(cfg["csv"], dict):
            raise ValueError("inference.batch.csv must be a mapping")
        cases.extend(
            _cases_from_csv(
                cfg["csv"],
                cond_schema=cond_schema,
                axis_schema=axis_schema,
                config_dir=config_dir,
                offset=len(cases),
                shared_axis=shared_axis,
                shared_geom=shared_geom,
            )
        )

    if "cases" in cfg or "csv" in cfg:
        if not cases:
            raise ValueError("inference.batch.cases and csv specify no cases")
        return cases

    if "conds" not in cfg:
        raise ValueError("inference.batch requires cases, csv, or conds")
    conds = cfg["conds"]
    if not isinstance(conds, list) or not conds:
        raise ValueError("inference.batch.conds must be a nonempty list")
    out = []
    for idx, cond in enumerate(conds):
        out.append(
            InferenceCase(
                case_id=f"batch_{idx:06d}",
                cond=_validated_cond(cond, cond_schema=cond_schema, label=f"inference.batch.conds[{idx}]"),
                geom=dict(shared_geom),
                axis=dict(shared_axis),
            )
        )
    return out


def _case_from_mapping(
    raw: dict[str, Any],
    *,
    idx: int,
    cond_schema: CondSchema,
    axis_schema: AxisSchema,
    config_dir: str | Path | None,
    shared_axis: dict[str, Any],
    shared_geom: dict[str, Any],
) -> InferenceCase:
    unsupported = sorted(set(raw) - {"case_id", "cond", "geom", "axis"})
    if unsupported:
        raise ValueError(f"inference.batch.cases[{idx}] has unsupported settings: {unsupported}")
    return InferenceCase(
        case_id=str(raw.get("case_id", f"case_{idx:06d}")),
        cond=_validated_cond(raw.get("cond", {}), cond_schema=cond_schema, label=f"inference.batch.cases[{idx}].cond"),
        geom=_validated_geom(raw.get("geom", shared_geom), label=f"inference.batch.cases[{idx}].geom", config_dir=config_dir),
        axis=_validated_axis(raw.get("axis", shared_axis), axis_schema=axis_schema),
    )


def _cases_from_csv(
    csv_cfg: dict[str, Any],
    *,
    cond_schema: CondSchema,
    axis_schema: AxisSchema,
    config_dir: str | Path | None,
    offset: int,
    shared_axis: dict[str, Any],
    shared_geom: dict[str, Any],
) -> list[InferenceCase]:
    unsupported = sorted(set(csv_cfg) - {"path", "cond_columns", "case_id_column", "geom_id_column", "structure_npz_column"})
    if unsupported:
        raise ValueError(f"inference.batch.csv has unsupported settings: {unsupported}")
    path_raw = csv_cfg.get("path")
    if not path_raw:
        raise ValueError("inference.batch.csv.path is required")
    path = Path(str(path_raw))
    if not path.is_absolute() and config_dir is not None:
        path = Path(config_dir) / path
    cond_columns = [str(v) for v in list(csv_cfg.get("cond_columns") or []) if str(v).strip()]
    if not cond_columns:
        raise ValueError("inference.batch.csv.cond_columns must be non-empty")
    case_id_column = str(csv_cfg.get("case_id_column", "")).strip() or None
    geom_id_column = str(csv_cfg.get("geom_id_column", "")).strip() or None
    structure_npz_column = str(csv_cfg.get("structure_npz_column", "")).strip() or None

    cases: list[InferenceCase] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"inference.batch.csv requires a header row: {path}")
        missing = [col for col in cond_columns if col not in reader.fieldnames]
        for optional_col in (case_id_column, geom_id_column, structure_npz_column):
            if optional_col and optional_col not in reader.fieldnames:
                missing.append(optional_col)
        if missing:
            raise ValueError(f"inference.batch.csv missing columns {sorted(set(missing))}: {path}")
        for row_idx, row in enumerate(reader):
            cond = {col: _parse_csv_value(row.get(col, "")) for col in cond_columns}
            geom = dict(shared_geom)
            if geom_id_column:
                geom["geom_id"] = str(row.get(geom_id_column, "default") or "default")
            if structure_npz_column is not None:
                geom["structure_npz"] = row.get(structure_npz_column)
            case_id = str(row.get(case_id_column, "")).strip() if case_id_column else ""
            cases.append(
                InferenceCase(
                    case_id=case_id or f"csv_{offset + row_idx:06d}",
                    cond=_validated_cond(cond, cond_schema=cond_schema, label=f"inference.batch.csv row {row_idx}"),
                    geom=_validated_geom(geom, label=f"inference.batch.csv row {row_idx}.geom", config_dir=path.parent),
                    axis=dict(shared_axis),
                )
            )
    return cases


def _validated_cond(raw: Any, *, cond_schema: CondSchema, label: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a mapping")
    cond = dict(raw)
    for key in cond_schema.order:
        try:
            value = cond_schema._lookup(cond, key)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"{label} missing or invalid required condition {key!r}") from exc
        if not isfinite(value):
            raise ValueError(f"{label} requires a finite value for condition {key!r}")
    return cond


def _validated_geom(raw: Any, *, label: str, config_dir: str | Path | None = None) -> dict[str, Any]:
    if raw is None:
        return {"geom_id": "default"}
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a mapping")
    geom = dict(raw)
    geom.setdefault("geom_id", "default")
    if "structure_npz" in geom:
        raw_path = geom["structure_npz"]
        if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
            raise ValueError(f"{label}.structure_npz must be a nonempty path")
        path = Path(raw_path)
        if not path.is_absolute() and config_dir is not None:
            path = Path(config_dir) / path
        geom["structure_npz"] = str(path.resolve())
    return geom


def _validated_axis(raw: Any, *, axis_schema: AxisSchema) -> dict[str, Any]:
    if raw is None:
        return default_axis(axis_schema)
    if not isinstance(raw, dict):
        raise ValueError("inference axis must be a mapping")
    axis = dict(raw)
    axis.setdefault("mode", axis_schema.mode)
    if axis.get("aggregation", "single") == "single":
        axis.setdefault("value", 0.0)
    return axis


def _parse_csv_value(value: Any) -> Any:
    text = "" if value is None else str(value).strip()
    if text == "":
        return text
    try:
        return float(text)
    except ValueError:
        return text


def run_optimization(
    engine: Predictor, cfg: dict[str, Any], *, default_trials: int = 10, default_seed: int = 0,
) -> dict[str, Any]:
    """Translate an enabled YAML request. The optimizer validates the actual bounds."""
    unknown = sorted(set(cfg) - {
        "enabled", "space", "geom_space", "n_trials", "seed", "backend", "backend_cfg",
        "objective", "constraints", "geom", "axis", "output",
    })
    if unknown:
        raise ValueError(f"inference.optimize has unsupported settings: {unknown}")
    space = cfg.get("space")
    if space is None:
        space = cond_space_from_stats(engine.cond_schema.order, engine.cond_stats)
    return engine.optimize(
        space=space,
        geom_space=cfg.get("geom_space"),
        n_trials=int(cfg.get("n_trials", default_trials)),
        geom=dict(cfg.get("geom", {"geom_id": "default"})),
        axis=cfg.get("axis", default_axis(engine.axis_schema)),
        seed=int(cfg.get("seed", default_seed)),
        backend="random" if cfg.get("backend") is None else str(cfg["backend"]),
        backend_cfg=cfg.get("backend_cfg"),
        objective_cfg=cfg.get("objective"),
        constraints_cfg=cfg.get("constraints"),
        output_cfg=cfg.get("output"),
    )


__all__ = ["run_optimization", "InferenceCase", "default_axis", "parse_batch_cases", "parse_single_case"]
