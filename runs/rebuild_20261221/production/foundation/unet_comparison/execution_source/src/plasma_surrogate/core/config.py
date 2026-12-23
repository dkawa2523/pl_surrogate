"""Configuration I/O with paths rooted at their declaration, never guessed."""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
from typing import Any, Callable

import yaml


def _map_external_paths(settings: dict[str, Any], convert: Callable[[str, str], str]) -> dict[str, Any]:
    cfg = deepcopy(settings)
    for name in ("run_dir", "output_dir"):
        if name in cfg:
            cfg[name] = convert(cfg[name], name)
    dataset = cfg.get("dataset")
    if isinstance(dataset, dict) and "root" in dataset:
        dataset["root"] = convert(dataset["root"], "dataset.root")
    evaluation = cfg.get("evaluation")
    if isinstance(evaluation, dict) and "predictions_path" in evaluation:
        evaluation["predictions_path"] = convert(evaluation["predictions_path"], "evaluation.predictions_path")
    train = cfg.get("models")
    if isinstance(train, dict):
        for name, section in train.items():
            if isinstance(section, dict) and "initial_weights_path" in section:
                section["initial_weights_path"] = convert(section["initial_weights_path"], f"models.{name}.initial_weights_path")
    preprocessing = cfg.get("preprocessing")
    for split in (cfg.get("split"), preprocessing.get("split") if isinstance(preprocessing, dict) else None):
        fixed = split.get("fixed_interp") if isinstance(split, dict) else None
        if isinstance(fixed, dict) and "path" in fixed:
            fixed["path"] = convert(fixed["path"], "split.fixed_interp.path")
    inference = cfg.get("inference")
    if isinstance(inference, dict):
        batch = inference.get("batch")
        batch = batch if isinstance(batch, dict) else {}
        cases = batch.get("cases")
        cases = cases if isinstance(cases, list) else []
        for case in [inference.get("single"), batch, *cases]:
            if isinstance(case, dict) and isinstance(case.get("geom"), dict) and "structure_npz" in case["geom"]:
                case["geom"]["structure_npz"] = convert(case["geom"]["structure_npz"], "geom.structure_npz")
        if isinstance(batch.get("csv"), dict) and "path" in batch["csv"]:
            batch["csv"]["path"] = convert(batch["csv"]["path"], "inference.batch.csv.path")
        optimize = inference.get("optimize")
        if isinstance(optimize, dict):
            def backend_paths(block: dict[str, Any]) -> None:
                if "csv_path" in block:
                    block["csv_path"] = convert(block["csv_path"], "inference.optimize.backend_cfg.csv_path")
                for value in block.values():
                    if isinstance(value, dict):
                        backend_paths(value)
            if isinstance(optimize.get("backend_cfg"), dict):
                backend_paths(optimize["backend_cfg"])
    if isinstance(cfg.get("benchmark"), dict):
        cfg["benchmark"] = _map_external_paths(cfg["benchmark"], convert)
    return cfg


def resolve_config_paths(settings: dict[str, Any], base_dir: str | Path) -> dict[str, Any]:
    """Resolve YAML-owned roots; dataset and artifact references retain their owner."""
    base = Path(base_dir).resolve()
    def absolute(value: str, key: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a nonempty path")
        candidate = Path(value).expanduser()
        return str((base / candidate).resolve() if not candidate.is_absolute() else candidate.resolve())
    return _map_external_paths(settings, absolute)


def read_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError(f"configuration must be a YAML mapping: {path}")
    if "benchmark" not in cfg:
        cfg.setdefault("run_dir", "runs/mainline")
    return resolve_config_paths(cfg, path.parent)


def write_config(config_path: str | Path, settings: dict[str, Any], *, base_dir: str | Path) -> None:
    """Write generated settings with external paths relative to the new YAML."""
    path = Path(config_path).resolve()
    resolved = resolve_config_paths(settings, base_dir)
    def relative(value: str, key: str) -> str:
        try:
            return Path(os.path.relpath(value, path.parent)).as_posix()
        except ValueError:  # Paths on separate Windows drives stay absolute.
            return value
    payload = _map_external_paths(resolved, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
