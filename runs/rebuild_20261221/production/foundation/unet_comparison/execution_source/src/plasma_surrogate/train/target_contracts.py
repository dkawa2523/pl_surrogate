"""Shared target and selection contracts for train dispatch lanes."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.train.selection import (
    SPATIAL_SELECTION_MODE,
    resolve_mainline_selection_weights,
    resolve_spatial_selection_config,
)


def to_true_eval(
    y: np.ndarray,
    idx: np.ndarray,
    y_vars: list[str],
    *,
    source_y_vars: list[str] | None = None,
) -> dict[str, np.ndarray]:
    source = list(source_y_vars or y_vars)
    pos = {name: i for i, name in enumerate(source)}
    return {name: y[idx, pos[name] : pos[name] + 1] for name in y_vars}


def resolve_target_vars(raw: Any, *, available: list[str], cfg_key: str) -> list[str]:
    if raw is None:
        return list(available)
    if not isinstance(raw, list) or len(raw) == 0:
        raise ValueError(f"{cfg_key} must be a non-empty list")
    target = [str(v) for v in raw]
    unknown = [v for v in target if v not in set(available)]
    if unknown:
        raise ValueError(f"{cfg_key} contains unknown vars: {unknown}; available={available}")
    if len(set(target)) != len(target):
        raise ValueError(f"{cfg_key} must not contain duplicates")
    return target


def resolve_allvars_target_family(raw: Any, *, cfg_key: str) -> str:
    family = str(raw if raw is not None else "allvars").strip().lower()
    if family != "allvars":
        raise ValueError(f"{cfg_key} must be allvars for mainline")
    return family


def validate_mainline_selection_contract(
    *,
    selection_cfg: dict[str, Any],
    target_vars: list[str],
    cfg_prefix: str,
) -> dict[str, float]:
    sel_mode = str(selection_cfg.get("mode", "last")).strip().lower()
    if sel_mode not in {
        "best_val_loss",
        SPATIAL_SELECTION_MODE,
    }:
        raise ValueError(
            f"{cfg_prefix}.selection.mode must be one of: "
            "best_val_spatial_objective, best_val_loss for mainline"
        )
    if sel_mode == SPATIAL_SELECTION_MODE:
        resolve_spatial_selection_config(selection_cfg)
    return resolve_mainline_selection_weights(
        selection_cfg=selection_cfg,
        target_vars=target_vars,
        cfg_prefix=cfg_prefix,
    )


__all__ = [
    "resolve_allvars_target_family",
    "resolve_target_vars",
    "to_true_eval",
    "validate_mainline_selection_contract",
]
