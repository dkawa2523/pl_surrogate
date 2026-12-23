"""Assemble fixed-grid targets in the order declared by the output layout."""

from __future__ import annotations

from typing import Any

import numpy as np


def grid_target_names(cases: list[dict[str, Any]]) -> list[str]:
    targets = list(cases[0]["y"]) if cases else []
    if not targets:
        raise ValueError("Dataset fields must include at least one target variable")
    return targets


def assemble_grid_targets(cases: list[dict[str, Any]], layout: dict[str, Any]) -> np.ndarray:
    """Return physical targets as [case, target, height, width]."""
    targets = layout.get("vars", [])
    if (
        not isinstance(targets, list)
        or not targets
        or any(not isinstance(name, str) or not name.strip() for name in targets)
        or len(set(targets)) != len(targets)
    ):
        raise ValueError("output_layout.vars must contain unique, nonempty target names")
    shape = layout.get("shape", [])
    if (
        layout.get("order") != "C"
        or not isinstance(shape, list)
        or len(shape) != 3
        or any(type(size) is not int or size <= 0 for size in shape)
        or shape[0] != len(targets)
    ):
        raise ValueError(f"output_layout must use C order and shape [targets,H,W]; got {layout}")

    fields = np.empty((len(cases), *shape), dtype=np.float32)
    expected_shape = tuple(shape[1:])
    for case_index, case in enumerate(cases):
        case_fields = case["y"]
        for target_index, name in enumerate(targets):
            if name not in case_fields:
                raise ValueError(f"Case {case['case_id']!r} is missing output_layout target {name!r}")
            values = np.asarray(case_fields[name], dtype=np.float32)
            if values.shape != expected_shape:
                raise ValueError(
                    f"Case {case['case_id']!r} target {name!r} has shape {values.shape}; "
                    f"output_layout requires {expected_shape}"
                )
            fields[case_index, target_index] = values
    return fields
