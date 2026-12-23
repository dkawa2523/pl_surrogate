"""Shared conditioning helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.preprocessing.schema import AxisSchema, CondSchema


def build_cond_vector_with_axis(
    cond: dict[str, Any],
    axis_value: float,
    cond_schema: CondSchema,
    axis_schema: AxisSchema,
) -> np.ndarray:
    """Encode one case, with condition columns followed by axis columns."""
    return np.concatenate((cond_schema.encode(cond), axis_schema.encode(axis_value)))


def build_cond_matrix_with_axis(
    cases: list[dict[str, Any]],
    cond_schema: CondSchema,
    axis_schema: AxisSchema,
) -> np.ndarray:
    """Encode case cond and axis into [N, Ccond+Caxis] matrix."""

    return np.stack([
        build_cond_vector_with_axis(case["cond"], float(case.get("axis", 0.0)), cond_schema, axis_schema)
        for case in cases
    ])
