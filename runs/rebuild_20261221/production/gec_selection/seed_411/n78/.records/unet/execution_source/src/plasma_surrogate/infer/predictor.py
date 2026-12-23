"""Inference model prediction dispatch."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.core.model_specs import (
    PREDICTION_CONDITION, PREDICTION_GEOMETRY, PREDICTION_SPATIAL, get_model_spec,
)
from plasma_surrogate.data.geometry_context import GeometryContext
from plasma_surrogate.infer.features import InferenceFeatureBuilder


def predict_fields(
    model: Any, cond_vec: np.ndarray, geom: GeometryContext, *,
    feature_builder: InferenceFeatureBuilder, case_structure: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Dispatch once using the model's declared numerical input contract."""
    spec = get_model_spec(model.model_type)
    inputs = {}
    if spec.prediction_inputs == PREDICTION_GEOMETRY:
        inputs["geom_ctx"] = geom
    elif spec.prediction_inputs not in {PREDICTION_CONDITION, PREDICTION_SPATIAL}:
        raise ValueError(f"Unsupported prediction inputs for {spec.name}: {spec.prediction_inputs!r}")
    if spec.requires_spatial_features:
        if spec.requires_scaled_spatial_features:
            feature_builder.require_coord_feature_scaling_enabled()
        channels = model.input_feature_channels
        rows = feature_builder.build_grid_feature_rows(geom, channels, case_structure=case_structure)
        h, w = geom.mask_plasma.shape
        inputs["spatial_features"] = rows.reshape(1, h, w, len(channels))
    pred = model.predict_fields(cond_vec[None, :], **inputs)
    return {key: np.asarray(values[0], dtype=np.float32) for key, values in pred.items()}
