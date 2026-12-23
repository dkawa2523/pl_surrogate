"""Adapt benchmark runtime data to the shared evaluation geometry."""

from __future__ import annotations

from typing import Any

from plasma_surrogate.eval.spatial_geometry import EvaluationSpatialGeometry, resolve_evaluation_spatial_geometry


def materialize_evaluation_spatial_geometry(*, context: Any, **kwargs: Any) -> EvaluationSpatialGeometry:
    dataset = getattr(context, "dataset", None)
    cases = getattr(dataset, "cases", []) or []
    return resolve_evaluation_spatial_geometry(
        dataset_case_ids=tuple(str(case.get("case_id", index)) for index, case in enumerate(cases)),
        spatial_shape=dataset.shape,
        case_structure_feature_pack=context.bundle.schemas.get("case_structure_feature_pack"),
        static_spatial_feature_pack=context.bundle.schemas.get("static_spatial_feature_pack"),
        coord_feature_pack=context.bundle.schemas.get("coord_feature_pack"),
        **kwargs,
    )
