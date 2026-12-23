from __future__ import annotations

import pytest

from plasma_surrogate.benchmark.runner import _primary_metric_value


def test_primary_metric_value_rejects_missing_metric() -> None:
    with pytest.raises(ValueError, match="primary_metric='missing'.*not available"):
        _primary_metric_value(
            {"model_id": "fno", "surrogate_quality_score": 1.0},
            primary_metric="missing",
            model_name="fno",
        )


def test_primary_metric_value_rejects_non_numeric_metric() -> None:
    with pytest.raises(ValueError, match="primary_metric='surrogate_quality_score'.*must be numeric"):
        _primary_metric_value(
            {"model_id": "fno", "surrogate_quality_score": ""},
            primary_metric="surrogate_quality_score",
            model_name="fno",
        )
