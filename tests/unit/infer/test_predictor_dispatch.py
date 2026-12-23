from __future__ import annotations

import numpy as np
import pytest

from plasma_surrogate.infer.predictor import predict_fields


def test_model_internal_type_error_is_not_retried_as_a_different_interface() -> None:
    class FailingModel:
        model_type = "global_resmlp"
        calls = 0

        def predict_fields(self, cond):
            self.calls += 1
            raise TypeError("model calculation failed")

    model = FailingModel()
    with pytest.raises(TypeError, match="model calculation failed"):
        predict_fields(model, np.zeros(2, dtype=np.float32), None, feature_builder=None)
    assert model.calls == 1
