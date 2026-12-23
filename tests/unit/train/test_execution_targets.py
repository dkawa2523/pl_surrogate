from __future__ import annotations

import numpy as np
import pytest

from plasma_surrogate.data.grid_fields import assemble_grid_targets
from plasma_surrogate.preprocessing.scalers import TransformBundle, fit_scalers_train_only
from tests.unit.train.test_model_dispatch import _ctx


@pytest.mark.parametrize("mode", ["identity", "log10", "log10_floor", "log1p", "signed_log1p"])
@pytest.mark.parametrize("order", [["density", "response"], ["response", "density"]])
def test_selected_targets_match_dense_fitted_transforms(tmp_path, mode, order):
    fields = np.arange(1, 25, dtype=np.float32).reshape(4, 2, 3)
    # Insertion order differs from the second output layout. Nonlinear artifacts
    # are fitted once on the training cases and restored before either path.
    originals = {"density": fields * 1.0e12, "response": fields * 0.25}
    if mode in {"log10_floor", "log1p", "signed_log1p"}:
        originals["density"][:, 0, 0] = 0.0
    if mode == "signed_log1p":
        originals["response"][:, 1, 0] *= -1.0
    cases = [{"case_id": f"case_{i}", "y": {name: values[i] for name, values in originals.items()}}
             for i in range(4)]
    specs = {name: {"value_transform": mode, "scaler": "zscore", "fit_scope": "all",
                    "clip": {"mode": "none"}, **({"floor": 1.0e-30} if mode == "log10_floor" else {})}
             for name in order}
    fitted = fit_scalers_train_only(
        np.arange(4, dtype=np.float32).reshape(-1, 1),
        {name: originals[name] for name in order}, np.array([0, 1]), target_transforms=specs,
    )
    transforms = TransformBundle.from_dict(**fitted.to_dict())
    layout = {"vars": order, "shape": [2, 2, 3], "order": "C"}
    dense = assemble_grid_targets(cases, layout)
    expected = transforms.transform_fields(dense)

    ctx = _ctx(tmp_path, "ffno", order)
    ctx.cases, ctx.h, ctx.w, ctx.transforms = cases, 2, 3, transforms
    ctx.te = np.array([3, 2])
    for indices, names in [(np.array([1, 0]), order), (np.array([2]), order[1:])]:
        scaled = ctx.scaled_targets(indices, names)
        assert scaled.dtype == np.float32 and scaled.flags.c_contiguous
        np.testing.assert_array_equal(scaled, expected[indices][:, [order.index(key) for key in names]])

    physical = ctx.test_targets(order[::-1])
    assert list(physical) == order[::-1]
    for i, name in enumerate(order):
        np.testing.assert_array_equal(physical[name], dense[ctx.te, i:i + 1])
        for j, case in enumerate(cases):
            np.testing.assert_array_equal(case["y"][name], dense[j, i])


def test_training_target_assembly_validates_selected_case_fields(tmp_path):
    ctx = _ctx(tmp_path, "ffno", ["response"])
    del ctx.cases[0]["y"]["response"]
    with pytest.raises(ValueError, match="case_0.*response"):
        ctx.scaled_targets(ctx.tr, ctx.y_vars)
    ctx.cases[ctx.te[0]]["y"]["response"] = np.zeros((1, 4))
    with pytest.raises(ValueError, match="case_7.*response.*shape"):
        ctx.test_targets(ctx.y_vars)
