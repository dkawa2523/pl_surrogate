from __future__ import annotations

import pytest

torch = pytest.importorskip('torch')

from plasma_surrogate.preprocessing.scalers import Scaler
from experiments.icp_stage4.scripts.optimize_regular_layout_representation_v1 import (
    RepresentationSurrogate,
)


def _stub(*, mean: bool) -> RepresentationSurrogate:
    surrogate = RepresentationSurrogate.__new__(RepresentationSurrogate)
    surrogate.device = torch.device("cpu")
    surrogate.h = 7
    surrogate.w = 9
    surrogate.r = torch.arange(9, dtype=torch.float32)[None].expand(7, -1)
    surrogate.z = torch.arange(7, dtype=torch.float32)[:, None].expand(-1, 9)
    surrogate.dr = 1.0
    surrogate.dz = 1.0
    surrogate.source_mean_index = 0 if mean else None
    return surrogate


def test_optimization_source_mean_is_neutral_to_duplicate_coil_count() -> None:
    decoded = {"llcoil": torch.tensor([1.0])}
    one_center = torch.tensor([[4.0]])
    one_height = torch.tensor([[3.0]])
    four_centers = one_center.expand(-1, 4)
    four_heights = one_height.expand(-1, 4)

    mean_surrogate = _stub(mean=True)
    one_mean = mean_surrogate.source_from_centers(
        decoded, centers=one_center, heights=one_height
    )
    four_mean = mean_surrogate.source_from_centers(
        decoded, centers=four_centers, heights=four_heights
    )
    torch.testing.assert_close(four_mean, one_mean)


def test_optimization_source_sum_remains_backward_compatible() -> None:
    decoded = {"llcoil": torch.tensor([1.0])}
    one_center = torch.tensor([[4.0]])
    one_height = torch.tensor([[3.0]])
    sum_surrogate = _stub(mean=False)

    one = sum_surrogate.source_from_centers(
        decoded, centers=one_center, heights=one_height
    )
    four = sum_surrogate.source_from_centers(
        decoded, centers=one_center.expand(-1, 4), heights=one_height.expand(-1, 4)
    )
    torch.testing.assert_close(four, 4.0 * one)


def test_optimization_source_accepts_one_size_per_coil() -> None:
    decoded = {"llcoil": torch.tensor([1.0])}
    surrogate = _stub(mean=True)
    centers = torch.tensor([[2.0, 6.0]])
    heights = torch.tensor([[3.0, 3.0]])

    common = surrogate.source_from_centers(
        decoded, centers=centers, heights=heights
    )
    variable = surrogate.source_from_centers(
        decoded,
        centers=centers,
        heights=heights,
        sizes=torch.tensor([[0.6, 1.4]]),
    )

    assert common.shape == variable.shape
    assert not torch.allclose(common, variable)


def test_predict_from_sdf_preserves_none_scaled_mean_source() -> None:
    class _CaptureModel:
        def __init__(self) -> None:
            self.input: torch.Tensor | None = None

        def _torch_forward(self, value: torch.Tensor) -> torch.Tensor:
            self.input = value
            return value[:, 1:2] + value[:, 2:3]

    surrogate = RepresentationSurrogate.__new__(RepresentationSurrogate)
    surrogate.h = 3
    surrogate.w = 4
    surrogate.sdf_index = 0
    surrogate.source_index = 1
    surrogate.source_sum_index = None
    surrogate.source_mean_index = 1
    surrogate.static_scaled = torch.zeros((2, 3, 4), dtype=torch.float32)
    surrogate.channels = ["part_sdf_union", "part_source_mean"]
    surrogate.dynamic_scalers = {
        "part_sdf_union": Scaler.from_dict({"type": "zscore", "mean": [1.0], "std": [2.0]}),
        "part_source_mean": Scaler.from_dict({"type": "none"}),
    }
    surrogate.y_scalers = {"ne": Scaler.from_dict({"type": "robust", "median": [2.0], "iqr": [3.0]})}
    surrogate.output_keys = ["ne"]
    surrogate.model = _CaptureModel()
    surrogate._scaled_conditions = lambda decoded, count: torch.zeros((1, 1))

    source = torch.full((1, 3, 4), 0.375, dtype=torch.float32, requires_grad=True)
    output, _, _ = surrogate.predict_from_sdf(
        {"pp": torch.tensor([1.0])},
        count=4,
        mask=torch.zeros((1, 3, 4)),
        sdf=torch.ones((1, 3, 4)),
        source=source,
    )

    assert surrogate.model.input is not None
    # Input order is one condition followed by the two spatial channels.
    torch.testing.assert_close(surrogate.model.input[:, 2], source)
    torch.testing.assert_close(output["ne"], source * 3 + 2)
    output["ne"].sum().backward()
    torch.testing.assert_close(source.grad, torch.full_like(source, 3))
