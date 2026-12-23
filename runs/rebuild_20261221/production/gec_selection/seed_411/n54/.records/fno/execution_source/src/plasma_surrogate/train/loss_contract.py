"""Names consumed by the supervised loss calculation."""

from __future__ import annotations

from typing import Any


def validate_supervised_keys(supervised_cfg: dict[str, Any] | None) -> None:
    supported = {
        "density_decomposition", "derived_qoi", "huber_delta", "mask",
        "nan_region_policy", "normalization", "physical_weighting",
        "sample_mean_group_mode", "sample_mean_weight_denominator",
        "spatial", "target_weights", "type",
    }
    unknown = sorted(set(supervised_cfg or {}) - supported)
    if unknown:
        raise ValueError(f"train.loss.supervised contains unsupported keys: {unknown}")
