"""Small helpers for train-time model artifact metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from plasma_surrogate.core.input_modes import (
    EFFECTIVE_RUNTIME_METADATA_KEYS,
    merge_effective_runtime_metadata,
)


CHECKPOINT_TRAINING_PROVENANCE_KEYS = (
    "loss_protocol_effective",
    "loss_protocol_version",
    "loss_protocol_definition_hash",
    "loss_protocol_effective_config",
    "case_supervision_pack_used",
    "case_supervision_pack_storage",
    "case_supervision_channels",
)


def merge_checkpoint_dispatch_metadata(
    *,
    runtime_meta: dict[str, Any] | None,
    dispatch_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    """Keep runtime and objective provenance needed to trust a checkpoint.

    Training adapters expose additional diagnostics through ``dispatch_meta``.
    Checkpoints intentionally retain only the stable runtime contract plus the
    loss/case-supervision provenance that proves which objective produced the
    weights.  Other potentially large or model-specific diagnostics stay in
    the run manifest.
    """

    return merge_effective_runtime_metadata(
        runtime_meta=runtime_meta,
        dispatch_meta=dispatch_meta,
        keys=(*EFFECTIVE_RUNTIME_METADATA_KEYS, *CHECKPOINT_TRAINING_PROVENANCE_KEYS),
    )


@dataclass
class TrainDispatchResult:
    model: Any
    history: list[dict[str, float]]
    pred_eval: dict[str, np.ndarray]
    true_eval: dict[str, np.ndarray]
    metrics: dict[str, float] = field(default_factory=dict)
    r2_scores: dict[str, float] = field(default_factory=dict)
    extra_artifacts: dict[str, Any] = field(default_factory=dict)
    checkpoint_meta: dict[str, Any] = field(default_factory=dict)
    prediction_config: dict[str, Any] = field(default_factory=dict)
    evaluation_geometry: Any | None = None
    held_out_path: Path | None = None
    test_case_ids: tuple[str, ...] = ()
