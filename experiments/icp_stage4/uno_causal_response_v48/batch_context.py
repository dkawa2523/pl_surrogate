"""Process-local batch identity and teacher cache for isolated v48.

The main benchmark stack intentionally passes only model inputs to ``forward``.
This module records the global case indices selected by the compact spatial
feature source so the experimental model can retrieve *training targets* for
its auxiliary Aphi/Pabs loss.  The retrieved fields never enter the forward
input tensor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


CURRENT_GLOBAL_INDICES: np.ndarray | None = None
AUX_TARGETS: np.ndarray | None = None
AUX_METADATA: dict[str, Any] = {}


def configure(aux_path: str | Path, metadata: dict[str, Any]) -> None:
    global AUX_TARGETS, AUX_METADATA
    AUX_TARGETS = np.load(Path(aux_path), mmap_mode="r")
    if AUX_TARGETS.ndim != 4 or AUX_TARGETS.shape[1] != 3:
        raise ValueError(f"v48 auxiliary target cache must be [N,3,H,W], got {AUX_TARGETS.shape}")
    AUX_METADATA = dict(metadata)


def set_indices(indices: np.ndarray) -> None:
    global CURRENT_GLOBAL_INDICES
    CURRENT_GLOBAL_INDICES = np.asarray(indices, dtype=np.int64).reshape(-1).copy()


def current_auxiliary() -> np.ndarray:
    if AUX_TARGETS is None:
        raise RuntimeError("v48 auxiliary target cache is not configured")
    if CURRENT_GLOBAL_INDICES is None:
        raise RuntimeError("v48 batch case indices were not recorded before auxiliary loss")
    return np.asarray(AUX_TARGETS[CURRENT_GLOBAL_INDICES], dtype=np.float32)

