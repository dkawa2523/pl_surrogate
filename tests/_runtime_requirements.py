from __future__ import annotations

import importlib
from types import ModuleType

import pytest

from plasma_surrogate.core.torch_backend import torch_runtime_available

_SKIP_TORCH_RUNTIME_UNAVAILABLE = "torch runtime unavailable in this environment"
_SKIP_OPTUNA_MISSING = "optuna missing"


def require_torch_runtime() -> None:
    if not torch_runtime_available():
        pytest.skip(_SKIP_TORCH_RUNTIME_UNAVAILABLE)


def require_optuna() -> ModuleType:
    try:
        return importlib.import_module("optuna")
    except ImportError:
        pytest.skip(_SKIP_OPTUNA_MISSING)
