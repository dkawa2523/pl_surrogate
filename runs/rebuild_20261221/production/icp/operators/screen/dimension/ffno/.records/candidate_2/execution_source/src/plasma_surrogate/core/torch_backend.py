"""Load the optional numerical backend when a Torch operation is selected."""

from __future__ import annotations

import importlib
from functools import lru_cache
from types import ModuleType


@lru_cache(maxsize=1)
def _load_torch() -> tuple[ModuleType | None, Exception | None]:
    try:
        return importlib.import_module("torch"), None
    except (ImportError, OSError, RuntimeError) as exc:
        return None, exc


def torch_runtime_available() -> bool:
    """Check the same cached import that selected model operations use."""
    module, _ = _load_torch()
    return module is not None


def require_torch() -> ModuleType:
    """Return Torch, or explain why the selected optional backend cannot run."""
    module, error = _load_torch()
    if module is None:
        raise RuntimeError(
            "Torch runtime is unavailable. Install plasma-surrogate[torch] in this "
            "Python environment and check its native library dependencies. "
            f"Import failed: {error}"
        ) from error
    return module
