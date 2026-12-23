"""Small checks shared by the model configuration owners."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


def checked_config(raw: Mapping[str, Any] | None, *, path: str, allowed: Iterable[str] | None = None) -> dict[str, Any]:
    """Copy a configuration mapping and reject settings its consumer cannot use."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{path} must be a mapping")
    cfg = dict(raw)
    unknown = [] if allowed is None else sorted(set(cfg) - set(allowed), key=str)
    if unknown:
        raise ValueError(f"Unsupported {path} keys: {unknown}")
    return cfg
