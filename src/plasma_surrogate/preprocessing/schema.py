"""Schema contracts for cond/axis/channel preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class CondSchema:
    order: list[str]

    def _lookup(self, payload: dict[str, Any], key: str) -> float:
        cur: Any = payload
        for token in key.split("."):
            if isinstance(cur, dict) and token in cur:
                cur = cur[token]
            else:
                raise KeyError(f"Missing key in cond payload: {key}")
        return float(cur)

    def encode(self, cond_dict: dict[str, Any]) -> np.ndarray:
        values = np.array([self._lookup(cond_dict, key) for key in self.order], dtype=np.float64)
        invalid = [key for key, value in zip(self.order, values)
                   if not np.isfinite(value) or abs(value) > np.finfo(np.float32).max]
        if invalid:
            raise ValueError(f"Conditions require finite model inputs: {invalid}")
        return values.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {"order": self.order}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CondSchema":
        return cls(order=list(raw.get("order", [])))


@dataclass
class AxisSchema:
    mode: str = "steady"
    harmonics: int = 1
    unit: str | None = None

    def __post_init__(self) -> None:
        if self.unit is None:
            return
        if self.mode != "time" or not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("preprocessing.axis_schema.unit must be a nonempty unit label for time mode")
        self.unit = self.unit.strip()

    def encode(self, value: float = 0.0) -> np.ndarray:
        if self.mode == "steady":
            return np.zeros((0,), dtype=np.float32)
        if self.mode == "time":
            if not np.isfinite(value) or abs(value) > float(np.finfo(np.float32).max):
                raise ValueError("axis.value must encode to finite model inputs")
            return np.array([float(value)], dtype=np.float32)
        if self.mode == "phase_sincos":
            out: list[float] = []
            for k in range(1, self.harmonics + 1):
                ang = 2.0 * np.pi * k * float(value)
                out.extend([float(np.sin(ang)), float(np.cos(ang))])
            return np.array(out, dtype=np.float32)
        raise ValueError(f"Unknown axis mode: {self.mode}")

    def to_dict(self) -> dict[str, Any]:
        payload = {"mode": self.mode, "harmonics": self.harmonics}
        if self.unit is not None:
            payload["unit"] = self.unit
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AxisSchema":
        return cls(mode=raw.get("mode", "steady"), harmonics=int(raw.get("harmonics", 1)), unit=raw.get("unit"))
