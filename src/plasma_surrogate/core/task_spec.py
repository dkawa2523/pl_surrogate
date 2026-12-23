"""The fixed grid and ordered targets, as actually consumed by preprocessing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from plasma_surrogate.data.geometry_context import GeometryContext
from plasma_surrogate.features.geometry_feature_store import geometry_source_hash, hash_array


@dataclass
class GridSpec:
    axes_order: tuple[str, ...]
    coord_components: tuple[str, ...]
    shape: tuple[int, ...]
    coord_source: str
    coord_grid_hash: str
    coord_system: str = "cartesian"
    coord_units: dict[str, str] = field(default_factory=dict)
    domain_kind: str = "plasma"

    def __post_init__(self) -> None:
        self.shape = tuple(self.shape)
        self.axes_order = tuple(self.axes_order)
        self.coord_components = tuple(self.coord_components)
        if len(self.shape) != 2 or any(type(size) is not int or size <= 0 for size in self.shape):
            raise ValueError("grid_spec.shape requires two positive integer dimensions")
        if len(self.coord_components) != 2:
            raise ValueError("grid_spec.coord_components must name both axes")
        if self.domain_kind not in {"plasma", "all_domain"}:
            raise ValueError("grid_spec.domain_kind must be plasma or all_domain")
        if len(self.axes_order) != len(self.shape):
            raise ValueError("axes_order length must match shape dims")
        if len(set(self.axes_order)) != len(self.axes_order):
            raise ValueError("axes_order must be unique")
        if len(set(self.coord_components)) != len(self.coord_components):
            raise ValueError("coord_components must be unique")
        if not self.coord_source or not self.coord_grid_hash:
            raise ValueError("grid_spec requires the fitted coordinate source and array hash")
        if any(key not in self.coord_components or not isinstance(unit, str) or not unit.strip()
               for key, unit in self.coord_units.items()):
            raise ValueError("grid_spec.coord_units must name coordinate components with nonempty units")

    def verify_geometry(
        self, geometry: GeometryContext, *, operation: str
    ) -> None:
        if geometry.coord_source != self.coord_source:
            raise ValueError(
                f"{operation}: geometry does not provide the fitted coordinate source {self.coord_source!r} "
                f"(loaded {geometry.coord_source!r})"
            )
        if geometry.domain_kind != self.domain_kind:
            raise ValueError(f"{operation}: geometry domain kind differs from the fitted grid")
        if (
            geometry.mask_plasma.shape != self.shape or hash_array(geometry.coord_grid) != self.coord_grid_hash
        ):
            raise ValueError(f"{operation}: geometry coordinate grid differs from the fitted preprocessing grid")


@dataclass
class TaskSpec:
    grid_spec: GridSpec
    base_geometry_hash: str
    targets: list[dict[str, Any]]

    def __post_init__(self) -> None:
        if not self.base_geometry_hash:
            raise ValueError("schema requires the fitted base_geometry_hash")
        names = self.names
        if not names or len(set(names)) != len(names) or not all(isinstance(name, str) and name.strip() for name in names):
            raise ValueError("schema.targets must contain unique nonempty target ids")

    @property
    def names(self) -> list[str]:
        return [target["id"] for target in self.targets]

    @property
    def units(self) -> dict[str, str]:
        return {target["id"]: target.get("units", "") for target in self.targets}

    @property
    def output_layout(self) -> dict[str, Any]:
        return {"order": "C", "shape": [len(self.targets), *self.grid_spec.shape], "vars": self.names}

    def verify_base_geometry(self, geometry: GeometryContext, *, operation: str) -> None:
        self.grid_spec.verify_geometry(geometry, operation=operation)
        if geometry_source_hash(geometry) != self.base_geometry_hash:
            raise ValueError(f"{operation}: base geometry differs from the fitted preprocessing geometry")

    def to_dict(self) -> dict[str, Any]:
        schema = asdict(self)
        for key in ("axes_order", "coord_components", "shape"):
            schema["grid_spec"][key] = list(schema["grid_spec"][key])
        return schema


def build_grid_metadata(
    shape: tuple[int, int], coord_source: str, configured: dict[str, Any], *, coord_grid_hash: str
) -> dict[str, Any]:
    radial = coord_source == "rz_linear"
    metadata = {
        "axes_order": ["z", "r"] if radial else ["y", "x"],
        "coord_components": ["r", "z"] if radial else ["x", "y"],
        "coord_system": "rz" if radial else "cartesian",
        **configured,
        "coord_source": coord_source,
        "coord_grid_hash": coord_grid_hash,
        "shape": list(shape),
    }
    if "shape" in configured and tuple(configured["shape"]) != tuple(shape):
        raise ValueError("task_spec.grid_spec.shape must match the loaded field grid")
    return metadata


def write_run_metadata(run_dir: Path, cfg: dict[str, Any]) -> None:
    """Mark a successful run only after preprocessing has written its schema."""
    unknown = set(cfg.get("task_spec", {})) - {"grid_spec", "metadata"}
    if unknown:
        raise ValueError(f"Unsupported task_spec keys {sorted(unknown)}; declare targets in dataset.targets")
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
