"""Virtual wafer sampling for the two GEC-CCP argon flux experiments."""
from __future__ import annotations

import numpy as np

from plasma_surrogate.data.geometry_context import GeometryContext

ARGON_ION_MASS_KG = 6.6335209e-26
ELEMENTARY_CHARGE_C = 1.602176634e-19


class VirtualWafer:
    """Sample the first plasma layers above z=0 and integrate in annuli."""

    def __init__(self, geometry: GeometryContext, radius_mm: float, layers: int) -> None:
        if not np.isfinite(radius_mm) or radius_mm <= 0 or layers < 1:
            raise ValueError("wafer radius and layers must be positive")
        r, z = np.asarray(geometry.coord_grid, dtype=np.float64)
        radii, heights = r[0], z[:, 0]
        radius_m = radius_mm * 1e-3
        if radii.size < 2 or np.any(np.diff(radii) <= 0) or np.any(np.diff(heights) <= 0):
            raise ValueError("wafer sampling requires increasing r,z coordinates")
        # Compare in the grid precision so that e.g. float32(0.05) belongs to a 50 mm disk.
        edge = float(np.asarray(radius_m, dtype=geometry.coord_grid.dtype))
        if edge > radii[-1]:
            raise ValueError("wafer exceeds the available radial grid")
        self.columns = np.flatnonzero(radii <= edge)
        self.r_m = radii[self.columns]
        plasma = np.asarray(geometry.mask_plasma) > 0.5
        self.shape = plasma.shape
        rows = [np.flatnonzero(plasma[:, col] & (heights > 0))[:layers] for col in self.columns]
        if not rows or any(len(row) != layers for row in rows):
            raise ValueError("insufficient wafer-near plasma cells for the requested radius and layers")
        self.rows = np.stack(rows)
        self.z_range_mm = (1000 * heights[self.rows[0, [0, -1]]]).tolist()
        dr = float(np.median(np.diff(radii)))
        self.spacing_mm = dr * 1000
        # Half-cell boundaries cover the whole disk, including its centre and outer ring.
        midpoints = 0.5 * (self.r_m[1:] + self.r_m[:-1])
        areas = np.diff(np.r_[0.0, midpoints, radius_m] ** 2)
        self.weights = areas / areas.sum()

    def flux(self, fields: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
        ni, te = (np.squeeze(np.asarray(fields[key], dtype=np.float64)) for key in ("ni", "Te"))
        if ni.shape != self.shape or te.shape != self.shape:
            raise ValueError("ni and Te must match the wafer grid")
        at_wafer = self.rows, self.columns[:, None]
        speed = np.sqrt(ELEMENTARY_CHARGE_C * np.maximum(te[at_wafer], 0) / ARGON_ION_MASS_KG)
        profile = np.mean(np.maximum(ni[at_wafer], 0) * speed, axis=1)
        mean = float(np.sum(self.weights * profile))
        if not np.isfinite(mean) or mean <= 0:
            raise ValueError("relative uniformity requires finite positive mean Bohm flux")
        return profile, mean
