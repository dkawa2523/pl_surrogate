"""Shared Bohm-flux metrics for ICP surrogate optimization."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


E_CHARGE = 1.602176634e-19
ATOMIC_MASS = 1.66053906660e-27
ARGON_ION_MASS = 39.948 * ATOMIC_MASS


class BohmMetrics:
    """Evaluate density and radial Bohm-flux uniformity in a wafer-near band.

    Radial bins have equal annular area. ``radial_min`` and ``radial_max``
    define the objective interval without changing the density constraint,
    which remains the area-weighted mean over the complete wafer profile.
    """

    def __init__(
        self,
        surrogate: Any,
        radial_bins: int,
        radial_min: float | None = None,
        radial_max: float | None = None,
        radial_binning: str = "equal_area",
    ) -> None:
        radius = surrogate.radial_np.astype(np.float64)
        lower = float(radius.min()) if radial_min is None else float(radial_min)
        upper = float(radius.max()) if radial_max is None else float(radial_max)
        if lower < 0.0 or upper <= lower:
            raise ValueError(f"invalid radial interval: [{lower}, {upper}]")
        selected = (radius >= lower) & (radius <= upper)
        if not np.any(selected):
            raise ValueError(f"no profile columns in radial interval [{lower}, {upper}]")

        if radial_binning == "equal_area":
            edges = np.sqrt(np.linspace(lower**2, upper**2, int(radial_bins) + 1))
        elif radial_binning == "uniform_radius":
            edges = np.linspace(lower, upper, int(radial_bins) + 1)
        else:
            raise ValueError(
                "radial_binning must be 'equal_area' or 'uniform_radius', "
                f"got {radial_binning!r}"
            )
        index = np.clip(np.digitize(radius, edges[1:-1]), 0, int(radial_bins) - 1)
        self.bin_masks = [
            torch.from_numpy(selected & (index == bin_index)).to(surrogate.device)
            for bin_index in range(int(radial_bins))
        ]
        if any(not bool(torch.any(mask)) for mask in self.bin_masks):
            raise ValueError("radial binning produced an empty bin")
        self.selected_mask = torch.from_numpy(selected).to(surrogate.device)
        self.selected_bin_index = torch.from_numpy(index[selected]).to(
            surrogate.device, dtype=torch.long
        )
        self.radial_bins = int(radial_bins)

        self.radial_edges = edges
        self.radial_centers = 0.5 * (edges[:-1] + edges[1:])
        self.radial_range = (lower, upper)
        self.radial_binning = radial_binning
        self.s = surrogate

    def __call__(self, fields: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        ni = torch.clamp(fields["ni"], min=1.0e8)
        te = torch.clamp(fields["Te"], min=0.05)
        bohm = ni * torch.sqrt(te * (E_CHARGE / ARGON_ION_MASS))
        density = 0.5 * (torch.clamp(fields["ne"], min=1.0e8) + ni)
        selector = self.s.selector[None]
        bohm_columns = torch.sum(
            torch.where(selector, bohm, torch.zeros_like(bohm)), dim=1
        )[:, self.s.profile_columns]
        density_columns = torch.sum(
            torch.where(selector, density, torch.zeros_like(density)), dim=1
        )[:, self.s.profile_columns]
        bohm_columns = bohm_columns / self.s.profile_counts[None]
        density_columns = density_columns / self.s.profile_counts[None]

        weights = self.s.radial_weights[None]
        mean_density = torch.sum(weights * density_columns, dim=1) / torch.sum(weights, dim=1)
        local_weights = weights[:, self.selected_mask].expand(bohm_columns.shape[0], -1)
        local_flux = bohm_columns[:, self.selected_mask]
        scatter_index = self.selected_bin_index[None].expand(bohm_columns.shape[0], -1)
        area = torch.zeros(
            (bohm_columns.shape[0], self.radial_bins),
            dtype=bohm_columns.dtype,
            device=bohm_columns.device,
        )
        weighted_flux = torch.zeros_like(area)
        area.scatter_add_(1, scatter_index, local_weights)
        weighted_flux.scatter_add_(1, scatter_index, local_weights * local_flux)
        flux = weighted_flux / area
        mean_flux = torch.sum(area * flux, dim=1) / torch.sum(area, dim=1)
        deviation = torch.abs(flux / torch.clamp(mean_flux[:, None], min=1.0) - 1.0)
        maximum = torch.max(deviation, dim=1).values
        beta = 30.0
        smooth = (
            torch.logsumexp(beta * deviation, dim=1) - math.log(deviation.shape[1])
        ) / beta
        return {
            "mean_density": mean_density,
            "mean_flux": mean_flux,
            "bin_flux": flux,
            "max_deviation": maximum,
            "smooth_max_deviation": smooth,
            "bohm_field": bohm,
        }
