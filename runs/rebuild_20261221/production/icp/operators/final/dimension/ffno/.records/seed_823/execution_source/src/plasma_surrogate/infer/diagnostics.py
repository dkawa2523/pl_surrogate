"""Physics diagnostics for single-case inference."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.data.geometry_context import GeometryContext
from plasma_surrogate.eval.metrics import bc_mae, grid_laplacian_proxy
from plasma_surrogate.core.physics_numeric import boundary_operator_target


def collect_inference_diagnostics(
    *,
    fields_phys: dict[str, np.ndarray],
    geom_ctx: GeometryContext,
    potential_field: np.ndarray | None,
    band_mask: np.ndarray,
    op_inputs: dict[str, np.ndarray] | None,
    bo_cfg: dict[str, Any],
    include_maps: bool = False,
    permittivity_available: bool = True,
    physics_enabled: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    active_band = band_mask > 0.5
    diagnostics: dict[str, Any] = {
        "n_active": int(np.sum(geom_ctx.mask_plasma > 0.5)),
        "boundary_band_n": int(np.sum(active_band)),
        "coord_grid_source_applied": geom_ctx.coord_source,
        "physics_diagnostics_available": False,
        "field_count": len(fields_phys),
        "domain_kind": geom_ctx.domain_kind,
        "permittivity_source": geom_ctx.permittivity_source,
        "field_statistics_scope": "all_grid",
        "field_statistics_definition": "min/max over finite values; finite_ratio over all stored values",
        "domain_statistics_scope": "declared_domain",
        "statistics_aggregation": "single_case",
    }
    alternative_id = geom_ctx.regions.get("alternative_id")
    if alternative_id is not None:
        diagnostics["geometry_alternative_id"] = str(np.asarray(alternative_id).item())
    unavailable: dict[str, str] = {}
    domain_mask = np.asarray(geom_ctx.mask_plasma) > 0.5
    for name, value in sorted(fields_phys.items()):
        arr = np.asarray(value, dtype=np.float32)
        finite = np.isfinite(arr)
        diagnostics[f"finite_ratio_{name}"] = float(np.mean(finite)) if arr.size else float("nan")
        if np.any(finite):
            diagnostics[f"min_{name}"] = float(np.min(arr[finite]))
            diagnostics[f"max_{name}"] = float(np.max(arr[finite]))
        else:
            diagnostics[f"min_{name}"] = float("nan")
            diagnostics[f"max_{name}"] = float("nan")
        try:
            active = np.broadcast_to(domain_mask, arr.shape)
        except ValueError as error:
            raise ValueError(
                f"Inference field {name!r} shape {arr.shape} does not align with declared domain {domain_mask.shape}"
            ) from error
        domain_values = arr[active]
        domain_finite = np.isfinite(domain_values)
        nonfinite_count = int(np.count_nonzero(~domain_finite))
        diagnostics[f"domain_nonfinite_count_{name}"] = nonfinite_count
        diagnostics[f"domain_finite_ratio_{name}"] = (
            float(np.mean(domain_finite)) if domain_values.size else float("nan")
        )
        if domain_values.size and not nonfinite_count:
            diagnostics[f"domain_min_{name}"] = float(np.min(domain_values))
            diagnostics[f"domain_max_{name}"] = float(np.max(domain_values))
        else:
            diagnostics[f"domain_min_{name}"] = float("nan")
            diagnostics[f"domain_max_{name}"] = float("nan")
            reason = "nonfinite_values_in_declared_domain" if domain_values.size else "empty_declared_domain"
            unavailable[f"domain_min_{name}"] = unavailable[f"domain_max_{name}"] = reason
            if not domain_values.size:
                unavailable[f"domain_finite_ratio_{name}"] = reason

    diagnostics_maps: dict[str, np.ndarray] = {}
    if include_maps:
        diagnostics_maps["boundary_band_mask"] = band_mask.astype(np.float32)

    if not physics_enabled:
        unavailable["potential_grid_laplacian_mae"] = unavailable["bc_potential_mae"] = "physics_diagnostics_disabled"
    elif potential_field is None:
        unavailable["potential_grid_laplacian_mae"] = unavailable["bc_potential_mae"] = "missing_potential"
    else:
        if not permittivity_available:
            unavailable["potential_grid_laplacian_mae"] = "missing_case_permittivity"
        else:
            laplacian = grid_laplacian_proxy(potential_field[0], eps=geom_ctx.eps)[0]
            if laplacian.size and np.all(np.isfinite(laplacian)):
                diagnostics["potential_grid_laplacian_mae"] = float(np.mean(np.abs(laplacian), dtype=np.float64))
                diagnostics["potential_grid_laplacian_definition"] = "unit_grid_laplacian_times_eps"
                if include_maps:
                    diagnostics_maps["potential_grid_laplacian_map"] = laplacian
                    diagnostics["potential_grid_laplacian_map_l2"] = float(np.sqrt(np.mean(laplacian.astype(np.float64) ** 2)))
            else:
                unavailable["potential_grid_laplacian_mae"] = "empty_or_nonfinite_grid_laplacian"
        if geom_ctx.bc_dir_mask is None or geom_ctx.bc_dir_value is None:
            unavailable["bc_potential_mae"] = "missing_dirichlet_data"
        elif not np.any(geom_ctx.bc_dir_mask > 0.5):
            unavailable["bc_potential_mae"] = "empty_dirichlet_mask"
        else:
            error = bc_mae(potential_field[0], geom_ctx.bc_dir_mask, geom_ctx.bc_dir_value)
            if np.isfinite(error):
                diagnostics["bc_potential_mae"] = error
            else:
                unavailable["bc_potential_mae"] = "nonfinite_dirichlet_pair"

    if not physics_enabled and not bool(bo_cfg.get("enabled", False)):
        unavailable["boundary_operator_proxy_loss"] = "boundary_operator_diagnostics_disabled"
    elif op_inputs is None:
        unavailable["boundary_operator_proxy_loss"] = "missing_boundary_operator_inputs"
    elif not np.any(active_band):
        unavailable["boundary_operator_proxy_loss"] = "empty_boundary_band"
    else:
        bo_target = boundary_operator_target(
            density=op_inputs["density"],
            te=op_inputs["temperature"],
            phi=op_inputs["potential"],
            mode=str(bo_cfg.get("mode", "proxy")),
            target_coeffs=bo_cfg.get("target_coeffs"),
            prior_coeffs=bo_cfg.get("prior_coeffs"),
            operator_handle=bo_cfg.get("operator_handle"),
            target_clamp=tuple(bo_cfg["target_clamp"]) if bo_cfg.get("target_clamp") is not None else None,
        )[0]
        residual = op_inputs["potential"][0].astype(np.float64) - bo_target
        active_residual = residual[active_band]
        if np.all(np.isfinite(active_residual)):
            loss = float(np.mean(active_residual**2))
            diagnostics["boundary_operator_proxy_loss"] = loss
            if include_maps:
                diagnostics_maps["boundary_operator_target"] = bo_target
                diagnostics_maps["boundary_operator_residual_map"] = np.where(active_band, residual, 0).astype(np.float32)
                diagnostics["boundary_operator_residual_map_l2"] = float(np.sqrt(loss))
        else:
            unavailable["boundary_operator_proxy_loss"] = "nonfinite_boundary_operator_pair"

    diagnostics["physics_diagnostics_available"] = any(
        key in diagnostics for key in ("potential_grid_laplacian_mae", "bc_potential_mae", "boundary_operator_proxy_loss")
    )
    if unavailable:
        diagnostics["diagnostic_unavailable_reasons"] = unavailable
    return diagnostics, diagnostics_maps


__all__ = ["collect_inference_diagnostics"]
