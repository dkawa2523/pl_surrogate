"""Shared potential-field head for configured post-processing modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from plasma_surrogate.data.geometry_context import GeometryContext
from plasma_surrogate.core.physics_numeric import DEFAULT_EXTENSION_ITERS, harmonic_extension, laplacian2d

POTENTIAL_HEAD_KEY = "phi"


def _to_numpy_f32(x: Any) -> np.ndarray:
    v = x
    if hasattr(v, "detach"):
        v = v.detach()
    if hasattr(v, "cpu"):
        v = v.cpu()
    return np.asarray(v, dtype=np.float32)


def _expand_batch(arr: np.ndarray, bsz: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        a = a[None, ...]
    if a.shape[0] == 1 and bsz > 1:
        a = np.repeat(a, bsz, axis=0)
    return a.astype(np.float32)


def _jacobi_poisson(
    rho_eff: np.ndarray,
    eps: np.ndarray,
    bc_mask: np.ndarray,
    bc_value: np.ndarray,
    phi0: np.ndarray,
    mask_active: np.ndarray,
    n_iters: int,
) -> np.ndarray:
    """Differentiability is not required in this numpy path; deterministic solve is enough."""

    bsz, h, w = rho_eff.shape
    e = _expand_batch(eps, bsz)
    active = (mask_active > 0.5).astype(np.float32)
    phi = np.asarray(phi0, dtype=np.float32).copy()
    phi = active * ((1.0 - bc_mask) * phi + bc_mask * bc_value)

    # face-centered eps (harmonic-like arithmetic average for v1)
    ex_p = np.zeros_like(e)
    ex_m = np.zeros_like(e)
    ey_p = np.zeros_like(e)
    ey_m = np.zeros_like(e)
    ex_p[:, :, :-1] = 0.5 * (e[:, :, :-1] + e[:, :, 1:])
    ex_p[:, :, -1] = e[:, :, -1]
    ex_m[:, :, 1:] = 0.5 * (e[:, :, 1:] + e[:, :, :-1])
    ex_m[:, :, 0] = e[:, :, 0]
    ey_p[:, :-1, :] = 0.5 * (e[:, :-1, :] + e[:, 1:, :])
    ey_p[:, -1, :] = e[:, -1, :]
    ey_m[:, 1:, :] = 0.5 * (e[:, 1:, :] + e[:, :-1, :])
    ey_m[:, 0, :] = e[:, 0, :]
    denom = np.maximum(ex_p + ex_m + ey_p + ey_m, 1e-6)

    for _ in range(max(1, int(n_iters))):
        p = np.pad(phi, ((0, 0), (1, 1), (1, 1)), mode="edge")
        pxp = p[:, 1:-1, 2:]
        pxm = p[:, 1:-1, :-2]
        pyp = p[:, 2:, 1:-1]
        pym = p[:, :-2, 1:-1]
        num = ex_p * pxp + ex_m * pxm + ey_p * pyp + ey_m * pym + rho_eff
        nxt = num / denom
        phi = active * ((1.0 - bc_mask) * nxt + bc_mask * bc_value)
    return phi.astype(np.float32)


@dataclass
class PlasmaHead:
    mode: str = "direct"
    jacobi_iters: int = 3
    hard_bc_extension_iters: int = DEFAULT_EXTENSION_ITERS

    def apply(
        self,
        fields_phys: dict[str, np.ndarray],
        geom_ctx: GeometryContext,
        refine_iters: int = 0,
        deeponet_head: Any | None = None,
        cond_vec: np.ndarray | None = None,
        potential_key: str = POTENTIAL_HEAD_KEY,
        rho_eff_model: np.ndarray | None = None,
        inverse_potential: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Apply potential post-processing and return (fields, aux)."""

        out = {k: _to_numpy_f32(v).copy() for k, v in fields_phys.items()}
        potential_name = str(potential_key)
        if potential_name not in out:
            raise KeyError(f"potential_key={potential_name!r} is missing from fields_phys")
        phi_in = np.asarray(out[potential_name], dtype=np.float32)[:, 0]  # [B,H,W]
        bsz = phi_in.shape[0]

        active = _expand_batch(geom_ctx.mask_plasma, bsz)
        if self.mode == "hard_bc_embed":
            mask = geom_ctx.bc_dir_mask
            value = geom_ctx.bc_dir_value
            if mask is None or value is None:
                raise ValueError("hard_bc_embed requires geometry bc_dir_mask and bc_dir_value")
            if mask.shape != geom_ctx.mask_plasma.shape or value.shape != mask.shape:
                raise ValueError("hard_bc_embed requires Dirichlet data on the prediction grid")
            selected = mask > 0.5
            if not np.all(np.isfinite(mask)) or not np.any(selected) or np.any(selected & (geom_ctx.mask_plasma <= 0.5)):
                raise ValueError("hard_bc_embed requires a finite, nonempty Dirichlet mask inside the active region")
            if not np.all(np.isfinite(value[selected])):
                raise ValueError("hard_bc_embed requires finite Dirichlet values on the selected points")
        bc_mask = _expand_batch(
            np.zeros_like(geom_ctx.mask_plasma, dtype=np.float32) if geom_ctx.bc_dir_mask is None else geom_ctx.bc_dir_mask,
            bsz,
        )
        bc_val = _expand_batch(
            np.zeros_like(geom_ctx.mask_plasma, dtype=np.float32) if geom_ctx.bc_dir_value is None else geom_ctx.bc_dir_value,
            bsz,
        )
        eps = _expand_batch(geom_ctx.eps, bsz)
        # The geometry cache stores the hard (binary) extension at the default iteration count.
        cached = geom_ctx.regions.get("phi_bc_ext")
        if self.mode == "hard_bc_embed":
            bc_mask = (bc_mask > 0.5).astype(np.float32)
        elif cached is not None and np.any((bc_mask != 0) & (bc_mask != 1)):
            cached = None
        if cached is not None and self.hard_bc_extension_iters == DEFAULT_EXTENSION_ITERS:
            phi_bc_ext = _expand_batch(cached, bsz)
        else:
            phi_bc_ext = harmonic_extension(bc_mask, bc_val, active > 0.5, self.hard_bc_extension_iters)
        aux: dict[str, np.ndarray] = {"phi_bc_ext": phi_bc_ext}

        if self.mode == "direct":
            phi = phi_in
        elif self.mode == "hard_bc_embed":
            dist0 = _expand_batch(geom_ctx.dist0, bsz)
            phi = phi_bc_ext + dist0 * phi_in
            phi = np.where(bc_mask > 0.5, bc_val, active * phi)
        elif self.mode == "poisson_hybrid":
            grid_source = -laplacian2d(phi_in)
            aux["rho_grid_proxy"] = grid_source[:, None]
            phi = _jacobi_poisson(
                rho_eff=grid_source,
                eps=eps,
                bc_mask=bc_mask,
                bc_value=bc_val,
                phi0=phi_bc_ext,
                mask_active=active,
                n_iters=self.jacobi_iters + max(0, int(refine_iters)),
            )
        elif self.mode == "deeponet_poisson":
            if deeponet_head is None:
                raise NotImplementedError("deeponet_poisson head requires deeponet_head")
            if cond_vec is None:
                raise ValueError("deeponet_poisson requires cond_vec for deeponet_head prediction")
            cond_arr = np.asarray(cond_vec, dtype=np.float32)
            if cond_arr.ndim == 1:
                cond_arr = cond_arr[None, :]

            phi0: np.ndarray
            if hasattr(deeponet_head, "predict_phi"):
                rho_eff_in = rho_eff_model
                if rho_eff_in is None:
                    rho_eff_in = -laplacian2d(phi_in)[:, None]
                phi_pred = deeponet_head.predict_phi(
                    rho_eff=rho_eff_in,
                    cond_vec=cond_arr,
                    geom_ctx=geom_ctx,
                    refine_iters=0,
                )
                phi0 = _to_numpy_f32(phi_pred)
                if phi0.ndim == 4:
                    phi0 = phi0[:, 0]
                elif phi0.ndim != 3:
                    raise ValueError(f"deeponet_head.predict_phi returned invalid shape: {phi0.shape}")
            else:
                if not hasattr(deeponet_head, "predict_fields"):
                    raise TypeError("deeponet_head must implement predict_phi(...) or predict_fields(cond)")
                pred = deeponet_head.predict_fields(cond_arr)
                if not isinstance(pred, dict) or potential_name not in pred:
                    raise ValueError(
                        f"deeponet_head.predict_fields must return dict containing potential_key={potential_name!r}"
                    )
                phi0 = np.asarray(pred[potential_name], dtype=np.float32)
                if phi0.ndim == 4:
                    phi0 = phi0[:, 0]
                elif phi0.ndim == 2:
                    phi0 = phi0[None, ...]
                elif phi0.ndim != 3:
                    raise ValueError(f"deeponet_head potential field has invalid shape: {phi0.shape}")

            if inverse_potential is not None:
                phi0 = _to_numpy_f32(inverse_potential(phi0))
            if phi0.shape[0] == 1 and bsz > 1:
                phi0 = np.repeat(phi0, bsz, axis=0)
            if phi0.shape != phi_in.shape:
                raise ValueError(
                    f"deeponet_head potential field shape mismatch: expected {phi_in.shape}, got {phi0.shape}"
                )

            grid_source = -laplacian2d(phi0)
            aux["rho_grid_proxy"] = grid_source[:, None]
            phi = _jacobi_poisson(
                rho_eff=grid_source,
                eps=eps,
                bc_mask=bc_mask,
                bc_value=bc_val,
                phi0=phi0,
                mask_active=active,
                n_iters=self.jacobi_iters + max(0, int(refine_iters)),
            )
        else:
            raise ValueError(f"Unsupported potential post-processing mode: {self.mode}")

        out[potential_name] = phi[:, None].astype(np.float32)
        return out, aux
