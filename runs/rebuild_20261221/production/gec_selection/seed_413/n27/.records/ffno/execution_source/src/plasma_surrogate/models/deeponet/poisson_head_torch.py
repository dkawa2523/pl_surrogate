"""DeepONet Poisson head for rho_eff -> phi prediction."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.core.torch_backend import require_torch
from plasma_surrogate.models._torch_spatial_common import TorchModule

POISSON_POTENTIAL_OUTPUT_KEY = "phi"
POISSON_SENSOR_FEATURE_NAMES = ("rho_eff",)


class DeepONetPoissonHeadTorch(TorchModule):
    def __init__(self, deeponet_poisson: Any, *, freeze: bool = True) -> None:
        super().__init__()
        self._torch = require_torch()
        self.net = deeponet_poisson
        self._validate_operator_contract()
        self.freeze = bool(freeze)
        if self.freeze:
            for p in self.net.parameters():
                p.requires_grad_(False)

    def _validate_operator_contract(self) -> None:
        """Fail early unless the wrapped operator represents rho_eff -> phi."""

        sensor_names = tuple(str(v) for v in getattr(self.net, "sensor_feature_names", ()))
        sensor_dim = getattr(self.net, "sensor_feature_dim", None)
        if sensor_names != POISSON_SENSOR_FEATURE_NAMES or int(sensor_dim or 0) != 1:
            raise ValueError(
                "DeepONet Poisson head requires exactly one sensor feature named "
                f"'rho_eff'; got names={list(sensor_names)}, dim={sensor_dim}"
            )
        query_names = tuple(str(v) for v in getattr(self.net, "query_feature_names", ()))
        if query_names:
            raise ValueError(
                "DeepONet Poisson head query features must be empty because its trunk "
                f"is coordinate-only; got={list(query_names)}"
            )
        output_keys = tuple(str(v) for v in getattr(self.net, "output_keys", ()))
        if output_keys != (POISSON_POTENTIAL_OUTPUT_KEY,):
            raise ValueError(
                "DeepONet Poisson head requires output_keys=['phi']; "
                f"got={list(output_keys)}"
            )
        if str(getattr(self.net, "branch_mode", "")).strip().lower() == "cond_only":
            raise ValueError(
                "DeepONet Poisson head branch_mode must consume rho_eff sensors; "
                "branch_mode='cond_only' is not valid"
            )

    @property
    def device(self):
        return self.net.device

    def to_meta(self) -> dict[str, Any]:
        return {**self.net.to_meta(), "freeze": self.freeze}

    def _jacobi_refine(self, phi, rho_eff, mask_active, bc_mask, bc_val, iters: int):
        torch = self._torch
        if int(iters) <= 0:
            return phi
        out = phi
        for _ in range(int(iters)):
            p = torch.nn.functional.pad(out, (1, 1, 1, 1), mode="replicate")
            up = p[:, :, :-2, 1:-1]
            dn = p[:, :, 2:, 1:-1]
            lf = p[:, :, 1:-1, :-2]
            rg = p[:, :, 1:-1, 2:]
            nxt = 0.25 * (up + dn + lf + rg + rho_eff)
            out = mask_active * ((1.0 - bc_mask) * nxt + bc_mask * bc_val)
        return out

    def predict_phi(
        self,
        rho_eff: Any,
        cond_vec: Any,
        geom_ctx: Any,
        refine_iters: int = 0,
    ):
        torch = self._torch
        rho = torch.as_tensor(rho_eff, dtype=torch.float32, device=self.device)
        if rho.ndim == 3:
            rho = rho[:, None, ...]
        if rho.ndim != 4 or int(rho.shape[1]) != 1:
            raise ValueError(
                "rho_eff must have shape [B,1,H,W] or [B,H,W]; "
                f"got={tuple(int(v) for v in rho.shape)}"
            )
        cond_t = torch.as_tensor(cond_vec, dtype=torch.float32, device=self.device)
        if cond_t.ndim == 1:
            cond_t = cond_t[None, :]
        if rho.shape[0] == 1 and cond_t.shape[0] > 1:
            rho = rho.expand(cond_t.shape[0], -1, -1, -1)
        bsz, _, h, w = rho.shape
        if (h, w) != self.net.grid_shape:
            raise ValueError(f"grid_shape mismatch: expected={self.net.grid_shape}, actual={(h, w)}")

        coord_flat = torch.as_tensor(
            np.asarray(geom_ctx.coord_grid, dtype=np.float32).reshape(2, -1).T,
            dtype=torch.float32,
            device=self.device,
        )
        rho_flat = rho.reshape(bsz, 1, -1).permute(0, 2, 1)

        s_idx = torch.as_tensor(self.net.sensor_indices, dtype=torch.int64, device=self.device)
        q_idx = torch.as_tensor(self.net.query_indices, dtype=torch.int64, device=self.device)
        x_s = coord_flat[s_idx][None, ...].expand(bsz, -1, -1)
        v_s = rho_flat[:, s_idx, :]
        x_q = coord_flat[q_idx][None, ...].expand(bsz, -1, -1)
        query_features = torch.empty(
            (bsz, int(x_q.shape[1]), 0),
            dtype=x_q.dtype,
            device=self.device,
        )
        pred = self.net(
            sensors={"x": x_s, "v": v_s},
            query={"x": x_q, "f": query_features},
            cond=cond_t,
        )
        phi_q = pred[POISSON_POTENTIAL_OUTPUT_KEY]

        phi_full = torch.zeros((bsz, h * w, 1), dtype=torch.float32, device=self.device)
        phi_full[:, q_idx, :] = phi_q
        phi = phi_full.permute(0, 2, 1).reshape(bsz, 1, h, w)

        active = torch.as_tensor(
            np.asarray(geom_ctx.mask_plasma, dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )[None, None, ...]
        bc_mask_np = np.zeros_like(np.asarray(geom_ctx.mask_plasma, dtype=np.float32))
        bc_val_np = np.zeros_like(np.asarray(geom_ctx.mask_plasma, dtype=np.float32))
        if geom_ctx.bc_dir_mask is not None:
            bc_mask_np = np.asarray(geom_ctx.bc_dir_mask, dtype=np.float32)
        if geom_ctx.bc_dir_value is not None:
            bc_val_np = np.asarray(geom_ctx.bc_dir_value, dtype=np.float32)
        bc_mask = torch.as_tensor(bc_mask_np, dtype=torch.float32, device=self.device)[None, None, ...]
        bc_val = torch.as_tensor(bc_val_np, dtype=torch.float32, device=self.device)[None, None, ...]
        phi = active * ((1.0 - bc_mask) * phi + bc_mask * bc_val)
        phi = self._jacobi_refine(
            phi=phi,
            rho_eff=rho,
            mask_active=active,
            bc_mask=bc_mask,
            bc_val=bc_val,
            iters=int(refine_iters),
        )
        return phi
