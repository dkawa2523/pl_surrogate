"""Isolated two-stage electromagnetic/plasma UNO for ICP v48.

The production UNO implementation is not modified.  This class keeps the
formal four plasma outputs and response-scale adapter, while the internal
backbone must pass through predicted complex Aphi and absorbed-power fields.
Those intermediate fields are supervised only through the training-only cache
in :mod:`batch_context` and are never inference inputs.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

import batch_context
from plasma_surrogate.models.operator_response import apply_operator_response_adapter
from plasma_surrogate.models.uno.simple_uno import (
    UNOBaseline as _FormalUNOBaseline,
    normalize_uno_cfg as _normalize_formal_uno_cfg,
)


def normalize_causal_uno_cfg(raw_cfg: dict[str, Any] | None) -> dict[str, Any]:
    raw = dict(raw_cfg or {})
    out = dict(_normalize_formal_uno_cfg(raw))
    out.update(
        {
            "experimental_variant": str(raw.get("experimental_variant", "E1_causal_em")),
            "em_aux_weight": float(raw.get("em_aux_weight", 0.15)),
            "absolute_cvar_weight": float(raw.get("absolute_cvar_weight", 0.0)),
            "absolute_cvar_fraction": float(raw.get("absolute_cvar_fraction", 0.20)),
            "inventory_modulation": bool(raw.get("inventory_modulation", False)),
        }
    )
    for name in ("em_aux_weight", "absolute_cvar_weight"):
        if not np.isfinite(out[name]) or out[name] < 0.0:
            raise ValueError(f"v48 {name} must be finite and >= 0")
    if not np.isfinite(out["absolute_cvar_fraction"]) or not 0.0 < out["absolute_cvar_fraction"] <= 1.0:
        raise ValueError("v48 absolute_cvar_fraction must be in (0,1]")
    return out


class CausalEMUNOBaseline(_FormalUNOBaseline):
    """Five-block UNO with a mandatory Aphi/Pabs spatial bottleneck."""

    def __init__(
        self,
        input_dim: int,
        grid_shape: tuple[int, int],
        out_channels: int = 4,
        output_keys: list[str] | None = None,
        seed: int = 0,
        with_rho_eff_head: bool = False,
        n_modes: int = 16,
        head_mlp: dict[str, object] | None = None,
        input_feature_channels: list[str] | None = None,
        uno_cfg: dict[str, Any] | None = None,
        backend: str = "torch",
        output_heads: dict[str, Any] | None = None,
        target_role_schema: dict[str, Any] | None = None,
        operator_response_cfg: dict[str, Any] | None = None,
    ) -> None:
        cfg = normalize_causal_uno_cfg(uno_cfg)
        if int(out_channels) != 4 or set(output_keys or []) != {"ne", "ni", "Te", "phi"}:
            raise ValueError("isolated v48 requires exactly ne, ni, Te, phi outputs")
        super().__init__(
            input_dim=input_dim,
            grid_shape=grid_shape,
            out_channels=out_channels,
            output_keys=output_keys,
            seed=seed,
            with_rho_eff_head=with_rho_eff_head,
            n_modes=n_modes,
            head_mlp=head_mlp,
            input_feature_channels=input_feature_channels,
            uno_cfg=cfg,
            backend=backend,
            output_heads=output_heads,
            target_role_schema=target_role_schema,
            operator_response_cfg=operator_response_cfg,
        )
        self.uno_cfg = cfg
        self.experimental_variant = str(cfg["experimental_variant"])
        self.fno_impl_version = "isolated_icp_causal_response_v48"

        torch = self.torch
        nn = torch.nn
        functional = torch.nn.functional
        width = int(cfg["width"])
        modes = int(self.n_modes)
        dropout = float(cfg["dropout"])
        labels = [f"condition_{idx}" for idx in range(int(self.input_dim))] + list(self.input_feature_channels)
        offset = int(self.input_dim)

        def indices(names: set[str]) -> list[int]:
            return [offset + i for i, name in enumerate(self.input_feature_channels) if name in names]

        cond_idx = list(range(int(self.input_dim)))
        static_idx = indices({"x", "y", "mask_plasma", "distance_signed", "distance_any"})
        geometry_idx = indices({"part_sdf_union", "part_source_mean"})
        vacuum_idx = indices({"vacuum_aphi_unit", "vacuum_br_unit", "vacuum_bz_unit", "vacuum_bmag_unit"})
        coil_idx = indices({f"sdf_coil_{slot:02d}" for slot in range(1, 7)})
        if len(cond_idx) != 2 or len(static_idx) != 5 or len(geometry_idx) != 2 or len(vacuum_idx) != 4 or len(coil_idx) != 6:
            raise ValueError(
                "isolated v48 input contract mismatch: "
                f"cond={len(cond_idx)}, static={len(static_idx)}, geometry={len(geometry_idx)}, "
                f"vacuum={len(vacuum_idx)}, coils={len(coil_idx)}, labels={labels}"
            )

        class _LowFreqMix2d(nn.Module):
            def __init__(self, channels: int) -> None:
                super().__init__()
                scale = 1.0 / max(channels, 1)
                self.channels = int(channels)
                self.weight_pos = nn.Parameter(scale * torch.randn(channels, channels, modes, modes, 2))
                self.weight_neg = nn.Parameter(scale * torch.randn(channels, channels, modes, modes, 2))

            @staticmethod
            def multiply(value, weight):
                return torch.einsum("bixy,ioxy->boxy", value, weight)

            def forward(self, value):
                batch, _, height, width_px = value.shape
                value_ft = torch.fft.rfft2(value, norm="ortho")
                out_ft = torch.zeros(
                    (batch, self.channels, height, width_px // 2 + 1),
                    dtype=torch.cfloat,
                    device=value.device,
                )
                mh = min(modes, height)
                mw = min(modes, width_px // 2 + 1)
                pos = torch.view_as_complex(self.weight_pos[:, :, :mh, :mw].contiguous())
                neg = torch.view_as_complex(self.weight_neg[:, :, :mh, :mw].contiguous())
                out_ft[:, :, :mh, :mw] = self.multiply(value_ft[:, :, :mh, :mw], pos)
                out_ft[:, :, -mh:, :mw] = self.multiply(value_ft[:, :, -mh:, :mw], neg)
                return torch.fft.irfft2(out_ft, s=(height, width_px), norm="ortho")

        class _UNOBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.global_mix = _LowFreqMix2d(width)
                self.local_mix = nn.Sequential(
                    nn.Conv2d(width, width, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(width, width, 3, padding=1),
                )
                self.skip = nn.Conv2d(width, width, 1)
                self.norm = nn.GroupNorm(1, width)
                self.drop = nn.Dropout(dropout)

            def forward(self, value):
                mixed = self.global_mix(value) + self.local_mix(value)
                return functional.gelu(self.drop(self.norm(mixed)) + self.skip(value))

        class _PerCoilEncoder(nn.Module):
            def __init__(self, channels: int = 16) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.Conv2d(1, channels, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(channels, channels, 3, padding=1),
                )

            def forward(self, value):
                batch, slots, height, width_px = value.shape
                encoded = self.net(value.reshape(batch * slots, 1, height, width_px))
                encoded = encoded.reshape(batch, slots, -1, height, width_px)
                active = (value.amin(dim=(-2, -1), keepdim=True) < 0.0).to(value.dtype)
                active5 = active.unsqueeze(2)
                count = active.sum(dim=1, keepdim=True).clamp_min(1.0)
                summed = (encoded * active5).sum(dim=1) / count.squeeze(1).unsqueeze(1).sqrt()
                maximum = encoded.masked_fill(active5 < 0.5, -1.0e4).max(dim=1).values
                return torch.cat((summed, maximum), dim=1)

        class _CausalBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.condition_lift = nn.Sequential(nn.Conv2d(2, 16, 1), nn.GELU())
                self.static_lift = nn.Sequential(nn.Conv2d(5, 16, 1), nn.GELU())
                self.geometry_lift = nn.Sequential(nn.Conv2d(2, 16, 1), nn.GELU())
                self.vacuum_lift = nn.Sequential(nn.Conv2d(4, 16, 1), nn.GELU())
                self.coil_encoder = _PerCoilEncoder(16)
                self.in_proj = nn.Conv2d(96, width, 1)
                self.carrier_blocks = nn.ModuleList([_UNOBlock() for _ in range(3)])
                self.aphi_skip = nn.Conv2d(4 + 2, 2, 1)
                self.aphi_head = nn.Sequential(nn.Conv2d(width, width // 2, 3, padding=1), nn.GELU(), nn.Conv2d(width // 2, 2, 1))
                self.pabs_head = nn.Sequential(
                    nn.Conv2d(width + 2 + 4, width // 2, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(width // 2, 1, 1),
                )
                self.plasma_in = nn.Conv2d(width + 4 + 2 + 1, width, 1)
                self.response_blocks = nn.ModuleList([_UNOBlock() for _ in range(2)])
                self.post = nn.Sequential(
                    nn.Conv2d(width, width, 1),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Conv2d(width, 4, 1),
                )
                self.inventory_modulation = bool(cfg["inventory_modulation"])
                self.inventory_head = (
                    nn.Sequential(nn.Linear(width + 2, width // 2), nn.GELU(), nn.Linear(width // 2, 1))
                    if self.inventory_modulation
                    else None
                )
                self.last_aux_pred = None

            @staticmethod
            def select(value, selected):
                return value[:, selected]

            def forward(self, value):
                cond = self.select(value, cond_idx)
                static = self.select(value, static_idx)
                geometry = self.select(value, geometry_idx)
                vacuum = self.select(value, vacuum_idx)
                coils = self.select(value, coil_idx)
                lifted = torch.cat(
                    (
                        self.condition_lift(cond),
                        self.static_lift(static),
                        self.geometry_lift(geometry),
                        self.vacuum_lift(vacuum),
                        self.coil_encoder(coils),
                    ),
                    dim=1,
                )
                carrier = self.in_proj(lifted)
                for block in self.carrier_blocks:
                    carrier = block(carrier)
                aphi = self.aphi_skip(torch.cat((vacuum, cond), dim=1)) + self.aphi_head(carrier)
                pabs = self.pabs_head(torch.cat((carrier, aphi, vacuum), dim=1))
                self.last_aux_pred = torch.cat((aphi, pabs), dim=1)
                plasma = self.plasma_in(torch.cat((carrier, vacuum, aphi, pabs), dim=1))
                for block in self.response_blocks:
                    plasma = block(plasma)
                raw = self.post(plasma)
                if self.inventory_head is not None:
                    pooled = torch.mean(plasma, dim=(2, 3))
                    cond_vector = cond[:, :, 0, 0]
                    correction = 0.25 * torch.tanh(self.inventory_head(torch.cat((pooled, cond_vector), dim=1)))
                    ne_index = list(output_keys).index("ne")
                    raw[:, ne_index : ne_index + 1] = raw[:, ne_index : ne_index + 1] + correction[:, :, None, None]
                return raw

        self.net = _CausalBackbone()
        apply_operator_response_adapter(self, operator_response_cfg)
        self.head_arch_version = "operator_response_scale_quasineutral_v1+causal_em_v48"
        self._v48_last_eval_prediction: np.ndarray | None = None

    def _backbone(self):
        return self.net.backbone if hasattr(self.net, "backbone") else self.net

    def forward_raw(
        self,
        cond: np.ndarray,
        training: bool = False,
        spatial_features: np.ndarray | None = None,
    ) -> np.ndarray:
        prediction = super().forward_raw(cond, training=training, spatial_features=spatial_features)
        self._v48_last_eval_prediction = None if training else np.asarray(prediction, dtype=np.float32)
        return prediction

    @staticmethod
    def _center_crop(value, target_shape: tuple[int, int]):
        dh = int(value.shape[-2]) - int(target_shape[0])
        dw = int(value.shape[-1]) - int(target_shape[1])
        if dh < 0 or dw < 0:
            raise ValueError(f"cannot crop {tuple(value.shape[-2:])} to {target_shape}")
        top, left = dh // 2, dw // 2
        return value[..., top : top + target_shape[0], left : left + target_shape[1]]

    def _auxiliary_tensor(self, target_raw: np.ndarray | None, supervised_mask: np.ndarray | None):
        if self._torch_last_out is None:
            return None, {}
        torch = self.torch
        total = None
        diagnostics: dict[str, float] = {}
        backbone = self._backbone()
        aux_pred = getattr(backbone, "last_aux_pred", None)
        em_weight = float(self.uno_cfg.get("em_aux_weight", 0.0))
        if em_weight > 0.0 and aux_pred is not None:
            aux_np = batch_context.current_auxiliary()
            aux_target = torch.as_tensor(aux_np, dtype=aux_pred.dtype, device=self.device)
            aux_pred_c = self._center_crop(aux_pred, tuple(aux_target.shape[-2:]))
            base = torch.nn.functional.smooth_l1_loss(aux_pred_c, aux_target, beta=0.30)
            dr = torch.nn.functional.smooth_l1_loss(
                aux_pred_c[..., 1:] - aux_pred_c[..., :-1],
                aux_target[..., 1:] - aux_target[..., :-1],
                beta=0.20,
            )
            dz = torch.nn.functional.smooth_l1_loss(
                aux_pred_c[..., 1:, :] - aux_pred_c[..., :-1, :],
                aux_target[..., 1:, :] - aux_target[..., :-1, :],
                beta=0.20,
            )
            em_loss = base + 0.10 * (dr + dz)
            weighted = em_weight * em_loss
            total = weighted
            diagnostics["loss_aux_em"] = float(weighted.detach().cpu())

        cvar_weight = float(self.uno_cfg.get("absolute_cvar_weight", 0.0))
        if cvar_weight > 0.0 and target_raw is not None:
            target = torch.as_tensor(np.asarray(target_raw, dtype=np.float32), device=self.device)
            prediction = self._torch_last_out[:, :4]
            mask = None
            if supervised_mask is not None:
                mask = torch.as_tensor(np.asarray(supervised_mask, dtype=np.float32), device=self.device)
                if mask.ndim == 3:
                    mask = mask[:, None]
            residual2 = torch.square(prediction - target[:, :4])
            target2 = torch.square(target[:, :4])
            if mask is not None:
                expanded = mask.expand_as(residual2)
                numerator = torch.sum(residual2 * expanded, dim=(1, 2, 3))
                denominator = torch.sum(target2 * expanded, dim=(1, 2, 3)).clamp_min(1.0e-8)
            else:
                numerator = torch.sum(residual2, dim=(1, 2, 3))
                denominator = torch.sum(target2, dim=(1, 2, 3)).clamp_min(1.0e-8)
            per_case = torch.sqrt(numerator / denominator + 1.0e-12)
            count = max(1, int(math.ceil(float(self.uno_cfg["absolute_cvar_fraction"]) * per_case.numel())))
            cvar = torch.topk(per_case, k=count, largest=True).values.mean()
            weighted = cvar_weight * cvar
            total = weighted if total is None else total + weighted
            diagnostics["loss_aux_absolute_cvar"] = float(weighted.detach().cpu())
        return total, diagnostics

    def backward_raw(
        self,
        grad_raw: np.ndarray,
        *,
        lr: float,
        weight_decay: float = 0.0,
        apply_step: bool = True,
        target_raw: np.ndarray | None = None,
        loss_cfg: dict[str, Any] | None = None,
        supervised_mask: np.ndarray | None = None,
    ) -> dict[str, float]:
        del loss_cfg, weight_decay
        if self._torch_last_out is None:
            raise RuntimeError("v48 backward called without a training forward")
        torch = self.torch
        params = [p for p in self.net.parameters() if p.requires_grad]
        hidden_w, out_w = self._torch_step_reference()
        with torch.no_grad():
            hidden_prev = hidden_w.detach().clone() if hidden_w is not None else None
            output_prev = out_w.detach().clone() if out_w is not None else None
        for parameter in params:
            if parameter.grad is not None:
                parameter.grad.zero_()
        aux, diagnostics = self._auxiliary_tensor(target_raw, supervised_mask)
        grad = torch.as_tensor(np.asarray(grad_raw, dtype=np.float32), device=self.device)
        self._torch_last_out.backward(grad, retain_graph=aux is not None)
        if aux is not None:
            aux.backward()
        step_hidden = 0.0
        step_output = 0.0
        if apply_step:
            with torch.no_grad():
                for parameter in params:
                    if parameter.grad is not None:
                        parameter -= float(lr) * parameter.grad
                hidden_cur, output_cur = self._torch_step_reference()
                if hidden_prev is not None and hidden_cur is not None:
                    step_hidden = float(torch.linalg.norm(hidden_cur - hidden_prev) / torch.linalg.norm(hidden_prev).clamp_min(1.0e-12))
                if output_prev is not None and output_cur is not None:
                    step_output = float(torch.linalg.norm(output_cur - output_prev) / torch.linalg.norm(output_prev).clamp_min(1.0e-12))
        diagnostics["loss_aux_total"] = float(aux.detach().cpu()) if aux is not None else 0.0
        diagnostics["step_rel_hidden_mean"] = step_hidden
        diagnostics["step_rel_output"] = step_output
        self._torch_last_in = None
        self._torch_last_out = None
        return diagnostics

    def evaluate_auxiliary_losses(
        self,
        cond: np.ndarray,
        target_raw: np.ndarray,
        *,
        spatial_features: np.ndarray | None = None,
        supervised_mask: np.ndarray | None = None,
        loss_cfg: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        del loss_cfg
        del cond, spatial_features
        if self._v48_last_eval_prediction is None:
            raise RuntimeError("v48 validation auxiliary loss requires the immediately preceding inference batch")
        torch = self.torch
        with torch.no_grad():
            cached = self._torch_last_out
            self._torch_last_out = torch.as_tensor(self._v48_last_eval_prediction, device=self.device)
            total, diagnostics = self._auxiliary_tensor(target_raw, supervised_mask)
            self._torch_last_out = cached
        diagnostics["loss_aux_total"] = float(total.detach().cpu()) if total is not None else 0.0
        return diagnostics
