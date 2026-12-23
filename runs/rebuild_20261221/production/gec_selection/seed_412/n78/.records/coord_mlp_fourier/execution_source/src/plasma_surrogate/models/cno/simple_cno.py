"""Minimal CNO-lite torch grid model."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.models._config import checked_config

from plasma_surrogate.models._torch_grid_base import _TorchGridFieldBaseline
from plasma_surrogate.models.heads.role_grouped import (
    build_role_grouped_conv2d_head,
    is_grouped_output_head_mode,
)
from plasma_surrogate.models.operator_response import apply_operator_response_adapter


def normalize_cno_cfg(raw_cfg: dict[str, Any] | None) -> dict[str, Any]:
    cfg = checked_config(raw_cfg, path="models.cno.model_cfg.cno_cfg", allowed={
        "width", "n_layers", "dropout", "kernel_size", "dilation_cycle", "multiresolution",
    })
    width = int(cfg.get("width", 64))
    n_layers = int(cfg.get("n_layers", 4))
    dropout = float(cfg.get("dropout", 0.0))
    kernel_size = int(cfg.get("kernel_size", 3))
    dilation_cycle = [int(v) for v in list(cfg.get("dilation_cycle", [1]))]
    multiresolution = bool(cfg.get("multiresolution", False))
    if width < 1:
        raise ValueError("models.cno.model_cfg.cno_cfg.width must be >= 1")
    if n_layers < 1:
        raise ValueError("models.cno.model_cfg.cno_cfg.n_layers must be >= 1")
    if not np.isfinite(dropout) or dropout < 0.0 or dropout >= 1.0:
        raise ValueError("models.cno.model_cfg.cno_cfg.dropout must be finite and in [0, 1)")
    if kernel_size < 1:
        raise ValueError("models.cno.model_cfg.cno_cfg.kernel_size must be >= 1")
    if kernel_size % 2 == 0:
        raise ValueError("models.cno.model_cfg.cno_cfg.kernel_size must be odd")
    if not dilation_cycle or any(v < 1 for v in dilation_cycle):
        raise ValueError("models.cno.model_cfg.cno_cfg.dilation_cycle must contain positive integers")
    return {
        "width": int(width),
        "n_layers": int(n_layers),
        "dropout": float(dropout),
        "kernel_size": int(kernel_size),
        "dilation_cycle": dilation_cycle,
        "multiresolution": multiresolution,
    }


class CNOBaseline(_TorchGridFieldBaseline):
    """CNO-lite baseline with local convolutional mixing."""

    model_type = "cno"

    def __init__(
        self,
        input_dim: int,
        grid_shape: tuple[int, int],
        out_channels: int = 3,
        output_keys: list[str] | None = None,
        seed: int = 0,
        with_rho_eff_head: bool = False,
        input_feature_channels: list[str] | None = None,
        cno_cfg: dict[str, Any] | None = None,
        backend: str = "torch",
        output_heads: dict[str, Any] | None = None,
        target_role_schema: dict[str, Any] | None = None,
        operator_response_cfg: dict[str, Any] | None = None,
    ):
        super().__init__(
            input_dim=input_dim,
            grid_shape=grid_shape,
            out_channels=out_channels,
            output_keys=output_keys,
            seed=seed,
            with_rho_eff_head=with_rho_eff_head,
            input_feature_channels=input_feature_channels,
            backend=backend,
            cfg_prefix="models.cno",
            default_output_keys=[],
            impl_version="cno_lite_v1",
            output_heads=output_heads,
            target_role_schema=target_role_schema,
        )
        self.cno_cfg = normalize_cno_cfg(cno_cfg)
        width = int(self.cno_cfg["width"])
        n_layers = int(self.cno_cfg["n_layers"])
        dropout = float(self.cno_cfg["dropout"])
        kernel_size = int(self.cno_cfg["kernel_size"])
        dilation_cycle = list(self.cno_cfg["dilation_cycle"])
        multiresolution = bool(self.cno_cfg["multiresolution"])

        torch = self.torch
        nn = torch.nn
        output_head_group_options = dict(getattr(self, "output_head_group_options", {}) or {})

        class _CNOBlock(nn.Module):
            def __init__(self, width: int, kernel_size: int, dilation: int, dropout: float, multiresolution: bool) -> None:
                super().__init__()
                padding = int((kernel_size // 2) * dilation)
                self.conv1 = nn.Conv2d(width, width, kernel_size=kernel_size, padding=padding, dilation=dilation)
                self.conv2 = nn.Conv2d(width, width, kernel_size=kernel_size, padding=padding, dilation=dilation)
                self.skip = nn.Conv2d(width, width, kernel_size=1)
                self.multiresolution = bool(multiresolution)
                self.coarse = nn.Conv2d(width, width, kernel_size=3, padding=1) if self.multiresolution else None
                self.norm = nn.GroupNorm(num_groups=1, num_channels=width)
                self.drop = nn.Dropout(float(max(dropout, 0.0)))

            def forward(self, x):
                y = torch.nn.functional.gelu(self.conv1(x))
                y = self.conv2(y)
                if self.coarse is not None and min(x.shape[-2:]) >= 2:
                    coarse = torch.nn.functional.avg_pool2d(x, kernel_size=2, stride=2)
                    coarse = self.coarse(coarse)
                    y = y + torch.nn.functional.interpolate(coarse, size=x.shape[-2:], mode="bilinear", align_corners=False)
                y = self.norm(y)
                y = self.drop(y)
                return torch.nn.functional.gelu(y + self.skip(x))

        class _CNONet(nn.Module):
            def __init__(
                self,
                in_channels: int,
                out_channels: int,
                width: int,
                n_layers: int,
                kernel_size: int,
                dilation_cycle: list[int],
                multiresolution: bool,
                dropout: float,
                head_mode: str,
                output_keys: list[str],
                target_groups: dict[str, Any],
                with_rho_eff_head: bool,
            ):
                super().__init__()
                self.in_proj = nn.Conv2d(in_channels, width, kernel_size=1)
                self.blocks = nn.ModuleList(
                    [
                        _CNOBlock(
                            width=width,
                            kernel_size=kernel_size,
                            dilation=int(dilation_cycle[index % len(dilation_cycle)]),
                            dropout=dropout,
                            multiresolution=multiresolution,
                        )
                        for index in range(max(int(n_layers), 1))
                    ]
                )
                if is_grouped_output_head_mode(head_mode):
                    self.post = nn.Sequential(
                        nn.Conv2d(width, width, kernel_size=1),
                        nn.GELU(),
                        nn.Dropout(float(max(dropout, 0.0))),
                    )
                    self.head = build_role_grouped_conv2d_head(
                        torch=torch,
                        in_channels=width,
                        output_keys=output_keys,
                        target_groups=target_groups,
                        group_options=output_head_group_options,
                        with_rho_eff_head=with_rho_eff_head,
                    )
                else:
                    self.post = nn.Sequential(
                        nn.Conv2d(width, width, kernel_size=1),
                        nn.GELU(),
                        nn.Dropout(float(max(dropout, 0.0))),
                        nn.Conv2d(width, out_channels, kernel_size=1),
                    )
                    self.head = None

            def forward(self, x):
                h = self.in_proj(x)
                for block in self.blocks:
                    h = block(h)
                h = self.post(h)
                if self.head is not None:
                    return self.head(h)
                return h

        self.net = _CNONet(
            in_channels=int(self.feature_dim),
            out_channels=int(self.raw_out_channels),
            width=width,
            n_layers=n_layers,
            kernel_size=kernel_size,
            dilation_cycle=dilation_cycle,
            multiresolution=multiresolution,
            dropout=dropout,
            head_mode=str(self.output_heads_mode),
            output_keys=list(self.output_keys),
            target_groups=dict(self.target_groups),
            with_rho_eff_head=bool(self.with_rho_eff_head),
        ).to(self.device)
        self._torch_kernel_size = int(kernel_size)
        apply_operator_response_adapter(self, operator_response_cfg)
