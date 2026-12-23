"""Torch trainer for DeepONet PDE coupled workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from plasma_surrogate.core.artifact_store import ArtifactStore
from plasma_surrogate.core.physics_contract import resolve_epoch_scaled_physics
from plasma_surrogate.core.target_roles import resolve_physics_symbol_keys
from plasma_surrogate.core.torch_backend import require_torch
from plasma_surrogate.preprocessing.spatial_features import materialize_case_spatial_batch
from plasma_surrogate.train.artifact_writers import (
    save_physics_terms,
    save_resolved_physics,
    save_torch_optimization_diagnostics,
)
from plasma_surrogate.train.loss_composer import compose_supervised_torch, compose_torch
from plasma_surrogate.train.selection import ValidationSelection
from plasma_surrogate.train.spatial_supervision import (
    materialize_supervised_geometry,
    objective_boundary_distance_channels,
)
from plasma_surrogate.train.trainer import TrainOutput, resolve_adamw_config, set_optimizer_epoch_lr


class TorchTrainer:
    def __init__(self, output_dir: str | Path):
        self.store = ArtifactStore(output_dir)

    @staticmethod
    def _set_requires_grad(module: Any | None, flag: bool) -> None:
        if module is None:
            return
        module.freeze = not flag
        for p in module.parameters():
            p.requires_grad_(bool(flag))

    @staticmethod
    def _build_deeponet_param_groups(named_params, *, base_weight_decay: float) -> list[dict[str, Any]]:
        decay: list[Any] = []
        no_decay: list[Any] = []
        for name, param in named_params:
            lname = str(name).lower()
            is_no_decay = (
                lname.endswith(".bias")
                or lname.endswith("out_bias")
                or "norm" in lname
                or lname.endswith("residual_scale")
            )
            if is_no_decay:
                no_decay.append(param)
            else:
                decay.append(param)
        groups: list[dict[str, Any]] = []
        if decay:
            groups.append({"params": decay, "weight_decay": float(base_weight_decay)})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
        return groups

    @staticmethod
    def _iter_case_batches(
        n_cases: int,
        *,
        batch_size_cases: int,
        shuffle: bool,
        seed: int,
        epoch: int,
    ) -> list[np.ndarray]:
        n = int(max(int(n_cases), 0))
        if n == 0:
            return []
        bs = int(max(int(batch_size_cases), 0))
        if bs <= 0 or bs >= n:
            return [np.arange(n, dtype=np.int64)]
        idx = np.arange(n, dtype=np.int64)
        if bool(shuffle):
            rng = np.random.default_rng(int(seed) + int(epoch))
            rng.shuffle(idx)
        return [idx[start : start + bs] for start in range(0, n, bs)]

    def run_deeponet(
        self,
        model: Any,
        cond_train: np.ndarray,
        y_train: np.ndarray,
        cond_val: np.ndarray,
        y_val: np.ndarray,
        geom_ctx: Any,
        y_vars: list[str],
        stages: list[dict[str, Any]] | None = None,
        physics_cfg: dict[str, Any] | None = None,
        supervised_targets: dict[str, Any] | None = None,
        loss_cfg: dict[str, Any] | None = None,
        curriculum_cfg: dict[str, Any] | None = None,
        supervised_mask: Any | None = None,
        supervised_distance: Any | None = None,
        optimizer_contract: dict[str, Any] | None = None,
        selection_cfg: dict[str, Any] | None = None,
        batch_size_cases: int = 0,
        shuffle_cases: bool = True,
        seed: int = 0,
        spatial_train: Any | None = None,
        spatial_val: Any | None = None,
        supervision_train: Any | None = None,
        supervision_val: Any | None = None,
    ) -> TrainOutput:
        stages_cfg = list(stages or [{"name": "stage1", "epochs": 10, "lr": 1e-3, "freeze_poisson_head": True, "freeze_boundary_operator": True}])
        total_epochs = sum(max(int(stage.get("epochs", 0)), 0) for stage in stages_cfg)
        if total_epochs < 1:
            raise ValueError("models.deeponet_plasma.epochs and stage overrides must resolve to at least one epoch")
        torch = require_torch()
        device = getattr(model, "device", torch.device("cuda" if bool(torch.cuda.is_available()) else "cpu"))
        if hasattr(model, "to"):
            model.to(device)
        poisson_head = getattr(model, "poisson_head", None)
        physics_cfg = dict(physics_cfg or {})
        if poisson_head is not None:
            # The coupled head uses its own weighted residual with the predicted source.
            physics_cfg.pop("poisson_mask", None)
        save_resolved_physics(
            store=self.store,
            physics_cfg=physics_cfg,
            boundary_operator_default_mode="operator_prior",
        )
        resolved_terms = list((physics_cfg or {}).get("resolved_terms", []))
        c_tr = torch.as_tensor(cond_train, dtype=torch.float32, device=device)
        y_tr = torch.as_tensor(y_train, dtype=torch.float32, device=device)
        c_va = torch.as_tensor(cond_val, dtype=torch.float32, device=device)
        y_va = torch.as_tensor(y_val, dtype=torch.float32, device=device)

        history: list[dict[str, float]] = []
        diagnostics_rows: list[dict[str, float]] = []
        epoch_offset = 0
        boundary_operator = getattr(model, "boundary_operator", None)
        stage_audit: list[dict[str, Any]] = []
        potential_key: str | None = None
        if poisson_head is not None:
            physics_base_cfg = dict(physics_cfg or {})
            potential_key = resolve_physics_symbol_keys(
                [str(v) for v in y_vars],
                symbols=dict(physics_base_cfg.get("symbols", {}) or {}),
                target_role_schema=dict(physics_base_cfg.get("target_role_schema", {}) or {}),
                required=("potential",),
                context="deeponet poisson head",
            )["potential"]

        opt_contract = dict(optimizer_contract or {})
        selection = ValidationSelection(
            model, y_vars, selection_cfg, cfg_prefix="models.deeponet_plasma",
            loss_cfg=loss_cfg, physics_cfg=physics_cfg,
        )
        grad_clip_cfg = dict(opt_contract.get("grad_clip", {}))
        diag_cfg = dict(opt_contract.get("diagnostics", {}))
        alert_cfg = dict(diag_cfg.get("alert", {}))
        alert_enabled = bool(alert_cfg.get("enabled", False))
        min_effective_clip_ratio = float(alert_cfg.get("min_effective_clip_ratio", 0.99))
        clip_effective_direction = str(alert_cfg.get("clip_effective_direction", "lt")).strip().lower()
        if clip_effective_direction not in {"lt", "gt"}:
            raise ValueError(
                "train.optimizer_contract.diagnostics.alert.clip_effective_direction must be one of: lt, gt"
            )
        min_grad_l2_total = float(alert_cfg.get("min_grad_l2_total", 1.0e-5))
        val_case_indices = np.arange(int(c_va.shape[0]), dtype=np.int64)
        val_selection_geometry = materialize_supervised_geometry(
            spatial_val if supervision_val is None else supervision_val,
            val_case_indices,
            mask=supervised_mask,
            distance_any=supervised_distance,
            boundary_distance_channels=objective_boundary_distance_channels(
                loss_cfg=loss_cfg,
                selection_cfg=selection_cfg,
            ),
        )

        for stage in stages_cfg:
            n_epochs = int(stage.get("epochs", 0))
            if n_epochs <= 0:
                continue
            lr = float(stage.get("lr", 1e-3))
            freeze_head = bool(stage.get("freeze_poisson_head", True))
            freeze_bo = bool(stage.get("freeze_boundary_operator", True))
            self._set_requires_grad(poisson_head, not freeze_head)
            self._set_requires_grad(boundary_operator, not freeze_bo)
            named_params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
            if not named_params:
                raise RuntimeError("No trainable parameters in deeponet_plasma stage")
            trainable = [
                {"name": name, "shape": list(param.shape), "n_params": param.numel()}
                for name, param in named_params
            ]
            params = [param for _, param in named_params]
            stage_name = str(stage.get("name", f"stage_{len(stage_audit)+1}"))
            stage_info = {
                "stage_name": stage_name,
                "epochs": n_epochs,
                "lr": lr,
                "freeze_poisson_head": freeze_head,
                "freeze_boundary_operator": freeze_bo,
                "trainable_params": trainable,
                "n_trainable_params": int(sum(int(p["n_params"]) for p in trainable)),
            }
            stage_audit.append(stage_info)
            self.store.save_json(f"trainable_params_{stage_name}.json", stage_info)
            deeponet_opt_cfg = resolve_adamw_config(
                dict(opt_contract.get("deeponet_optimizer", {})),
                default_lr=lr, path="models.deeponet_plasma.optimizer",
            )
            param_groups = self._build_deeponet_param_groups(
                named_params,
                base_weight_decay=float(deeponet_opt_cfg["weight_decay"]),
            )
            optim = torch.optim.AdamW(
                param_groups,
                lr=float(deeponet_opt_cfg["lr"]),
                betas=tuple(deeponet_opt_cfg["betas"]),
                eps=float(deeponet_opt_cfg["eps"]),
            )

            for e in range(n_epochs):
                epoch_abs = epoch_offset + e
                lr_now = set_optimizer_epoch_lr(
                    optim,
                    base_lr=float(deeponet_opt_cfg["lr"]),
                    epoch=int(epoch_abs),
                    epochs=max(int(total_epochs), 1),
                    schedule=str(deeponet_opt_cfg.get("schedule", "none")),
                    warmup_epochs=int(deeponet_opt_cfg.get("warmup_epochs", 0)),
                )
                epoch_physics_cfg = resolve_epoch_scaled_physics(
                    physics_cfg,
                    epoch=epoch_abs,
                    curriculum_cfg=curriculum_cfg,
                )
                resolved_terms = list(epoch_physics_cfg.get("resolved_terms", []))
                model.train()
                train_batches = self._iter_case_batches(
                    int(c_tr.shape[0]),
                    batch_size_cases=int(batch_size_cases),
                    shuffle=bool(shuffle_cases),
                    seed=int(seed),
                    epoch=int(epoch_abs),
                )
                train_loss_num = 0.0
                train_data_num = 0.0
                train_phys_num = 0.0
                terms_acc = {"poisson": 0.0, "boundary": 0.0, "boundary_operator": 0.0, "rho": 0.0}
                group_loss_acc: dict[str, float] = {}
                grad_l2_by_var = {str(name): 0.0 for name in y_vars}
                grad_norm_pre = 0.0
                grad_norm_post = 0.0
                for batch_idx in train_batches:
                    c_tr_b = c_tr[batch_idx]
                    y_tr_b = y_tr[batch_idx]
                    spatial_tr_b = materialize_case_spatial_batch(spatial_train, batch_idx)
                    supervision_tr_b = materialize_supervised_geometry(
                        spatial_train if supervision_train is None else supervision_train,
                        batch_idx,
                        mask=supervised_mask,
                        distance_any=supervised_distance,
                        boundary_distance_channels=objective_boundary_distance_channels(loss_cfg=loss_cfg),
                    )
                    pred = model.predict_fields_torch(
                        c_tr_b,
                        geom_ctx=geom_ctx,
                        spatial_features=spatial_tr_b,
                    )
                    if poisson_head is not None and "rho_eff" in pred:
                        pred[str(potential_key)] = poisson_head.predict_phi(
                            pred["rho_eff"],
                            c_tr_b,
                            geom_ctx=geom_ctx,
                            refine_iters=int(stage.get("refine_iters", 0)),
                        )
                    data_loss, data_parts = compose_supervised_torch(
                        pred_fields=pred,
                        target_fields=y_tr_b,
                        y_order=y_vars,
                        loss_cfg=loss_cfg,
                        mask=supervision_tr_b["mask"],
                        distance_any=supervision_tr_b["distance_any"],
                    )
                    phys_loss, terms = compose_torch(
                        pred_fields=pred,
                        cond_vec=c_tr_b,
                        geom_ctx=geom_ctx,
                        physics_cfg=epoch_physics_cfg,
                        boundary_operator_model=boundary_operator,
                        supervised_targets=supervised_targets,
                        resolved_terms=resolved_terms,
                    )
                    total = data_loss + phys_loss
                    optim.zero_grad()
                    total.backward()
                    bsz_case = int(c_tr_b.shape[0])
                    train_loss_num += float(total.detach().cpu().item()) * float(bsz_case)
                    train_data_num += float(data_loss.detach().cpu().item()) * float(bsz_case)
                    train_phys_num += float(phys_loss.detach().cpu().item()) * float(bsz_case)
                    for key, value in data_parts.items():
                        if str(key).startswith("loss_supervised_"):
                            group_loss_acc[str(key)] = group_loss_acc.get(str(key), 0.0) + float(value) * float(bsz_case)
                    for key in terms_acc:
                        terms_acc[key] += float(terms.get(key, 0.0)) * float(bsz_case)
                    out_bias = getattr(model, "out_bias", None)
                    if out_bias is not None and getattr(out_bias, "grad", None) is not None:
                        g = np.asarray(out_bias.grad.detach().cpu().numpy(), dtype=np.float32).reshape(-1)
                        for idx, name in enumerate(y_vars):
                            if idx < g.shape[0]:
                                grad_l2_by_var[str(name)] = float(abs(float(g[idx])))
                    grad_norm_pre = float(
                        np.sqrt(
                            sum(
                                float((p.grad.detach() ** 2).sum().cpu().item())
                                for p in params
                                if getattr(p, "grad", None) is not None
                            )
                        )
                    )
                    clip_mode = str(grad_clip_cfg.get("mode", "off")).strip().lower()
                    clip_norm = float(grad_clip_cfg.get("norm", 0.0))
                    if clip_mode != "off" and clip_norm > 0.0:
                        scale = 1.0
                        if bool(grad_clip_cfg.get("adaptive_by_dim", False)):
                            n_dim = float(
                                sum(float(np.prod(tuple(p.shape))) for p in params if getattr(p, "grad", None) is not None)
                            )
                            scale = float(np.sqrt(max(n_dim, 1.0)))
                        torch.nn.utils.clip_grad_norm_(params, max_norm=float(clip_norm) * scale)
                    grad_norm_post = float(
                        np.sqrt(
                            sum(
                                float((p.grad.detach() ** 2).sum().cpu().item())
                                for p in params
                                if getattr(p, "grad", None) is not None
                            )
                        )
                    )
                    optim.step()
                denom_tr = float(max(int(c_tr.shape[0]), 1))
                train_loss = float(train_loss_num / denom_tr)
                train_data_loss = float(train_data_num / denom_tr)
                train_phys_loss = float(train_phys_num / denom_tr)
                terms_mean = {k: float(v / denom_tr) for k, v in terms_acc.items()}
                group_loss_mean = {k: float(v / denom_tr) for k, v in group_loss_acc.items()}

                should_eval_selection = selection.needs_fields(epoch_abs)
                model.eval()
                with torch.no_grad():
                    val_batches = self._iter_case_batches(
                        int(c_va.shape[0]),
                        batch_size_cases=int(batch_size_cases),
                        shuffle=False,
                        seed=int(seed),
                        epoch=int(epoch_abs),
                    )
                    val_total_num = 0.0
                    val_data_num = 0.0
                    val_phys_num = 0.0
                    pred_stack_chunks: list[np.ndarray] = []
                    target_stack_chunks: list[np.ndarray] = []
                    for batch_idx in val_batches:
                        c_va_b = c_va[batch_idx]
                        y_va_b = y_va[batch_idx]
                        spatial_va_b = materialize_case_spatial_batch(spatial_val, batch_idx)
                        supervision_va_b = materialize_supervised_geometry(
                            spatial_val if supervision_val is None else supervision_val,
                            batch_idx,
                            mask=supervised_mask,
                            distance_any=supervised_distance,
                            boundary_distance_channels=objective_boundary_distance_channels(loss_cfg=loss_cfg),
                        )
                        pred_va_b = model.predict_fields_torch(
                            c_va_b,
                            geom_ctx=geom_ctx,
                            spatial_features=spatial_va_b,
                        )
                        if poisson_head is not None and "rho_eff" in pred_va_b:
                            pred_va_b[str(potential_key)] = poisson_head.predict_phi(
                                pred_va_b["rho_eff"],
                                c_va_b,
                                geom_ctx=geom_ctx,
                                refine_iters=int(stage.get("refine_iters", 0)),
                            )
                        val_data_b, _ = compose_supervised_torch(
                            pred_fields=pred_va_b,
                            target_fields=y_va_b,
                            y_order=y_vars,
                            loss_cfg=loss_cfg,
                            mask=supervision_va_b["mask"],
                            distance_any=supervision_va_b["distance_any"],
                        )
                        val_phys_b, _ = compose_torch(
                            pred_fields=pred_va_b,
                            cond_vec=c_va_b,
                            geom_ctx=geom_ctx,
                            physics_cfg=epoch_physics_cfg,
                            boundary_operator_model=boundary_operator,
                            supervised_targets=supervised_targets,
                            resolved_terms=resolved_terms,
                        )
                        bsz_case = int(c_va_b.shape[0])
                        val_data_num += float(val_data_b.detach().cpu().item()) * float(bsz_case)
                        val_phys_num += float(val_phys_b.detach().cpu().item()) * float(bsz_case)
                        val_total_num += float((val_data_b + val_phys_b).detach().cpu().item()) * float(bsz_case)
                        if should_eval_selection:
                            pred_stack_chunks.append(
                                np.concatenate(
                                    [np.asarray(pred_va_b[name].detach().cpu().numpy(), dtype=np.float32) for name in y_vars],
                                    axis=1,
                                )
                            )
                            target_stack_chunks.append(np.asarray(y_va_b.detach().cpu().numpy(), dtype=np.float32))
                    denom_va = float(max(int(c_va.shape[0]), 1))
                    val_data = float(val_data_num / denom_va)
                    val_phys = float(val_phys_num / denom_va)
                    val_total = float(val_total_num / denom_va)
                scores = selection.record(
                    model, epoch_abs, val_total,
                    pred=np.concatenate(pred_stack_chunks) if should_eval_selection else None,
                    target=np.concatenate(target_stack_chunks) if should_eval_selection else None,
                    supervision=val_selection_geometry,
                )
                del pred_stack_chunks, target_stack_chunks

                history.append(
                    {
                        "epoch": float(epoch_offset + e),
                        "stage": float(len(history)),
                        "train_loss": float(train_loss),
                        "train_data_loss": float(train_data_loss),
                        "train_phys_loss": float(train_phys_loss),
                        "train_poisson_loss": float(terms_mean.get("poisson", 0.0)),
                        "train_boundary_loss": float(terms_mean.get("boundary", 0.0)),
                        "train_boundary_operator_loss": float(terms_mean.get("boundary_operator", 0.0)),
                        "train_rho_loss": float(terms_mean.get("rho", 0.0)),
                        "train_physics_scale": float(epoch_physics_cfg.get("physics_ramp_scale", 1.0)),
                        "train_lr": float(lr_now),
                        "val_loss": float(val_total),
                        "val_data_loss": float(val_data),
                        "val_phys_loss": float(val_phys),
                        **scores,
                        **group_loss_mean,
                    }
                )
                diagnostics_rows.append(
                    {
                        "epoch": float(epoch_offset + e),
                        "grad_l2_total": float(grad_norm_post),
                        **{f"grad_l2_{name}": float(grad_l2_by_var.get(name, 0.0)) for name in y_vars},
                        "active_weight_ratio": 0.0,
                        "step_rel_hidden_mean": 0.0,
                        "step_rel_output": 0.0,
                        "step_rel_output_to_hidden": 0.0,
                        "grad_scale_applied": 1.0,
                        "grad_norm_pre_scale": float(grad_norm_pre),
                        "grad_norm_post_scale": float(grad_norm_pre),
                        "grad_norm_post_clip": float(grad_norm_post),
                        "clip_ratio": float(grad_norm_post / max(grad_norm_pre, 1e-12)),
                        "effective_clip_flag": float(
                            1.0
                            if (
                                alert_enabled
                                and clip_mode != "off"
                                and (
                                    (clip_effective_direction == "lt" and (grad_norm_post / max(grad_norm_pre, 1e-12)) < min_effective_clip_ratio)
                                    or (clip_effective_direction == "gt" and (grad_norm_post / max(grad_norm_pre, 1e-12)) > min_effective_clip_ratio)
                                )
                            )
                            else 0.0
                        ),
                        "stagnation_flag": float(1.0 if (alert_enabled and grad_norm_post <= min_grad_l2_total) else 0.0),
                        "head_refresh_applied": 0.0,
                        "head_design_cond": 0.0,
                    }
                )
            epoch_offset += n_epochs

        selection.finish(model, history)
        header = list(history[0].keys()) if history else ["epoch", "train_loss", "val_loss"]
        rows = [[r[k] for k in header] for r in history]
        self.store.save_csv("scalars/metrics.csv", header, rows)
        save_physics_terms(store=self.store, history=history, include_stage=True)
        save_torch_optimization_diagnostics(store=self.store, rows=diagnostics_rows)
        self.store.save_json(
            "trainable_params.json",
            {
                "n_params": int(sum(int(np.prod(tuple(p.shape))) for p in model.parameters())),
                "has_poisson_head": bool(poisson_head is not None),
                "has_boundary_operator": bool(boundary_operator is not None),
                "stages": stage_audit,
            },
        )
        return TrainOutput(history=history, model=model)
