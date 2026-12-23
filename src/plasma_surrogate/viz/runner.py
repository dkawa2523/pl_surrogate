"""Minimal visualization runner with a small plugin surface."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np

from plasma_surrogate.core.artifact_store import ArtifactStore

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class VizRunner:
    def __init__(self, output_dir: str | Path):
        self.store = ArtifactStore(output_dir)

    def _save(self, fig: plt.Figure, rel_path: str) -> Path:
        try:
            path = self.store._path(rel_path)
            fig.tight_layout()
            fig.savefig(path)
            return path
        finally:
            plt.close(fig)

    def plot_field(
        self, field: np.ndarray, *, target: str, units: str = "", mask: np.ndarray | None = None,
        rel_path: str, coordinates: np.ndarray | None = None,
        coordinate_components: tuple[str, str] = ("x", "y"), coordinate_units: dict[str, str] | None = None,
    ) -> Path:
        values = np.asarray(field).squeeze()
        if values.ndim != 2:
            raise ValueError(f"plot_field expects [H,W], got {values.shape}")
        if mask is not None:
            active = np.asarray(mask, dtype=bool)
            if active.shape != values.shape:
                raise ValueError("plot_field mask must match the field")
            values = np.ma.array(values, mask=~active)
        if coordinates is not None:
            coords = np.asarray(coordinates)
            if coords.shape != (2, *values.shape) or not np.isfinite(coords).all():
                raise ValueError("plot_field coordinates must be finite [2,H,W] arrays matching the field")
        fig, ax = plt.subplots(figsize=(4, 3))
        if coordinates is None:
            display = ax.imshow(values, origin="lower")
            ax.set_xlabel("grid column")
            ax.set_ylabel("grid row")
        else:
            display = ax.pcolormesh(coords[0], coords[1], values, shading="auto")
            labels = [f"{name} [{coordinate_units[name]}]" if coordinate_units and coordinate_units.get(name) else name
                      for name in coordinate_components]
            ax.set_xlabel(labels[0])
            ax.set_ylabel(labels[1])
        ax.set_title(target)
        fig.colorbar(display, ax=ax, label=units)
        return self._save(fig, rel_path)

    def plot_loss_curve(
        self,
        history: list[dict[str, float]],
        rel_path: str = "plots/loss_curve.png",
        *,
        yscale: str = "linear",
    ) -> Path:
        epochs = [int(h["epoch"]) for h in history]
        train = [h["train_loss"] for h in history]
        val = [h["val_loss"] for h in history]

        yscale_eff = str(yscale or "linear").strip().lower()
        if yscale_eff not in {"linear", "log"}:
            raise ValueError("plot_loss_curve yscale must be 'linear' or 'log'")
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot(epochs, train, label="train")
        ax.plot(epochs, val, label="val")
        ax.set_yscale(yscale_eff)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.legend(loc="best")
        return self._save(fig, rel_path)

    def plot_parity(self, y_true: np.ndarray, y_pred: np.ndarray, rel_path: str = "plots/parity.png") -> Path:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.scatter(y_true.reshape(-1), y_pred.reshape(-1), s=8)
        ax.set_xlabel("true")
        ax.set_ylabel("pred")
        return self._save(fig, rel_path)

    def plot_field_triplet(
        self,
        true_field: np.ndarray,
        pred_field: np.ndarray,
        rel_path: str = "plots/field_triplet.png",
        *,
        mask: np.ndarray | None = None,
        colorbar: bool = True,
    ) -> Path:
        true_arr = np.asarray(true_field, dtype=np.float32)
        pred_arr = np.asarray(pred_field, dtype=np.float32)
        if true_arr.shape != pred_arr.shape:
            raise ValueError(f"plot_field_triplet shape mismatch: {true_arr.shape} vs {pred_arr.shape}")
        if true_arr.ndim != 2:
            raise ValueError(f"plot_field_triplet expects [H,W] fields, got {true_arr.shape}")
        mask_arr: np.ndarray | None = None
        if mask is not None:
            mask_arr = np.asarray(mask, dtype=bool)
            if mask_arr.ndim == 3 and int(mask_arr.shape[0]) == 1:
                mask_arr = mask_arr[0]
            if mask_arr.shape != true_arr.shape:
                raise ValueError(f"plot_field_triplet mask shape mismatch: {mask_arr.shape} vs {true_arr.shape}")
        finite = np.isfinite(true_arr) & np.isfinite(pred_arr)
        if mask_arr is not None:
            finite &= mask_arr
        values = np.concatenate([true_arr[finite].reshape(-1), pred_arr[finite].reshape(-1)])
        vmin = float(np.min(values)) if values.size else None
        vmax = float(np.max(values)) if values.size else None
        if vmin is not None and vmax is not None and np.isclose(vmin, vmax):
            vmax = float(vmin + 1.0)
        err = np.abs(pred_arr - true_arr)
        fig, axes = plt.subplots(1, 3, figsize=(9, 3))
        for ax, values, title in zip(axes, (true_arr, pred_arr, err), ("true", "pred", "err"), strict=True):
            field = np.ma.array(values, mask=~mask_arr) if mask_arr is not None else values
            limits = {} if title == "err" else {"vmin": vmin, "vmax": vmax}
            image = ax.imshow(field, origin="lower", **limits)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
            if colorbar:
                fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        return self._save(fig, rel_path)

    def save_case_tables(self, cases: list[dict], regions: list[dict]) -> None:
        """Use the same scalar diagnostics as the case index, preserving missing entries."""
        diagnostics = []
        for case in cases:
            row = {key: case[key] for key in (
                "case_key", "physics_diagnostics_available", "potential_grid_laplacian_mae",
                "bc_potential_mae", "uniformity",
            )}
            for key in ("potential_grid_laplacian_map_l2", "boundary_operator_residual_map_l2"):
                if key in case["diagnostics"]:
                    row[key] = case["diagnostics"][key]
            diagnostics.append(row)
        for name, rows in (("physics_diagnostics", diagnostics), ("region_metrics", regions)):
            path = f"tables/{name}.csv"
            if rows:
                header = list(dict.fromkeys(key for row in rows for key in row))
                self.store.save_csv(path, header, [[row.get(key) for key in header] for row in rows])
            else:
                (self.store.root / path).unlink(missing_ok=True)
