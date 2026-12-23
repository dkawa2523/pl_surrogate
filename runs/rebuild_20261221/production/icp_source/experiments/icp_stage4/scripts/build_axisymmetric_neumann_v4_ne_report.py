"""Build the electron-density review figures for the axisymmetric U-Net run."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    eval_dir = (
        args.run_dir
        / "models/unet/eval_protocol/structure_holdout/eval"
    )
    plot_dir = eval_dir / "plots"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    representative = [
        ("Median", next(plot_dir.glob("spatial_distribution_median_ne_*.png"))),
        ("P90", next(plot_dir.glob("spatial_distribution_p90_ne_*.png"))),
        ("Worst", next(plot_dir.glob("spatial_distribution_worst_ne_*.png"))),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), constrained_layout=True)
    for axis, (label, image_path) in zip(axes, representative, strict=True):
        axis.imshow(plt.imread(image_path))
        axis.set_title(f"{label}: {image_path.stem.split('_ne_', 1)[1]}", loc="left")
        axis.axis("off")
    fig.suptitle("Electron density: truth, prediction, and absolute error", fontsize=16)
    fig.savefig(args.output_dir / "ne_truth_prediction_error_representatives.png", dpi=200)
    fig.savefig(args.output_dir / "ne_truth_prediction_error_representatives.pdf")
    plt.close(fig)

    history_path = (
        args.run_dir
        / "models/unet/eval_protocol/structure_holdout/train/scalars/metrics_partial.csv"
    )
    with history_path.open(newline="", encoding="utf-8") as stream:
        history = [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(stream)
        ]
    best = min(history, key=lambda row: row["val_loss"])
    epochs = [row["epoch"] + 1 for row in history]
    fig, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    axis.plot(epochs, [row["train_loss"] for row in history], label="Train")
    axis.plot(epochs, [row["val_loss"] for row in history], label="Validation")
    axis.scatter(
        [best["epoch"] + 1],
        [best["val_loss"]],
        color="black",
        zorder=3,
        label=f"Best pass {int(best['epoch']) + 1}: {best['val_loss']:.4f}",
    )
    axis.set(xlabel="Epoch", ylabel="Loss", title="U-Net training history")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.savefig(args.output_dir / "loss_history.png", dpi=200)
    fig.savefig(args.output_dir / "loss_history.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
