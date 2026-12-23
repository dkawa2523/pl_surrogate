"""Plot the validation-selected SDF-UNO retraining effect.

Chart contract
--------------
Question: Did target-aware retraining improve COMSOL agreement without hiding
the remaining structural-response failure?
Takeaway: absolute-profile error improves strongly on average, while the left
change response remains worse than the no-response reference.
Surface: standalone static SVG/PNG/PDF for conference review.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OLD_DIR = ROOT / "reports/icp_conference_materials/uno_unequal_spacing_left_right_v10"
NEW_DIR = ROOT / "reports/icp_conference_materials/uno_structure_target_retrained_v14/raw_comparison"
RUN_DIR = ROOT / "runs/icp_sdf_bohm_retraining_v14/full/bohm_s4"
OUT_DIR = ROOT / "reports/icp_conference_materials/uno_structure_target_retrained_v14"

INK = "#172033"
MID = "#667085"
LIGHT = "#D8DDE6"
GREY = "#8A94A6"
BLUE = "#0072B2"
ORANGE = "#D55E00"
WHITE = "#FFFFFF"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-dir", type=Path, default=OLD_DIR)
    parser.add_argument("--new-dir", type=Path, default=NEW_DIR)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    return parser.parse_args()


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as pack:
        return {name: np.asarray(pack[name], dtype=np.float64) for name in pack.files}


def _response_error(arrays: dict[str, np.ndarray], index: int) -> float:
    truth = arrays["comsol_wafer_profiles"]
    pred = arrays["sdf_wafer_profiles"]
    truth_delta = truth[index] - truth[1]
    pred_delta = pred[index] - pred[1]
    return 100.0 * float(np.linalg.norm(pred_delta - truth_delta)) / max(
        float(np.linalg.norm(truth_delta)), 1.0e-30
    )


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Yu Gothic", "Meiryo", "Arial", "DejaVu Sans"],
            "font.size": 10.0,
            "axes.titlesize": 12.0,
            "axes.labelsize": 10.5,
            "axes.edgecolor": INK,
            "axes.linewidth": 1.0,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    generated = []
    for suffix, kwargs in (("png", {"dpi": 190}), ("pdf", {}), ("svg", {})):
        path = out_dir / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        generated.append(path.name)
    plt.close(fig)
    return generated


def _absolute_rows(old_dir: Path, new_dir: Path) -> list[dict[str, Any]]:
    old = {row["case"]: row for row in _rows(old_dir / "wafer_summary.csv")}
    new = {row["case"]: row for row in _rows(new_dir / "wafer_summary.csv")}
    output = []
    for case, label in (("left", "Left -2.5 cm"), ("anchor", "Equal"), ("right", "Right +2.5 cm")):
        output.append(
            {
                "case": case,
                "label": label,
                "old_sdf_pct": float(old[case]["sdf_absolute_profile_error_pct"]),
                "retrained_sdf_pct": float(new[case]["sdf_absolute_profile_error_pct"]),
                "dimension_pct": float(new[case]["dimension_absolute_profile_error_pct"]),
            }
        )
    output.append(
        {
            "case": "mean",
            "label": "3-case mean",
            "old_sdf_pct": float(np.mean([row["old_sdf_pct"] for row in output])),
            "retrained_sdf_pct": float(np.mean([row["retrained_sdf_pct"] for row in output])),
            "dimension_pct": float(np.mean([row["dimension_pct"] for row in output])),
        }
    )
    return output


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _effect_figure(
    out_dir: Path,
    absolute: list[dict[str, Any]],
    old_arrays: dict[str, np.ndarray],
    new_arrays: dict[str, np.ndarray],
) -> tuple[list[str], list[dict[str, Any]]]:
    change = []
    for label, index in (("Left -2.5 cm", 0), ("Right +2.5 cm", 2)):
        change.append(
            {
                "case": label,
                "old_sdf_change_error_pct": _response_error(old_arrays, index),
                "retrained_sdf_change_error_pct": _response_error(new_arrays, index),
                "no_response_reference_pct": 100.0,
            }
        )

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.16, top=0.73, wspace=0.25)
    fig.text(0.04, 0.965, "SDF-UNO retraining effect on external COMSOL cases", fontsize=19.0, weight="bold", va="top")
    fig.text(
        0.04,
        0.885,
        "No shifted COMSOL case was added to training or used for checkpoint selection. Lower error is better.",
        fontsize=10.0,
        color=MID,
        va="top",
    )

    labels = [row["label"] for row in absolute]
    x = np.arange(len(labels), dtype=np.float64)
    width = 0.24
    series = (
        ("Original SDF", "old_sdf_pct", GREY, -width, "//"),
        ("Retrained SDF", "retrained_sdf_pct", ORANGE, 0.0, ""),
        ("Dimension", "dimension_pct", BLUE, width, ".."),
    )
    for name, key, color, offset, hatch in series:
        values = [float(row[key]) for row in absolute]
        bars = axes[0].bar(x + offset, values, width=width, color=color, edgecolor=INK, linewidth=0.7, hatch=hatch, label=name)
        axes[0].bar_label(bars, fmt="%.1f", padding=2, fontsize=8.0)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Absolute Bohm-profile error  (%)")
    axes[0].set_title("A. Absolute profile agreement", loc="left", weight="bold")
    axes[0].set_ylim(0.0, 1.20 * max(float(row["old_sdf_pct"]) for row in absolute))
    axes[0].legend(frameon=False, ncol=3, fontsize=8.5, loc="upper right")

    x2 = np.arange(len(change), dtype=np.float64)
    old_values = [row["old_sdf_change_error_pct"] for row in change]
    new_values = [row["retrained_sdf_change_error_pct"] for row in change]
    bars_old = axes[1].bar(x2 - 0.18, old_values, width=0.36, color=GREY, edgecolor=INK, linewidth=0.7, hatch="//", label="Original SDF")
    bars_new = axes[1].bar(x2 + 0.18, new_values, width=0.36, color=ORANGE, edgecolor=INK, linewidth=0.7, label="Retrained SDF")
    axes[1].axhline(100.0, color=INK, linewidth=1.5, linestyle=":", label="No-response error = 100%")
    axes[1].bar_label(bars_old, fmt="%.0f", padding=2, fontsize=8.5)
    axes[1].bar_label(bars_new, fmt="%.0f", padding=2, fontsize=8.5)
    axes[1].set_xticks(x2, [row["case"] for row in change])
    axes[1].set_ylabel("Change-profile error  (%)")
    axes[1].set_title("B. Response from equal spacing", loc="left", weight="bold")
    axes[1].set_ylim(0.0, 130.0)
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper right")

    for axis in axes:
        axis.grid(axis="y", color=LIGHT, linewidth=0.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.985,
        0.045,
        "Absolute 3-case mean: retrained SDF 7.6%, Dimension 8.1%. Left change response remains above the 100% no-response reference.",
        ha="right",
        fontsize=8.8,
        color=MID,
    )
    return _save(fig, out_dir, "02_retraining_effect_summary"), change


def _history_figure(out_dir: Path, run_dir: Path) -> list[str]:
    metrics_path = run_dir / "models/u_no/eval_protocol/structure_holdout/train/scalars/metrics.csv"
    rows = _rows(metrics_path)
    epoch = np.asarray([float(row["epoch"]) + 1.0 for row in rows])
    val_total = np.asarray([float(row["val_loss"]) for row in rows])
    val_bohm = np.asarray([float(row["val_loss_supervised_qoi_bohm_wafer_profile"]) for row in rows])
    leaderboard = _rows(run_dir / "leaderboard.csv")[0]
    selected = int(float(leaderboard["validation_selected_epoch"])) + 1

    fig, axis = plt.subplots(figsize=(9.4, 5.2))
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.15, top=0.75)
    fig.text(0.05, 0.96, "Validation history of the selected retraining run", fontsize=18.0, weight="bold", va="top")
    fig.text(0.05, 0.875, "Bohm profile term is included with weight 0.25; checkpoint is selected by total validation loss.", fontsize=9.5, color=MID, va="top")
    axis.plot(epoch, val_total, color=INK, linewidth=2.5, marker="o", markersize=3.0, label="Total validation loss")
    axis.plot(epoch, val_bohm, color=ORANGE, linewidth=2.4, linestyle="--", marker="s", markersize=3.0, label="Weighted Bohm-profile term")
    axis.axvline(float(selected), color=BLUE, linewidth=1.8, linestyle=":", label=f"Selected epoch {selected}")
    axis.scatter([selected], [val_total[selected - 1]], color=BLUE, s=42, zorder=5)
    axis.set_xlabel("Fine-tuning epoch")
    axis.set_ylabel("Dimensionless validation loss")
    axis.set_xlim(float(epoch.min()), float(epoch.max()))
    axis.set_ylim(0.0, 1.08 * float(np.max(val_total)))
    axis.grid(color=LIGHT, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=3, loc="upper right", fontsize=8.5)
    return _save(fig, out_dir, "03_validation_training_history")


def main() -> None:
    args = _args()
    _style()
    old_dir = args.old_dir.resolve()
    new_dir = args.new_dir.resolve()
    run_dir = args.run_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    absolute = _absolute_rows(old_dir, new_dir)
    generated, change = _effect_figure(
        out_dir,
        absolute,
        _arrays(old_dir / "comparison_arrays.npz"),
        _arrays(new_dir / "comparison_arrays.npz"),
    )
    generated += _history_figure(out_dir, run_dir)
    _write_csv(out_dir / "retraining_absolute_error.csv", absolute)
    _write_csv(out_dir / "retraining_change_error.csv", change)
    (out_dir / "retraining_summary.json").write_text(
        json.dumps(
            {
                "schema": "icp_sdf_uno_retraining_summary_v14",
                "old_dir": str(old_dir),
                "new_dir": str(new_dir),
                "run_dir": str(run_dir),
                "absolute_profile_errors": absolute,
                "change_profile_errors": change,
                "generated_files": generated,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"out_dir": str(out_dir), "generated": generated}, indent=2))


if __name__ == "__main__":
    main()
