#!/usr/bin/env python3
"""Show how physics-matched transforms reshape GEC-CCP training targets."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TARGETS = ["ne", "ni", "Te", "phi"]
TARGET_LABELS = {
    "ne": r"electron density $n_e$",
    "ni": r"ion density $n_i$",
    "Te": r"electron temperature $T_e$",
    "phi": r"electric potential $\phi$",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/outputs_merged_td_csv_periodic_ext0520_v2"),
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs/gec_ccp_target_preprocessing_ablation_v1/seed_412"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/gec_conference_materials/target_preprocessing_ablation_v1"),
    )
    parser.add_argument("--samples-per-case", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20260801)
    return parser.parse_args()


def sample_training_values(
    dataset_root: Path,
    run_root: Path,
    samples_per_case: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], int]:
    split_path = run_root / "linear" / "ffno" / "preprocessing" / "split" / "split_interp_v1.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_ids = set(str(value) for value in split["train"])
    index = pd.read_csv(dataset_root / "index_78.csv")
    index = index[index["case_id"].astype(str).isin(train_ids)].copy()
    if len(index) != len(train_ids):
        raise RuntimeError(f"Expected {len(train_ids)} training rows, found {len(index)}")

    rng = np.random.default_rng(seed)
    chunks: dict[str, list[np.ndarray]] = {target: [] for target in TARGETS}
    for row in index.itertuples(index=False):
        field_path = dataset_root / str(row.fields_npz)
        structure_path = dataset_root / str(row.structure_npz)
        with np.load(structure_path, allow_pickle=True) as structure:
            mask = np.asarray(structure["mask_plasma"], dtype=np.float32) > 0.5
        with np.load(field_path) as fields:
            valid = mask.copy()
            for target in TARGETS:
                valid &= np.isfinite(np.asarray(fields[target]))
            positions = np.flatnonzero(valid.reshape(-1))
            if positions.size == 0:
                raise RuntimeError(f"No plasma points for {row.case_id}")
            take = min(int(samples_per_case), int(positions.size))
            chosen = rng.choice(positions, size=take, replace=False)
            for target in TARGETS:
                values = np.asarray(fields[target], dtype=np.float64).reshape(-1)[chosen]
                chunks[target].append(values)
    return {target: np.concatenate(chunks[target]) for target in TARGETS}, len(index)


def scaler_stats(run_root: Path, scheme: str) -> dict[str, dict[str, object]]:
    preprocessing = run_root / scheme / "ffno" / "preprocessing"
    report = json.loads((preprocessing / "validation" / "report.json").read_text(encoding="utf-8"))
    path = preprocessing / "scalers" / "by_split" / report["scaler_fit_split"] / "y_scalers.json"
    return json.loads(path.read_text(encoding="utf-8"))


def transform(values: np.ndarray, target: str, matched: bool) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if not matched:
        return values
    if target in {"ne", "ni"}:
        return np.log10(np.maximum(values, 1.0e8))
    if target == "Te":
        return np.log1p(np.maximum(values, 0.0))
    if target == "phi":
        return np.sign(values) * np.log1p(np.abs(values))
    raise KeyError(target)


def standardize(values: np.ndarray, stats: dict[str, object]) -> np.ndarray:
    mean = float(np.asarray(stats["mean"], dtype=np.float64).reshape(-1)[0])
    std = float(np.asarray(stats["std"], dtype=np.float64).reshape(-1)[0])
    return (np.asarray(values, dtype=np.float64) - mean) / std


def skewness(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    centered = values - float(np.mean(values))
    std = float(np.std(centered))
    if std <= 0:
        return 0.0
    return float(np.mean((centered / std) ** 3))


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    args = parse_args()
    configure_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw, n_cases = sample_training_values(
        args.dataset_root,
        args.run_root,
        args.samples_per_case,
        args.seed,
    )
    linear_stats = scaler_stats(args.run_root, "linear")
    matched_stats = scaler_stats(args.run_root, "physics_hybrid")

    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.75))
    rows: list[dict[str, object]] = []
    for ax, target in zip(axes, TARGETS):
        linear = standardize(transform(raw[target], target, False), linear_stats[target])
        matched = standardize(transform(raw[target], target, True), matched_stats[target])
        combined = np.concatenate([linear, matched])
        low, high = np.percentile(combined, [0.2, 99.8])
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            low, high = -4.0, 4.0
        bins = np.linspace(float(low), float(high), 75)
        ax.hist(linear, bins=bins, density=True, histtype="step", linewidth=1.8, color="#777777", label="Linear z-score")
        ax.hist(matched, bins=bins, density=True, histtype="step", linewidth=1.8, color="#5954A4", label="Matched transform + z-score")
        ax.set_yscale("log")
        ax.set_title(TARGET_LABELS[target], fontweight="bold")
        ax.set_xlabel("standardized target")
        ax.grid(axis="y", alpha=0.18, linewidth=0.5)
        if target == "ne":
            ax.set_ylabel("sample density (log scale)")
        else:
            ax.set_yticklabels([])
        linear_skew = skewness(linear)
        matched_skew = skewness(matched)
        ax.text(
            0.04,
            0.95,
            f"|skew|  {abs(linear_skew):.1f} → {abs(matched_skew):.1f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            fontweight="bold",
        )
        rows.append(
            {
                "target": target,
                "samples": int(linear.size),
                "linear_skewness": linear_skew,
                "matched_skewness": matched_skew,
                "linear_abs_skewness": abs(linear_skew),
                "matched_abs_skewness": abs(matched_skew),
            }
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=2, frameon=False)
    fig.suptitle("Why consider quantity-specific target transforms?", fontsize=15, fontweight="bold", y=0.995)
    fig.text(
        0.01,
        0.008,
        f"Frozen training split: {n_cases} cases; {args.samples_per_case} plasma points sampled per case. "
        "Transforms/scalers fitted on training cases only. Histograms are descriptive; predictive utility is tested separately.",
        ha="left",
        va="bottom",
        fontsize=7.4,
        color="#444444",
    )
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.17, top=0.78, wspace=0.18)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(args.output_dir / f"target_distribution_transform_effect.{suffix}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(
        args.output_dir / "target_distribution_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(f"Wrote target-distribution figure to {args.output_dir}")


if __name__ == "__main__":
    main()
