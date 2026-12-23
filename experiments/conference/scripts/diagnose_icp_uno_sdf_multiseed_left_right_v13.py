"""Diagnose left/right SDF-UNO response across completed training seeds.

This standalone diagnostic reuses the existing 411/823/1237 checkpoints and
the already completed left/equal/right COMSOL profiles.  It does not select a
seed using either shifted validation case and does not alter training data.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import plot_icp_uno_hidden_geometry_response_v3 as v3
from experiments.conference.scripts import plot_icp_uno_three_geometry_freedoms_v7 as v7
from experiments.icp_stage4.scripts.bohm_flux_core import BohmMetrics
from plasma_surrogate.preprocessing.spatial_features import part_source_maps_from_stack


SOURCE_DIR = (
    ROOT
    / "reports"
    / "icp_conference_materials"
    / "uno_unequal_spacing_left_right_v10"
)
DEFAULT_OUT = (
    ROOT
    / "reports"
    / "icp_conference_materials"
    / "uno_structure_target_clarity_v13"
)
RUN_ROOT = ROOT / "runs/icp_axisymmetric_operator_case_v1/final/union_sdf/u_no"
SEEDS = (411, 823, 1237)
CASES = ("left", "anchor", "right")

INK = "#172033"
MID = "#667085"
BLUE = "#0072B2"
ORANGE = "#D55E00"
LIGHT = "#D8DDE6"
WHITE = "#FFFFFF"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--anchor-case", default="case_g023_op03")
    parser.add_argument("--radial-shift-cm", type=float, default=2.5)
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--radial-bins", type=int, default=20)
    return parser.parse_args()


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Yu Gothic", "Meiryo", "Arial", "DejaVu Sans"],
            "font.size": 10.0,
            "axes.titlesize": 11.5,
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


def _prepare_feature_maps(anchor_case: str, radial_shift_cm: float) -> tuple[dict[str, str], list[dict[str, np.ndarray]]]:
    row, base, r, _z, _plasma = v7._load_anchor(anchor_case)
    dr = float(np.median(np.diff(r)))
    active = v3._active_part_indices(base)
    if len(active) != 3:
        raise ValueError(f"expected three active coils, got {active}")
    middle = active[1]
    pixels = int(round(float(radial_shift_cm) / dr))
    stacks = []
    for shift in (-pixels, 0, pixels):
        stack = np.asarray(base, dtype=np.float32).copy()
        stack[middle] = v7._shift_mask(base[middle], column_shift=int(shift))
        v7._check_no_overlap(stack, active, f"shift {shift}")
        stacks.append(stack)
    return row, [part_source_maps_from_stack(stack) for stack in stacks]


def _infer_seed(
    *,
    seed: int,
    row: dict[str, str],
    feature_maps: list[dict[str, np.ndarray]],
    wafer_layers: int,
    radial_bins: int,
) -> np.ndarray:
    run_dir = RUN_ROOT / f"seed_{seed}"
    surrogate = v3.RepresentationSurrogate(
        representation="union_sdf",
        run_dir=run_dir,
        dataset_root=v3.DATASET_ROOT,
        protocol="structure_holdout",
        wafer_layers=int(wafer_layers),
        model_id="u_no",
    )
    metric_fn = BohmMetrics(surrogate, radial_bins=int(radial_bins))
    count = int(round(float(row["nncoil"])))
    profiles: list[np.ndarray] = []
    for maps in feature_maps:
        mask_t = torch.from_numpy((maps["part_sdf_union"] <= 0.0).astype(np.float32)[None]).to(surrogate.device)
        sdf_t = torch.from_numpy(np.asarray(maps["part_sdf_union"], dtype=np.float32)[None]).to(surrogate.device)
        source_t = torch.from_numpy(np.asarray(maps["part_source_mean"], dtype=np.float32)[None]).to(surrogate.device)
        with torch.no_grad():
            fields, _, _ = surrogate.predict_from_sdf(
                v3._decoded(row, surrogate),
                count=count,
                mask=mask_t,
                sdf=sdf_t,
                source=source_t,
            )
            metrics = metric_fn(fields)
        profiles.append(metrics["bin_flux"].detach().cpu().numpy()[0].astype(np.float64))
    result = np.stack(profiles)
    del metric_fn, surrogate
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _relative_l2(prediction: np.ndarray, truth: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(truth)), 1.0e-30)
    return 100.0 * float(np.linalg.norm(prediction - truth)) / denominator


def _metrics(profiles: dict[str, np.ndarray], truth: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, values in profiles.items():
        for case, index in (("left", 0), ("right", 2)):
            truth_delta = truth[index] - truth[1]
            predicted_delta = values[index] - values[1]
            response_error = _relative_l2(predicted_delta, truth_delta)
            rows.append(
                {
                    "model": model,
                    "case": case,
                    "absolute_profile_error_pct": _relative_l2(values[index], truth[index]),
                    "change_error_pct": response_error,
                    "change_skill_pct": 100.0 - response_error,
                    "better_than_no_change": bool(response_error < 100.0),
                    "predicted_change_norm_ratio": float(
                        np.linalg.norm(predicted_delta)
                        / max(float(np.linalg.norm(truth_delta)), 1.0e-30)
                    ),
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save_plot(out_dir: Path, rows: list[dict[str, Any]]) -> list[str]:
    order = [f"seed {seed}" for seed in SEEDS] + ["3-seed ensemble"]
    cases = ("left", "right")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.72, bottom=0.25, wspace=0.17)
    fig.text(0.04, 0.965, "Is the left-shift failure specific to one training seed?", fontsize=18.0, fontweight="bold", va="top")
    fig.text(0.04, 0.895, "Existing SDF-UNO checkpoints only; 100% is the unchanged-output error, so bars below 100% improve on no structural response.", fontsize=9.7, color=MID, va="top")
    for axis, case in zip(axes, cases, strict=True):
        selected = [next(row for row in rows if row["model"] == model and row["case"] == case) for model in order]
        values = np.asarray([float(row["change_error_pct"]) for row in selected])
        x = np.arange(len(order))
        bars = axis.bar(x, values, color=[ORANGE, ORANGE, ORANGE, BLUE], edgecolor=INK, linewidth=0.7)
        axis.axhline(100.0, color=INK, linewidth=1.5, linestyle=":")
        axis.text(
            3.45,
            102.0,
            "no-change reference",
            ha="right",
            va="bottom",
            fontsize=8.2,
            color=MID,
            bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.88, "pad": 1.0},
        )
        axis.bar_label(bars, labels=[f"{value:.0f}%" for value in values], padding=3, fontsize=8.5)
        axis.set_xticks(x, order, rotation=15, ha="right")
        axis.set_title(f"Middle coil {'-2.5 cm' if case == 'left' else '+2.5 cm'}", loc="left", fontweight="bold")
        axis.set_xlabel("Completed checkpoint / fixed ensemble")
        axis.grid(axis="y", color=LIGHT, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Structural-change error  (%)\nlower is better")
    upper = 1.18 * max(float(row["change_error_pct"]) for row in rows)
    axes[0].set_ylim(0.0, max(125.0, upper))
    fig.text(0.985, 0.018, "Diagnostic only: choosing a seed because it matches these two COMSOL cases would leak validation information.", ha="right", fontsize=8.5, color=MID)
    outputs = []
    for suffix, options in (("png", {"dpi": 190}), ("pdf", {}), ("svg", {})):
        path = out_dir / f"02_sdf_multiseed_left_right_diagnostic.{suffix}"
        fig.savefig(path, bbox_inches="tight", **options)
        outputs.append(path.name)
    plt.close(fig)
    return outputs


def main() -> None:
    args = _args()
    _style()
    source_dir = args.source_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("the completed inference adapter requires CUDA")

    with np.load(source_dir / "comparison_arrays.npz", allow_pickle=False) as pack:
        truth = np.asarray(pack["comsol_wafer_profiles"], dtype=np.float64)
        seed_1237_saved = np.asarray(pack["sdf_wafer_profiles"], dtype=np.float64)

    row, feature_maps = _prepare_feature_maps(args.anchor_case, float(args.radial_shift_cm))
    profiles: dict[str, np.ndarray] = {}
    for seed in SEEDS:
        profiles[f"seed {seed}"] = _infer_seed(
            seed=seed,
            row=row,
            feature_maps=feature_maps,
            wafer_layers=int(args.wafer_layers),
            radial_bins=int(args.radial_bins),
        )
    reproduction_error = _relative_l2(profiles["seed 1237"], seed_1237_saved)
    if reproduction_error > 1.0e-3:
        raise RuntimeError(f"saved seed-1237 inference was not reproduced: {reproduction_error}%")
    profiles["3-seed ensemble"] = np.mean(np.stack([profiles[f"seed {seed}"] for seed in SEEDS]), axis=0)

    rows = _metrics(profiles, truth)
    _write_csv(out_dir / "sdf_multiseed_left_right_diagnostic.csv", rows)
    generated = _save_plot(out_dir, rows)
    summary = {
        "schema": "icp_uno_sdf_multiseed_left_right_diagnostic_v13",
        "training_changed": False,
        "comsol_training_cases_added": False,
        "seeds": list(SEEDS),
        "seed_1237_saved_profile_reproduction_error_pct": reproduction_error,
        "metrics": rows,
        "interpretation_rule": "change_error below 100 percent improves on the unchanged-output reference",
        "selection_warning": "Do not choose a seed using these shifted COMSOL validation cases; use the fixed ensemble or the original validation-selected seed.",
        "generated_files": generated,
    }
    (out_dir / "sdf_multiseed_diagnostic_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out_dir": str(out_dir), "generated": generated, "metrics": rows}, indent=2))


if __name__ == "__main__":
    main()
