#!/usr/bin/env python3
"""Audit causal shortcuts, oracle interventions, and response retention in R2 v25.

Only the existing structure-holdout validation/test cases are evaluated.  The
locked left/equal/right COMSOL profiles are intentionally not read here.
"""

from __future__ import annotations

import argparse
import csv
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

from experiments.conference.scripts import run_icp_two_route_accuracy_v25 as v25  # noqa: E402


OUT = ROOT / "reports/icp_conference_materials/uno_r2_causal_bottleneck_v26"
SEEDS = (411, 823, 1237)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in SEEDS))
    return parser.parse_args()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _normalized_inputs(cache: dict[str, np.ndarray], state: dict[str, Any]) -> dict[str, np.ndarray]:
    condition_raw = v25._condition_features(cache["pp"], cache["pp0"], cache["counts"])
    condition = (condition_raw - state["condition_mean"]) / state["condition_std"]
    vacuum_raw = np.asarray(cache["vacuum_fields"], dtype=np.float32)
    vacuum_transformed = np.arcsinh(
        vacuum_raw / state["vacuum_scale"][None, :, None, None]
    ).reshape(len(condition), -1)
    vacuum = state["vacuum_pca"].transform(vacuum_transformed)
    aphi_raw = np.asarray(cache["aphi_fields"], dtype=np.float32)
    aphi_transformed = np.arcsinh(
        aphi_raw / state["aphi_scale"][None, :, None, None]
    ).reshape(len(condition), -1)
    aphi = state["aphi_pca"].transform(aphi_transformed)
    pabs_raw = np.asarray(cache["pabs_fields"], dtype=np.float32)
    pabs_transformed = np.arcsinh(
        pabs_raw / state["pabs_scale"][None, :, None, None]
    ).reshape(len(condition), -1)
    pabs = state["pabs_pca"].transform(pabs_transformed)
    return {
        "condition": condition.astype(np.float32),
        "vacuum": vacuum.astype(np.float32),
        "vacuum_transformed": vacuum_transformed.astype(np.float32),
        "aphi": aphi.astype(np.float32),
        "aphi_transformed": aphi_transformed.astype(np.float32),
        "pabs": pabs.astype(np.float32),
        "pabs_transformed": pabs_transformed.astype(np.float32),
    }


def _common(model: v25.R2Causal, coils: torch.Tensor, counts: torch.Tensor, condition: torch.Tensor, vacuum: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [model.coils(coils, counts), model.conditions(condition), model.vacuum(vacuum)], dim=1
    )


def _pabs_from(
    model: v25.R2Causal,
    common: torch.Tensor,
    condition: torch.Tensor,
    aphi: torch.Tensor,
) -> torch.Tensor:
    base = model._linear_ridge(torch.cat([aphi, condition], dim=1), model.pabs_ridge)
    return base + model.pabs_residual(torch.cat([common, aphi], dim=1))


def _profile_from(model: v25.R2Causal, common: torch.Tensor, aphi: torch.Tensor, pabs: torch.Tensor) -> torch.Tensor:
    return model.profile(torch.cat([common, aphi, pabs], dim=1))


@torch.no_grad()
def _interventions(
    model: v25.R2Causal,
    state: dict[str, Any],
    cache: dict[str, np.ndarray],
    normalized: dict[str, np.ndarray],
    split_name: str,
    seed: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    choose = np.flatnonzero(np.asarray(cache["splits"]).astype(str) == split_name)
    coils = torch.from_numpy(np.asarray(cache["coil_inputs"], dtype=np.float32)[choose]).to(device)
    counts = torch.from_numpy(np.asarray(cache["counts"], dtype=np.int64)[choose]).to(device)
    condition = torch.from_numpy(normalized["condition"][choose]).to(device)
    vacuum = torch.from_numpy(normalized["vacuum"][choose]).to(device)
    aphi_truth = torch.from_numpy(normalized["aphi"][choose]).to(device)
    pabs_truth = torch.from_numpy(normalized["pabs"][choose]).to(device)
    common = _common(model, coils, counts, condition, vacuum)
    aphi_base = model._linear_ridge(torch.cat([vacuum, condition], dim=1), model.aphi_ridge)
    aphi_pred = aphi_base + model.aphi_residual(common)
    pabs_pred = _pabs_from(model, common, condition, aphi_pred)
    baseline_profile = _profile_from(model, common, aphi_pred, pabs_pred)

    generator = torch.Generator(device=device)
    generator.manual_seed(91000 + int(seed) + (0 if split_name == "val" else 1000))
    permutation = torch.randperm(len(choose), generator=generator, device=device)
    modes: dict[str, torch.Tensor] = {
        "pred_A_pred_P": baseline_profile,
        "true_A_pred_P": _profile_from(
            model, common, aphi_truth, _pabs_from(model, common, condition, aphi_truth)
        ),
        "pred_A_true_P": _profile_from(model, common, aphi_pred, pabs_truth),
        "true_A_true_P": _profile_from(model, common, aphi_truth, pabs_truth),
        "shuffle_A_recompute_P": _profile_from(
            model,
            common,
            aphi_pred[permutation],
            _pabs_from(model, common, condition, aphi_pred[permutation]),
        ),
        "shuffle_P": _profile_from(model, common, aphi_pred, pabs_pred[permutation]),
        "zero_A_zero_P": _profile_from(model, common, torch.zeros_like(aphi_pred), torch.zeros_like(pabs_pred)),
    }
    rows: list[dict[str, Any]] = []
    baseline_flux: np.ndarray | None = None
    truth_flux = np.asarray(cache["flux_profiles"], dtype=np.float64)[choose]
    for mode, profile_t in modes.items():
        profile = profile_t.cpu().numpy()
        _, _, flux = v25._decode_profile(profile, normalized["condition"][choose], state)
        if baseline_flux is None:
            baseline_flux = flux
        errors = v25._relative_l2_each(flux, truth_flux)
        change = v25._relative_l2_each(flux, baseline_flux)
        rows.append(
            {
                "seed": seed,
                "split": split_name,
                "intervention": mode,
                "mean_bohm_relative_l2_pct": float(np.mean(errors)),
                "median_bohm_relative_l2_pct": float(np.median(errors)),
                "p90_bohm_relative_l2_pct": float(np.quantile(errors, 0.9)),
                "mean_output_change_from_baseline_pct": float(np.mean(change)),
            }
        )
    dependency = {
        "shuffle_A_output_change_pct": next(row["mean_output_change_from_baseline_pct"] for row in rows if row["intervention"] == "shuffle_A_recompute_P"),
        "shuffle_P_output_change_pct": next(row["mean_output_change_from_baseline_pct"] for row in rows if row["intervention"] == "shuffle_P"),
        "zero_intermediates_output_change_pct": next(row["mean_output_change_from_baseline_pct"] for row in rows if row["intervention"] == "zero_A_zero_P"),
    }
    return rows, dependency


def _condition_residual(values: np.ndarray, condition: np.ndarray, train: np.ndarray) -> np.ndarray:
    weights = v25._ridge(condition[train], values[train], 1.0e-2)
    return values - v25._ridge_predict(condition, weights)


def _group_prototypes(values: np.ndarray, groups: np.ndarray, split: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    selected_groups = sorted(set(groups[split == name].tolist()))
    return (
        np.stack([np.mean(values[(groups == group) & (split == name)], axis=0) for group in selected_groups]),
        np.asarray(selected_groups),
    )


def _pairwise_retention(prototypes: np.ndarray, basis: np.ndarray) -> dict[str, float]:
    ratios = []
    retained = []
    cosines = []
    for first in range(len(prototypes)):
        for second in range(first + 1, len(prototypes)):
            delta = prototypes[first] - prototypes[second]
            reconstructed = (delta @ basis.T) @ basis
            norm = max(float(np.linalg.norm(delta)), 1.0e-30)
            recon_norm = float(np.linalg.norm(reconstructed))
            ratios.append(recon_norm / norm)
            retained.append(1.0 - float(np.linalg.norm(delta - reconstructed)) ** 2 / norm**2)
            cosines.append(float(np.dot(delta, reconstructed)) / max(norm * recon_norm, 1.0e-30))
    return {
        "pair_count": len(ratios),
        "median_energy_retained": float(np.median(retained)),
        "p10_energy_retained": float(np.quantile(retained, 0.10)),
        "median_norm_ratio": float(np.median(ratios)),
        "median_cosine": float(np.median(cosines)),
    }


def _pca_retention(
    cache: dict[str, np.ndarray], normalized: dict[str, np.ndarray], state: dict[str, Any]
) -> list[dict[str, Any]]:
    split = np.asarray(cache["splits"]).astype(str)
    groups = np.asarray(cache["groups"]).astype(str)
    train = split == "train"
    rows: list[dict[str, Any]] = []
    for field, pca_key in (("aphi", "aphi_pca"), ("pabs", "pabs_pca")):
        transformed = normalized[f"{field}_transformed"]
        residual = _condition_residual(transformed, normalized["condition"], train)
        for split_name in ("val", "test"):
            prototypes, _ = _group_prototypes(residual, groups, split, split_name)
            metrics = _pairwise_retention(prototypes, state[pca_key].components)
            rows.append({"field": field, "split": split_name, **metrics})
    return rows


def _response_transport(
    cache: dict[str, np.ndarray], normalized: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    split = np.asarray(cache["splits"]).astype(str)
    groups = np.asarray(cache["groups"]).astype(str)
    train = split == "train"
    log_flux = np.log(np.maximum(np.asarray(cache["flux_profiles"], dtype=np.float64), 1.0))
    stages = {
        "vacuum": normalized["vacuum"],
        "aphi": normalized["aphi"],
        "pabs": normalized["pabs"],
        "bohm": log_flux,
    }
    residuals = {
        key: _condition_residual(value, normalized["condition"], train) for key, value in stages.items()
    }
    prototypes: dict[str, dict[str, np.ndarray]] = {key: {} for key in stages}
    for key, values in residuals.items():
        for split_name in ("train", "val", "test"):
            prototypes[key][split_name], _ = _group_prototypes(values, groups, split, split_name)
    rows: list[dict[str, Any]] = []
    for upstream, downstream in (("vacuum", "aphi"), ("aphi", "pabs"), ("pabs", "bohm")):
        weights = v25._ridge(prototypes[upstream]["train"], prototypes[downstream]["train"], 1.0e-2)
        for split_name in ("val", "test"):
            prediction = v25._ridge_predict(prototypes[upstream][split_name], weights)
            truth = prototypes[downstream][split_name]
            errors = v25._relative_l2_each(prediction, truth)
            cosines = np.sum(prediction * truth, axis=1) / np.maximum(
                np.linalg.norm(prediction, axis=1) * np.linalg.norm(truth, axis=1), 1.0e-30
            )
            norm_ratio = np.linalg.norm(prediction, axis=1) / np.maximum(np.linalg.norm(truth, axis=1), 1.0e-30)
            rows.append(
                {
                    "link": f"{upstream}_to_{downstream}",
                    "split": split_name,
                    "group_count": int(len(truth)),
                    "mean_relative_l2_pct": float(np.mean(errors)),
                    "median_cosine": float(np.median(cosines)),
                    "median_norm_ratio": float(np.median(norm_ratio)),
                }
            )
    return rows


def _plot_interventions(rows: list[dict[str, Any]], out_dir: Path) -> None:
    modes = ("pred_A_pred_P", "true_A_pred_P", "pred_A_true_P", "true_A_true_P", "shuffle_A_recompute_P", "shuffle_P", "zero_A_zero_P")
    labels = ("Pred A / Pred P", "True A / Pred P", "Pred A / True P", "True A / True P", "Shuffle A", "Shuffle P", "Zero A,P")
    means = []
    lows = []
    highs = []
    for mode in modes:
        values = np.asarray([row["mean_bohm_relative_l2_pct"] for row in rows if row["split"] == "test" and row["intervention"] == mode])
        means.append(float(np.mean(values)))
        lows.append(float(np.mean(values) - np.min(values)))
        highs.append(float(np.max(values) - np.mean(values)))
    fig, axis = plt.subplots(figsize=(11.8, 5.4))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.78, bottom=0.25)
    fig.text(0.05, 0.965, "R2 causal intervention matrix", fontsize=17, weight="bold", va="top")
    fig.text(0.05, 0.905, "Existing 36-case structure-holdout test; bars are three-seed means and whiskers span seeds.", fontsize=9.5, color="#667085", va="top")
    x = np.arange(len(modes))
    bars = axis.bar(x, means, color=["#6B7F2A"] * 4 + ["#D55E00"] * 3, edgecolor="#172033", linewidth=0.7)
    axis.errorbar(x, means, yerr=np.asarray([lows, highs]), fmt="none", ecolor="#172033", capsize=3)
    axis.bar_label(bars, labels=[f"{value:.2f}%" for value in means], padding=3, fontsize=8.5)
    axis.set_xticks(x, labels, rotation=18, ha="right")
    axis.set_ylabel("Bohm-profile relative L2 (%)")
    axis.set_ylim(0.0, 1.18 * max(means))
    axis.grid(axis="y", color="#D8DEE9", linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    for suffix, kwargs in (("png", {"dpi": 240}), ("svg", {}), ("pdf", {})):
        fig.savefig(out_dir / f"00_causal_intervention_matrix.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def _plot_diagnostics(retention: list[dict[str, Any]], transport: list[dict[str, Any]], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.76, bottom=0.20, wspace=0.25)
    fig.text(0.045, 0.965, "Where is structural response information lost?", fontsize=17, weight="bold", va="top")
    fig.text(0.045, 0.905, "Condition effects are cross-fitted out before structure prototypes and held-out diagnostics are computed.", fontsize=9.5, color="#667085", va="top")
    categories = [f"{row['field']}\n{row['split']}" for row in retention]
    values = [100.0 * float(row["median_energy_retained"]) for row in retention]
    bars = axes[0].bar(np.arange(len(values)), values, color="#0072B2", edgecolor="#172033", linewidth=0.7)
    axes[0].bar_label(bars, labels=[f"{value:.1f}%" for value in values], padding=3, fontsize=8.5)
    axes[0].set_xticks(np.arange(len(values)), categories)
    axes[0].set_ylim(0.0, 105.0)
    axes[0].set_ylabel("Median delta energy retained (%)")
    axes[0].set_title("PCA retention of structure differences", weight="bold")
    selected = [row for row in transport if row["split"] == "test"]
    categories2 = [row["link"].replace("_to_", " → ") for row in selected]
    values2 = [float(row["mean_relative_l2_pct"]) for row in selected]
    bars2 = axes[1].bar(np.arange(len(values2)), values2, color="#D55E00", edgecolor="#172033", linewidth=0.7)
    axes[1].bar_label(bars2, labels=[f"{value:.0f}%" for value in values2], padding=3, fontsize=8.5)
    axes[1].set_xticks(np.arange(len(values2)), categories2, rotation=15, ha="right")
    axes[1].set_ylabel("Held-out structure-prototype error (%)")
    axes[1].set_title("Linear transport between physical stages", weight="bold")
    for axis in axes:
        axis.grid(axis="y", color="#D8DEE9", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    for suffix, kwargs in (("png", {"dpi": 240}), ("svg", {}), ("pdf", {})):
        fig.savefig(out_dir / f"01_response_retention_and_transport.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def main() -> None:
    args = _args()
    seeds = [int(value.strip()) for value in str(args.seeds).split(",") if value.strip()]
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(v25.CACHE_PATH, allow_pickle=False) as pack:
        cache = {key: np.asarray(pack[key]) for key in pack.files}
    device = v25._device()
    intervention_rows: list[dict[str, Any]] = []
    dependencies: list[dict[str, Any]] = []
    retention_rows: list[dict[str, Any]] | None = None
    transport_rows: list[dict[str, Any]] | None = None
    for seed in seeds:
        route, model_raw, state, _ = v25._load_model(v25.RUN_ROOT / f"r2/seed_{seed}/best.pt", device)
        if route != "r2":
            raise ValueError(route)
        model = model_raw
        assert isinstance(model, v25.R2Causal)
        normalized = _normalized_inputs(cache, state)
        for split_name in ("val", "test"):
            rows, dependency = _interventions(model, state, cache, normalized, split_name, seed, device)
            intervention_rows.extend(rows)
            dependencies.append({"seed": seed, "split": split_name, **dependency})
        if retention_rows is None:
            retention_rows = _pca_retention(cache, normalized, state)
            transport_rows = _response_transport(cache, normalized)
    assert retention_rows is not None and transport_rows is not None
    _write_csv(out_dir / "causal_interventions.csv", intervention_rows)
    _write_csv(out_dir / "shortcut_dependency.csv", dependencies)
    _write_csv(out_dir / "pca_structure_delta_retention.csv", retention_rows)
    _write_csv(out_dir / "stage_response_transport.csv", transport_rows)
    _plot_interventions(intervention_rows, out_dir)
    _plot_diagnostics(retention_rows, transport_rows, out_dir)
    summary = {
        "schema": "icp_r2_causal_bottleneck_v26",
        "external_comsol_read": False,
        "seeds": seeds,
        "interventions": intervention_rows,
        "shortcut_dependency": dependencies,
        "pca_structure_delta_retention": retention_rows,
        "stage_response_transport": transport_rows,
    }
    (out_dir / "diagnostic_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

