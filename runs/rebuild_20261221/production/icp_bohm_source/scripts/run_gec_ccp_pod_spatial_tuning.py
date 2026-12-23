#!/usr/bin/env python3
"""Tune and retrain GEC-CCP POD-DeepONet with validation-only selection.

The data, split, target transforms, spatial loss, and model-input contract are
copied from the frozen ``gec_ccp_spatial_v3`` comparison.  Candidate selection
uses only the interpolation validation objective; test metrics are not loaded
until the final three-seed summary is produced.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT))
from scripts.run_benchmarkrun_ext0520 import run_config
from experiments.foundation.run_frozen_task import execution_seconds
from scripts.summarize_gec_ccp_nn_operator_comparison_v1 import validation_version
from plasma_surrogate.core.config import read_config, write_config


MODEL = "deeponet_pod"
SIZE = 78
TUNING_SEED = 412
FINAL_SEEDS = (411, 412, 413)
DEFAULT_ROOT = Path("runs/gec_ccp_pod_spatial_tuning_current")
BASE_CONFIG_ROOT = Path("configs/experimental/gec_ccp_pod_spatial_tuning_v1_bases")
CONFIG_NAME = f"{MODEL}.yaml"


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    hidden: tuple[int, int]
    rank: int
    energy_threshold: float | None
    min_rank: int
    coeff_loss_weight: float
    coeff_std_floor_rel: float
    lr: float
    preference: int


CANDIDATES = (
    Candidate("r16_h160_c02", (160, 160), 16, None, 1, 0.02, 0.01, 2.0e-4, 1),
    Candidate("auto5_h160_c02", (160, 160), 24, 0.99999, 6, 0.02, 0.01, 2.0e-4, 0),
    Candidate("auto5_h160_c00", (160, 160), 24, 0.99999, 6, 0.00, 0.01, 2.0e-4, 3),
    Candidate("auto5_h192_c02", (192, 192), 24, 0.99999, 6, 0.02, 0.01, 3.0e-4, 2),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("prepare", "tune", "select", "final", "summarize", "all"),
        default="all",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    return parser.parse_args()


def _read_yaml(path: Path) -> dict[str, Any]:
    data = read_config(path)
    if not isinstance(data, dict):
        raise ValueError(f"expected YAML mapping: {path}")
    return data


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    write_config(path, payload, base_dir=REPOSITORY_ROOT)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fields = list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{key: row.get(key, "") for key in fields} for row in rows])
    temporary.replace(path)


def _base_config(seed: int) -> dict[str, Any]:
    path = BASE_CONFIG_ROOT / f"seed_{seed}" / f"n{SIZE}" / CONFIG_NAME
    if not path.exists():
        raise FileNotFoundError(path)
    return _read_yaml(path)


def _apply_candidate(
    cfg: dict[str, Any],
    candidate: Candidate,
    *,
    seed: int,
    output_dir: Path,
    tuning: bool,
) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    out["seed"] = int(seed)
    out["run_dir"] = output_dir.as_posix()
    eval_protocol = out["eval_protocol"]
    eval_protocol["mode"] = "primary_axis" if tuning else "dual_axis"
    eval_protocol["primary_split"] = "interp"
    out["eval"]["protocol_variant"] = (
        "pod_tuned_v1_validation_screen" if tuning else "pod_tuned_v1_final_dual_axis"
    )

    train_cfg = out["models"][MODEL]
    train_cfg["epochs"] = 260
    train_cfg["lr"] = float(candidate.lr)
    optimizer = train_cfg.setdefault("optimizer", {})
    optimizer.update(
        {
            "type": "adamw",
            "lr": float(candidate.lr),
            "weight_decay": 1.0e-4,
            "schedule": "cosine",
            "warmup_epochs": 10,
        }
    )
    selection = train_cfg.setdefault("selection", {})
    selection["eval_every_n_epochs"] = 2
    selection["warmup_epochs"] = 8
    selection["early_stopping"] = {
        "enabled": True,
        "patience_epochs": 40,
        "min_delta": 0.0,
    }
    model_cfg = train_cfg.setdefault("model_cfg", {})
    model_cfg.pop("hidden_dim", None)
    model_cfg.pop("latent_dim", None)
    model_cfg["hidden"] = list(candidate.hidden)
    model_cfg["coeff_loss_weight"] = float(candidate.coeff_loss_weight)
    basis = {
        "rank": int(candidate.rank),
        "min_rank": int(candidate.min_rank),
        "coeff_std_floor_rel": float(candidate.coeff_std_floor_rel),
        "fit_scope": "train_only",
        "per_var": True,
        "center": True,
    }
    if candidate.energy_threshold is not None:
        basis["energy_threshold"] = float(candidate.energy_threshold)
    model_cfg["basis"] = basis
    return out


def prepare_tuning(root: Path) -> None:
    base = _base_config(TUNING_SEED)
    manifest: list[dict[str, Any]] = []
    for candidate in CANDIDATES:
        candidate_root = root / "tuning" / candidate.candidate_id
        run_root = candidate_root / "run"
        cfg = _apply_candidate(
            base,
            candidate,
            seed=TUNING_SEED,
            output_dir=run_root / f"n{SIZE}" / MODEL,
            tuning=True,
        )
        config_path = candidate_root / "configs" / f"seed_{TUNING_SEED}" / f"n{SIZE}" / CONFIG_NAME
        _write_yaml(config_path, cfg)
        manifest.append(
            {
                **candidate.__dict__,
                "hidden": list(candidate.hidden),
                "seed": TUNING_SEED,
                "selection_data": "validation_only",
                "eval_protocol": "primary_axis:interp",
                "config": config_path.as_posix(),
                "run_root": run_root.as_posix(),
            }
        )
    _write_json(root / "tuning" / "candidate_manifest.json", manifest)


def run_tuning(root: Path) -> None:
    prepare_tuning(root)
    for candidate in CANDIDATES:
        candidate_root = root / "tuning" / candidate.candidate_id
        print(f"[POD TUNING] {candidate.candidate_id}", flush=True)
        run_config(candidate_root / "configs" / f"seed_{TUNING_SEED}" / f"n{SIZE}" / CONFIG_NAME, MODEL, TUNING_SEED)


def _read_leaderboard(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"expected exactly one leaderboard row in {path}, got {len(rows)}")
    return dict(rows[0])


def _finite_float(row: dict[str, Any], key: str) -> float:
    value = float(row.get(key, "nan"))
    if not np.isfinite(value):
        raise ValueError(f"non-finite {key}: {row.get(key)!r}")
    return value


def collect_tuning(root: Path) -> list[dict[str, Any]]:
    leaderboards = [
        _read_leaderboard(root / "tuning" / candidate.candidate_id / "run" / f"n{SIZE}" / MODEL / "leaderboard.csv")
        for candidate in CANDIDATES
    ]
    version = validation_version(leaderboards, split="interp")
    rows = []
    for candidate, leaderboard in zip(CANDIDATES, leaderboards):
        rows.append(
            {
                "candidate_id": candidate.candidate_id,
                "validation_spatial_objective": _finite_float(
                    leaderboard, "validation_selection_value"
                ),
                "selected_epoch": int(float(leaderboard["validation_selected_epoch"])),
                "validation_metric": leaderboard["validation_selection_metric"],
                "validation_objective_version": version,
                "rank_cap": candidate.rank,
                "energy_threshold": "" if candidate.energy_threshold is None else candidate.energy_threshold,
                "hidden": "x".join(str(value) for value in candidate.hidden),
                "coeff_loss_weight": candidate.coeff_loss_weight,
                "coeff_std_floor_rel": candidate.coeff_std_floor_rel,
                "lr": candidate.lr,
                "preference": candidate.preference,
            }
        )
    return rows


def select_candidate(root: Path) -> Candidate:
    rows = collect_tuning(root)
    best_value = min(float(row["validation_spatial_objective"]) for row in rows)
    # Treat differences below 2% as practically tied, then prefer the compact
    # energy-adaptive configuration declared before training.
    tied = [
        row
        for row in rows
        if float(row["validation_spatial_objective"]) <= best_value * 1.02
    ]
    selected_row = min(tied, key=lambda row: int(row["preference"]))
    selected_id = str(selected_row["candidate_id"])
    selected = next(candidate for candidate in CANDIDATES if candidate.candidate_id == selected_id)
    for row in rows:
        row["within_2pct_of_best"] = bool(
            float(row["validation_spatial_objective"]) <= best_value * 1.02
        )
        row["selected"] = str(row["candidate_id"]) == selected_id
    _write_csv(root / "tuning" / "validation_results.csv", rows)
    _write_json(
        root / "tuning" / "selection.json",
        {
            "selected_candidate": selected_id,
            "selection_source": "interpolation validation only",
            "selection_metric": "best_val_spatial_objective",
            "objective_mode": "min",
            "test_metrics_consulted": False,
            "practical_tie_relative_tolerance": 0.02,
            "best_validation_value": best_value,
            "selected_validation_value": float(selected_row["validation_spatial_objective"]),
            "candidate": {**selected.__dict__, "hidden": list(selected.hidden)},
        },
    )
    return selected


def _load_selected(root: Path) -> Candidate:
    selection_path = root / "tuning" / "selection.json"
    if not selection_path.exists():
        return select_candidate(root)
    payload = json.loads(selection_path.read_text(encoding="utf-8"))
    selected_id = str(payload["selected_candidate"])
    return next(candidate for candidate in CANDIDATES if candidate.candidate_id == selected_id)


def prepare_final(root: Path, selected: Candidate) -> None:
    for seed in FINAL_SEEDS:
        run_root = root / "final" / f"seed_{seed}"
        cfg = _apply_candidate(
            _base_config(seed),
            selected,
            seed=seed,
            output_dir=run_root / f"n{SIZE}" / MODEL,
            tuning=False,
        )
        config_path = root / "final" / "configs" / f"seed_{seed}" / f"n{SIZE}" / CONFIG_NAME
        _write_yaml(config_path, cfg)


def run_final(root: Path) -> None:
    selected = _load_selected(root)
    prepare_final(root, selected)
    for seed in FINAL_SEEDS:
        run_config(root / "final" / "configs" / f"seed_{seed}" / f"n{SIZE}" / CONFIG_NAME, MODEL, seed)


def summarize_final(root: Path) -> None:
    selected = _load_selected(root)
    rows: list[dict[str, Any]] = []
    final_leaderboards: dict[int, dict[str, str]] = {}
    metric_keys = (
        "validation_selection_value_interp",
        "validation_selected_epoch_interp",
        "surrogate_quality_score_interp",
        "surrogate_quality_score_extrap",
        "surrogate_quality_score_dual",
        "test_r2_plasma_mean_interp",
        "test_r2_plasma_mean_extrap",
        "test_r2_plasma_mean_dual",
    )
    for seed in FINAL_SEEDS:
        path = root / "final" / f"seed_{seed}" / f"n{SIZE}" / MODEL / "leaderboard.csv"
        leaderboard = _read_leaderboard(path)
        final_leaderboards[int(seed)] = leaderboard
        row: dict[str, Any] = {"seed": seed, "candidate_id": selected.candidate_id}
        for key in metric_keys:
            row[key] = _finite_float(leaderboard, key)
        rows.append(row)
    version = validation_version(list(final_leaderboards.values()), split="dual_axis")
    _write_csv(root / "final" / "seed_metrics.csv", rows)

    selected_seed = min(
        FINAL_SEEDS,
        key=lambda seed: _finite_float(final_leaderboards[int(seed)], "validation_selection_value"),
    )
    selected_leaderboard = final_leaderboards[int(selected_seed)]
    selected_run_root = root / "final" / f"seed_{selected_seed}" / f"n{SIZE}" / MODEL
    selection_manifest_row = {
        "dataset_size": SIZE,
        "model_id": MODEL,
        "family": "validation_selected_pod_tuned_v1",
        "validation_selection_objective_version": version,
        "seed": selected_seed,
        "validation_selection_metric": selected_leaderboard.get(
            "validation_selection_metric", "weighted_dual_validation_selection"
        ),
        "validation_selection_value": _finite_float(
            selected_leaderboard, "validation_selection_value"
        ),
        "validation_selection_mode": selected_leaderboard.get("validation_selection_mode", "min"),
        "validation_selection_reliable": selected_leaderboard.get(
            "validation_selection_reliable", "True"
        ),
        "leaderboard": (selected_run_root / "leaderboard.csv").as_posix(),
        "run_root": selected_run_root.as_posix(),
        "selection_split": "dual_axis",
        "protocol_variant": selected_leaderboard.get(
            "protocol_variant", "pod_tuned_v1_final_dual_axis"
        ),
        "scaler_fit_split": selected_leaderboard.get("scaler_fit_split", "per_lane"),
        "selection_source": "training_validation_history_across_seeds",
        "test_metrics_used_for_selection": False,
        "loss_protocol_definition_hash": selected_leaderboard.get(
            "loss_protocol_definition_hash", ""
        ),
        "quality_score_definition_hash": selected_leaderboard.get(
            "quality_score_definition_hash", ""
        ),
        "evaluation_boundary_distance_channels": selected_leaderboard.get(
            "evaluation_boundary_distance_channels", ""
        ),
    }
    _write_csv(
        root / "validation_selected" / "best_by_model.csv",
        [selection_manifest_row],
    )
    baseline_manifest_path = Path(
        "runs/gec_ccp_spatial_v3/validation_selected/best_by_model.csv"
    )
    with baseline_manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        baseline_manifest_rows = [
            dict(row)
            for row in csv.DictReader(handle)
            if str(row.get("model_id", "")).strip() in {"fno", "global_mlp"}
        ]
    if {str(row.get("model_id", "")) for row in baseline_manifest_rows} != {
        "fno",
        "global_mlp",
    }:
        raise ValueError("current FNO/Global-MLP validation-selected runs are incomplete")
    for row in baseline_manifest_rows:
        leader = _read_leaderboard(Path(row["leaderboard"]))
        row["validation_selection_objective_version"] = validation_version([leader], split="dual_axis")
    combined_manifest_rows = [*baseline_manifest_rows, selection_manifest_row]
    combined_manifest_rows.sort(
        key=lambda row: {"global_mlp": 0, "deeponet_pod": 1, "fno": 2}[
            str(row["model_id"])
        ]
    )
    _write_csv(
        root / "validation_selected" / "best_with_baselines.csv",
        combined_manifest_rows,
    )

    summary_rows: list[dict[str, Any]] = []
    for key in metric_keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        summary_rows.append(
            {
                "metric": key,
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
        )
    _write_csv(root / "final" / "summary.csv", summary_rows)

    comparison_specs = (
        ("FNO (current)", Path("runs/gec_ccp_spatial_v3"), "fno"),
        ("Global-MLP (current)", Path("runs/gec_ccp_spatial_v3"), "global_mlp"),
        ("POD-DeepONet (before)", Path("runs/gec_ccp_spatial_v3"), MODEL),
        ("POD-DeepONet (tuned)", root / "final", MODEL),
    )
    comparison_keys = (
        "validation_selection_value_interp",
        "surrogate_quality_score_interp",
        "surrogate_quality_score_extrap",
        "surrogate_quality_score_dual",
        "test_r2_plasma_mean_interp",
        "test_r2_plasma_mean_extrap",
        "test_r2_plasma_mean_dual",
    )
    comparison_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    for label, base, model in comparison_specs:
        seed_rows: list[dict[str, str]] = []
        for seed in FINAL_SEEDS:
            seed_rows.append(
                _read_leaderboard(base / f"seed_{seed}" / f"n{SIZE}" / model / "leaderboard.csv")
            )
        row: dict[str, Any] = {
            "model": label, "validation_selection_objective_version": validation_version(seed_rows, split="dual_axis"),
        }
        for key in comparison_keys:
            values = np.asarray([_finite_float(seed_row, key) for seed_row in seed_rows])
            row[f"{key}_mean"] = float(np.mean(values))
            row[f"{key}_std"] = float(np.std(values, ddof=1))
        comparison_rows.append(row)
        for target in ("ne", "ni", "Te", "phi"):
            key = f"test_r2_{target}_plasma_interp"
            values = np.asarray([_finite_float(seed_row, key) for seed_row in seed_rows])
            target_rows.append(
                {
                    "model": label,
                    "target": target,
                    "test_r2_plasma_interp_mean": float(np.mean(values)),
                    "test_r2_plasma_interp_std": float(np.std(values, ddof=1)),
                }
            )
    _write_csv(root / "final" / "model_comparison.csv", comparison_rows)
    _write_csv(root / "final" / "target_r2_interp.csv", target_rows)
    tuning_rows = collect_tuning(root)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = root / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    short_labels = ["FNO", "Global-MLP", "POD before", "POD tuned"]
    x = np.arange(len(comparison_rows), dtype=np.float64)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    r2_mean = [float(row["test_r2_plasma_mean_interp_mean"]) for row in comparison_rows]
    r2_std = [float(row["test_r2_plasma_mean_interp_std"]) for row in comparison_rows]
    axes[0].bar(x, r2_mean, yerr=r2_std, capsize=4, color=["#4c78a8", "#f58518", "#9d9da1", "#54a24b"])
    axes[0].set_xticks(x, short_labels, rotation=18, ha="right")
    axes[0].set_ylabel("plasma-only test R²")
    axes[0].set_title("Interpolation test (higher is better)")
    axes[0].set_ylim(0.85, 1.005)
    axes[0].grid(axis="y", alpha=0.25)
    val_mean = [float(row["validation_selection_value_interp_mean"]) for row in comparison_rows]
    val_std = [float(row["validation_selection_value_interp_std"]) for row in comparison_rows]
    axes[1].bar(x, val_mean, yerr=val_std, capsize=4, color=["#4c78a8", "#f58518", "#9d9da1", "#54a24b"])
    versioned = [
        f"{label}\n{row['validation_selection_objective_version']}"
        for label, row in zip(short_labels, comparison_rows)
    ]
    axes[1].set_xticks(x, versioned, rotation=30, ha="right")
    axes[1].set_ylabel("validation spatial objective")
    axes[1].set_title("Validation selection (lower is better)")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "model_comparison.png", dpi=180)
    plt.close(fig)

    old_seed_412 = _read_leaderboard(
        Path("runs/gec_ccp_spatial_v3") / "seed_412" / f"n{SIZE}" / MODEL / "leaderboard.csv"
    )
    old_validation = _finite_float(old_seed_412, "validation_selection_value_interp")
    tuning_sorted = sorted(tuning_rows, key=lambda item: float(item["validation_spatial_objective"]))
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    tuning_x = np.arange(len(tuning_sorted), dtype=np.float64)
    ax.bar(
        tuning_x,
        [float(row["validation_spatial_objective"]) for row in tuning_sorted],
        color=["#54a24b" if str(row["candidate_id"]) == selected.candidate_id else "#72b7b2" for row in tuning_sorted],
    )
    same_version = old_seed_412["validation_selection_objective_version"] == tuning_rows[0]["validation_objective_version"]
    if same_version:
        ax.axhline(old_validation, color="#e45756", linestyle="--", label="POD before (seed 412)")
        ax.legend()
    ax.set_xticks(tuning_x, [str(row["candidate_id"]) for row in tuning_sorted], rotation=18, ha="right")
    ax.set_ylabel("validation spatial objective")
    ax.set_title("POD-DeepONet validation-only tuning")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(plot_dir / "tuning_validation.png", dpi=180)
    plt.close(fig)

    def _selection_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            history = list(csv.DictReader(handle))
        epochs: list[float] = []
        scores: list[float] = []
        for history_row in history:
            try:
                valid = float(history_row.get("selection_valid_flag", 0.0)) > 0.5
                score = float(history_row.get("val_balance_score", "nan"))
                epoch = float(history_row.get("epoch", "nan"))
            except (TypeError, ValueError):
                continue
            if valid and np.isfinite(score) and score > 0.0 and np.isfinite(epoch):
                epochs.append(epoch)
                scores.append(score)
        return np.asarray(epochs), np.asarray(scores)

    tuned_history = (
        root
        / "tuning"
        / selected.candidate_id
        / "run"
        / f"n{SIZE}"
        / MODEL
        / "models"
        / MODEL
        / "eval_protocol"
        / "interp"
        / "train"
        / "scalars"
        / "metrics.csv"
    )
    old_history = (
        Path("runs/gec_ccp_spatial_v3")
        / "seed_412"
        / f"n{SIZE}"
        / MODEL
        / "models"
        / MODEL
        / "eval_protocol"
        / "interp"
        / "train"
        / "scalars"
        / "metrics.csv"
    )
    tuned_epoch, tuned_score = _selection_curve(tuned_history)
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    if same_version:
        old_epoch, old_score = _selection_curve(old_history)
        ax.plot(old_epoch, old_score, label="POD before", color="#9d9da1", linewidth=1.8)
    ax.plot(tuned_epoch, tuned_score, label="POD tuned", color="#54a24b", linewidth=1.8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation spatial objective")
    ax.set_title("Validation learning history (seed 412)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "validation_learning_history.png", dpi=180)
    plt.close(fig)

    old_pod = next(row for row in comparison_rows if row["model"] == "POD-DeepONet (before)")
    tuned_pod = next(row for row in comparison_rows if row["model"] == "POD-DeepONet (tuned)")
    denominator = float(old_pod["validation_selection_value_interp_mean"])
    validation_change = "Validation scores use different objective versions."
    if version == old_pod["validation_selection_objective_version"]:
        validation_change = "The reference validation mean is zero."
        if denominator:
            ratio = float(tuned_pod["validation_selection_value_interp_mean"]) / denominator
            validation_change = f"The relative change in validation objective was {ratio - 1.0:+.1%}."
    old_error = 1.0 - float(old_pod["test_r2_plasma_mean_interp_mean"])
    tuned_error = 1.0 - float(tuned_pod["test_r2_plasma_mean_interp_mean"])
    error_change = "The reference interpolation error was zero."
    if old_error:
        error_change = f"The relative change in interpolation test error (1-R²) was {tuned_error / old_error - 1.0:+.1%}."

    rank_by_lane: dict[str, dict[str, int]] = {}
    for lane in ("interp", "extrap"):
        meta_path = (
            root
            / "final"
            / f"seed_{selected_seed}"
            / f"n{SIZE}"
            / MODEL
            / "models"
            / MODEL
            / "eval_protocol"
            / lane
            / "checkpoints"
            / "meta.json"
        )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rank_by_lane[lane] = {
            str(key): int(value) for key, value in dict(meta.get("basis_rank_by_var", {})).items()
        }

    tuning_seconds = sum(
        execution_seconds(root / "tuning" / candidate.candidate_id / "run" / f"n{SIZE}" / MODEL)
        for candidate in CANDIDATES
    )
    final_seconds = sum(
        execution_seconds(root / "final" / f"seed_{seed}" / f"n{SIZE}" / MODEL)
        for seed in FINAL_SEEDS
    )

    lines = [
        "# GEC-CCP POD-DeepONet tuned result",
        "",
        f"Selected candidate: `{selected.candidate_id}` (interpolation validation only).",
        "",
        "## Selected configuration",
        "",
        f"- branch hidden: `{list(selected.hidden)}`; learning rate: `{selected.lr:g}`; AdamW + cosine",
        f"- POD: train-only, per-variable, centered, retained energy `{selected.energy_threshold}`; rank cap `{selected.rank}`",
        f"- coefficient loss weight: `{selected.coeff_loss_weight}`; relative coefficient scale floor: `{selected.coeff_std_floor_rel}`",
        f"- effective interpolation ranks: `{rank_by_lane['interp']}`",
        f"- effective PP0-stress ranks: `{rank_by_lane['extrap']}`",
        "- unchanged contract: PP0/Td/gamma/PA + struct_desc_v2 -> ne/ni/Te/phi; identity + train-only plasma z-score",
        "",
        "## Runtime",
        "",
        f"- four validation-screen candidates: `{tuning_seconds / 60.0:.1f} min`",
        f"- final dual-axis three-seed training: `{final_seconds / 60.0:.1f} min`",
        f"- total model training: `{(tuning_seconds + final_seconds) / 60.0:.1f} min`",
        "",
        "## Tuning",
        "",
        "| candidate | validation spatial objective (lower is better) | selected epoch |",
        "|---|---:|---:|",
    ]
    for row in sorted(tuning_rows, key=lambda item: float(item["validation_spatial_objective"])):
        lines.append(
            f"| {row['candidate_id']} | {float(row['validation_spatial_objective']):.6f} "
            f"| {int(row['selected_epoch'])} |"
        )
    lines.extend(
        [
            "",
            "## Final three-seed evaluation",
            "",
            "| metric | mean | std |",
            "|---|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(f"| {row['metric']} | {row['mean']:.6f} | {row['std']:.6f} |")
    lines.extend(
        [
            "",
            "## Same-benchmark comparison",
            "",
            "| model | validation spatial objective | interp test R² | PP0 stress test R² | dual R² |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in comparison_rows:
        lines.append(
            f"| {row['model']} ({row['validation_selection_objective_version']}) | {float(row['validation_selection_value_interp_mean']):.6f} ± "
            f"{float(row['validation_selection_value_interp_std']):.6f} | "
            f"{float(row['test_r2_plasma_mean_interp_mean']):.6f} ± "
            f"{float(row['test_r2_plasma_mean_interp_std']):.6f} | "
            f"{float(row['test_r2_plasma_mean_extrap_mean']):.6f} ± "
            f"{float(row['test_r2_plasma_mean_extrap_std']):.6f} | "
            f"{float(row['test_r2_plasma_mean_dual_mean']):.6f} ± "
            f"{float(row['test_r2_plasma_mean_dual_std']):.6f} |"
        )
    lines.extend(
        [
            "",
            validation_change,
            error_change,
            "",
            "![Model comparison](plots/model_comparison.png)",
            "",
            "![Tuning validation](plots/tuning_validation.png)",
            "",
            "![Validation learning history](plots/validation_learning_history.png)",
            "",
            "## Spatial truth / prediction / error",
            "",
            "[Representative fields for ne, ni, Te, and phi](evaluation/spatial_truth_pred_error/index.md)",
            "",
            "The candidate ranking above uses no test metric. Test results are read only in this final summary.",
            "",
        ]
    )
    (root / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = _parse_args()
    root = Path(args.root)
    if args.stage in {"prepare", "all"}:
        prepare_tuning(root)
    if args.stage in {"tune", "all"}:
        run_tuning(root)
    if args.stage in {"select", "all"}:
        selected = select_candidate(root)
        prepare_final(root, selected)
        print(f"[POD SELECTED] {selected.candidate_id}", flush=True)
    if args.stage in {"final", "all"}:
        run_final(root)
    if args.stage in {"summarize", "all"}:
        summarize_final(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
