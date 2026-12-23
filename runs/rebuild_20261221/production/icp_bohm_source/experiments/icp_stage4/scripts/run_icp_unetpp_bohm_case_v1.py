"""Run, resume, select, and materialize the ICP UNet++ Bohm study."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys
from typing import Any

from plasma_surrogate.benchmark.tuning_selection import require_validation_objective
from plasma_surrogate.core.config import read_config

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.icp_stage4.scripts.generate_icp_unetpp_bohm_case_v1 import (
    RECIPES, RUN_ROOT, config_path, make_config, write_configs, write_recipe,
)
from experiments.foundation.run_frozen_task import execution_seconds, fit_comparison


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=("smoke", "tuning", "select", "full", "optimize"), default=["smoke", "tuning", "select", "full", "optimize"])
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    return parser.parse_args()


def _validation_loss(run_dir: Path) -> float:
    with (run_dir / "leaderboard.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1 or rows[0].get("validation_selection_metric") != "val_loss":
        raise ValueError(f"Expected one validation loss at {run_dir}")
    row = rows[0]
    row["validation_selection_reliable"] = row["validation_selection_reliable"].lower() == "true"
    value, mode = require_validation_objective(row)
    if mode != "min":
        raise ValueError(f"Expected validation loss minimization at {run_dir}")
    return value


def _select(run_root: Path) -> None:
    rows: list[dict[str, Any]] = []
    for representation in ("dimension", "sdf"):
        for model in RECIPES:
            candidates: list[dict[str, Any]] = []
            for recipe in RECIPES[model]:
                run_dir = run_root / "tuning" / representation / model / recipe["recipe"]
                execution_seconds(run_dir, config=config_path(run_root, run_dir))
                candidates.append(
                    {
                        "representation": representation,
                        "model": model,
                        "recipe": recipe["recipe"],
                        "validation_selection_value": _validation_loss(run_dir),
                        "tuning_run": str(run_dir),
                    }
                )
            # min keeps declaration order for ties. Test quality is reserved for final reporting.
            winner = min(candidates, key=lambda row: row["validation_selection_value"])
            rows.extend([{**row, "selected": row is winner} for row in candidates])
            recipe = next(item for item in RECIPES[model] if item["recipe"] == winner["recipe"])
            full_cfg = make_config(representation=representation, model=model, recipe=recipe,
                                   stage="full", run_root=run_root)
            write_recipe(run_root, full_cfg)
    with (run_root / "selection.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _selected_full_runs(run_root: Path) -> dict[tuple[str, str], Path]:
    selection = run_root / "selection.csv"
    if not selection.is_file():
        raise FileNotFoundError("selection.csv is required; run the select stage first")
    with selection.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if str(row["selected"]).lower() == "true"]
    if len(rows) != 2 * len(RECIPES) or {(row["representation"], row["model"]) for row in rows} != {
        (rep, model) for rep in ("dimension", "sdf") for model in RECIPES
    }:
        raise ValueError("Expected one selected recipe per model and representation")
    return {
        (row["representation"], row["model"]):
        run_root / "full" / row["representation"] / row["model"] / row["recipe"]
        for row in rows
    }


def _optimize(run_root: Path) -> None:
    runs = _selected_full_runs(run_root)
    for run in runs.values():
        execution_seconds(run, config=config_path(run_root, run))
    script = ROOT / "experiments/icp_stage4/scripts/optimize_bohm_flux_hybrid_cmaes_lbfgs_v1.py"
    common = [
        sys.executable, str(script),
        "--wafer-layers", "10", "--radial-min", "0", "--radial-max", "20",
        "--radial-bins", "200", "--radial-binning", "uniform_radius",
        "--cma-sigma", "1.6", "--lbfgs-steps-per-stage", "20", "--lbfgs-lr", "0.3",
    ]
    for model in RECIPES:
        for representation, seed, coils in (
            ("dimension", 411, [2, 3, 4, 5, 6]),
            ("dimension", 823, [2, 3, 4, 5, 6]),
            ("sdf", 411, [2, 3, 4, 5, 6]),
            ("sdf", 823, [3, 4, 5, 6]),
            ("sdf", 1237, [3, 4, 5, 6]),
        ):
            out_dir = run_root / "optimization" / model / representation / f"seed_{seed}"
            optimizer_representation = "union_sdf" if representation == "sdf" else "dimension"
            done = out_dir / optimizer_representation / "icp_validation_manifest.csv"
            if done.is_file():
                continue
            args = common + [
                "--out-dir", str(out_dir), "--seed", str(seed),
                "--coil-counts", *[str(v) for v in coils],
                "--representations", optimizer_representation,
                "--dimension-run", str(runs[("dimension", model)]),
                "--sdf-run", str(runs[("sdf", model)]),
                "--population-size", "48", "--cma-generations", "35",
                "--cma-restarts", "4", "--lbfgs-candidates", "6",
            ]
            if representation == "sdf":
                args += [
                    "--enable-size-slope", "--budget-reference-coils", "2",
                    "--population-growth-per-coil", "8", "--generation-growth-per-coil", "10",
                    "--restart-growth-per-coil", "1", "--lbfgs-growth-per-coil", "1",
                ]
            subprocess.run(args, cwd=ROOT, check=True)


def main() -> None:
    args = _args()
    root = args.run_root.resolve()
    configs = write_configs(root) if {"smoke", "tuning"}.intersection(args.stages) else []
    for stage in args.stages:
        if stage in {"smoke", "tuning"}:
            for config in configs:
                if config.is_relative_to(root / "configs" / stage):
                    fit_comparison(config, Path(read_config(config)["run_dir"]))
        elif stage == "full":
            for run in _selected_full_runs(root).values():
                fit_comparison(config_path(root, run), run)
        elif stage == "select":
            _select(root)
        elif stage == "optimize":
            _optimize(root)


if __name__ == "__main__":
    main()
