"""Warm-start, validate, and run target-aware SDF-UNO retraining v14.

All outputs are isolated under ``runs/icp_sdf_bohm_retraining_v14``.  The
left/equal/right COMSOL cases are never read here; model selection uses only
the frozen structure-holdout validation split from the training dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.icp_stage4.scripts.run_icp_axisymmetric_operator_case_v1 import (  # noqa: E402
    SOURCES,
    _family_cfg,
)


CONFIG_ROOT = ROOT / "configs/experimental/icp_stage4/generated_sdf_bohm_retraining_v14"
RUN_ROOT = ROOT / "runs/icp_sdf_bohm_retraining_v14"
BASE_WEIGHTS = (
    ROOT
    / "runs/icp_axisymmetric_operator_case_v1/final/union_sdf/u_no/seed_1237"
    / "models/u_no/eval_protocol/structure_holdout/checkpoints/weights.npz"
)
SEED = 1237
RECIPES: dict[str, dict[str, Any]] = {
    "bohm_s4": {
        "native_scale": 4,
        "gradient_weight": 0.0,
        "multiscale_weight": 0.0,
    },
    "bohm_te_spatial_s4": {
        "native_scale": 4,
        "gradient_weight": 0.02,
        "multiscale_weight": 0.02,
    },
    "bohm_te_spatial_s2": {
        "native_scale": 2,
        "gradient_weight": 0.02,
        "multiscale_weight": 0.02,
    },
}


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("generate", "screen", "select", "full", "all"), default="generate")
    parser.add_argument("--screen-epochs", type=int, default=6)
    parser.add_argument("--full-epochs", type=int, default=30)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _make_config(*, recipe_name: str, stage: str, epochs: int, output_dir: Path) -> dict[str, Any]:
    recipe = RECIPES[recipe_name]
    base = yaml.safe_load(SOURCES["union_sdf"].read_text(encoding="utf-8"))
    cfg = _family_cfg(
        base,
        model="u_no",
        candidate=2,
        epochs=int(epochs),
        seed=SEED,
        output_dir=output_dir,
    )
    bench = cfg["benchmark"]
    family = bench["train"]["u_no"]
    family["initial_weights_path"] = BASE_WEIGHTS.as_posix()
    family["epochs"] = int(epochs)
    family["lr"] = 2.0e-5
    family["optimizer"].update({"lr": 2.0e-5, "schedule": "cosine", "warmup_epochs": 0})
    family["model_cfg"]["operator_response_cfg"]["native_scale"] = int(recipe["native_scale"])
    family["selection"] = {
        "mode": "best_val_loss",
        "eval_every_n_epochs": 1,
        "warmup_epochs": 0,
    }

    supervised = bench["train"]["loss"]["supervised"]
    supervised["derived_qoi"] = {
        "bohm_wafer_profile": {
            "enabled": True,
            "weight": 0.25,
            "wafer_layers": 10,
            "huber_delta": 0.20,
            "flux_floor": 1.0,
            "ion_density_key": "ni",
            "temperature_key": "Te",
        }
    }
    supervised["spatial"] = {
        "targets": ["Te"],
        "gradient_weight": float(recipe["gradient_weight"]),
        "gradient_normalization": "target_rms",
        "gradient_epsilon": 0.05,
        "multiscale_weight": float(recipe["multiscale_weight"]),
        "multiscale_scales": [2, 4],
    }
    bench["eval"]["protocol_variant"] = f"sdf_bohm_retraining_v14_{stage}_{recipe_name}"
    bench["metadata"].update(
        {
            "study": "icp_sdf_bohm_retraining_v14",
            "stage": stage,
            "recipe": recipe_name,
            "warm_start_checkpoint": BASE_WEIGHTS.as_posix(),
            "selection_data": "structure_holdout_validation_only",
            "external_comsol_used_for_selection": False,
            "bohm_wafer_layers": 10,
            "bohm_profile_loss": "log_huber_radial_profile",
            "temperature_spatial_loss": bool(
                float(recipe["gradient_weight"]) > 0.0 or float(recipe["multiscale_weight"]) > 0.0
            ),
        }
    )
    return cfg


def _write_config(path: Path, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")


def generate(
    *,
    screen_epochs: int,
    full_epochs: int,
    selected: str | None = None,
    screen_label: str = "screen",
) -> dict[str, str]:
    manifest: dict[str, str] = {}
    for recipe_name in RECIPES:
        path = CONFIG_ROOT / screen_label / f"{recipe_name}.yaml"
        output = RUN_ROOT / screen_label / recipe_name
        _write_config(
            path,
            _make_config(recipe_name=recipe_name, stage=screen_label, epochs=screen_epochs, output_dir=output),
        )
        manifest[f"{screen_label}:{recipe_name}"] = path.as_posix()
    if selected is not None:
        path = CONFIG_ROOT / "full" / f"{selected}.yaml"
        output = RUN_ROOT / "full" / selected
        _write_config(
            path,
            _make_config(recipe_name=selected, stage="full", epochs=full_epochs, output_dir=output),
        )
        manifest[f"full:{selected}"] = path.as_posix()
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    (CONFIG_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _run(config: Path, *, force: bool) -> None:
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    output = Path(str(cfg["benchmark"]["output_dir"]))
    if not output.is_absolute():
        output = ROOT / output
    if (output / "leaderboard.csv").is_file() and not force:
        print(f"[skip] {output}", flush=True)
        return
    env = dict(os.environ)
    started = time.time()
    subprocess.run(
        [str(ROOT / ".venv-torch/Scripts/plasma-surrogate.exe"), "benchmark", "run", "--config", str(config)],
        cwd=ROOT,
        env=env,
        check=True,
    )
    print(f"[complete] {output} seconds={time.time() - started:.1f}", flush=True)


def _screen_score(recipe_name: str) -> tuple[float, float, int]:
    metrics = (
        RUN_ROOT
        / "screen"
        / recipe_name
        / "models/u_no/eval_protocol/structure_holdout/train/scalars/metrics.csv"
    )
    with metrics.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    key = "val_loss_supervised_qoi_bohm_wafer_profile"
    usable = []
    for row in rows:
        try:
            usable.append((float(row[key]), float(row["val_data_loss"]), int(float(row["epoch"]))))
        except (KeyError, TypeError, ValueError):
            continue
    if not usable:
        raise RuntimeError(f"no validation Bohm metric in {metrics}")
    return min(usable)


def select() -> str:
    rows = []
    for recipe_name in RECIPES:
        qoi, data, epoch = _screen_score(recipe_name)
        rows.append(
            {
                "recipe": recipe_name,
                "min_val_bohm_profile_loss": qoi,
                "val_data_loss_at_min_bohm": data,
                "epoch_at_min_bohm": epoch,
            }
        )
    rows.sort(key=lambda row: (row["min_val_bohm_profile_loss"], row["val_data_loss_at_min_bohm"], row["recipe"]))
    for index, row in enumerate(rows):
        row["selected"] = index == 0
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    with (RUN_ROOT / "selection.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RUN_ROOT / "selection.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    winner = str(rows[0]["recipe"])
    print(json.dumps({"selected": winner, "screening": rows}, indent=2), flush=True)
    return winner


def _selected_from_disk() -> str:
    path = RUN_ROOT / "selection.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    return str(next(row["recipe"] for row in rows if bool(row["selected"])))


def main() -> None:
    args = _args()
    screen_epochs = 1 if args.smoke else max(1, int(args.screen_epochs))
    full_epochs = 2 if args.smoke else max(1, int(args.full_epochs))
    screen_label = "smoke" if args.smoke else "screen"
    generate(screen_epochs=screen_epochs, full_epochs=full_epochs, screen_label=screen_label)
    if args.stage == "generate":
        print(CONFIG_ROOT / "manifest.json")
        return
    if args.stage in {"screen", "all"}:
        for recipe_name in RECIPES:
            _run(CONFIG_ROOT / screen_label / f"{recipe_name}.yaml", force=bool(args.force))
        if args.stage == "screen":
            return
    if args.stage in {"select", "all"}:
        winner = select()
    else:
        winner = _selected_from_disk()
    generate(
        screen_epochs=screen_epochs,
        full_epochs=full_epochs,
        selected=winner,
        screen_label=screen_label,
    )
    if args.stage in {"full", "all"}:
        _run(CONFIG_ROOT / "full" / f"{winner}.yaml", force=bool(args.force))


if __name__ == "__main__":
    main()
