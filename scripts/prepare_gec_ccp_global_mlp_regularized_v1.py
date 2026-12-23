#!/usr/bin/env python3
"""Prepare and select a validation-only regularized Global MLP study."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
from plasma_surrogate.core.config import read_config, write_config


SOURCE_CONFIG = Path("configs/experimental/gec_ccp_nn_operator_comparison_v1/seed_412/n78/global_mlp.yaml")
BASE_SPLIT = Path("configs/experimental/gec_ccp_global_mlp_regularized_v1/splits/interp_train_54_val11_test13.json")
ABLATION_SPLIT_ROOT = Path(
    "configs/experimental/gec_ccp_training_size_ablation_v1/splits"
)
CONFIG_ROOT = Path("configs/experimental/gec_ccp_global_mlp_regularized_v1")
RUN_ROOT = Path("runs/gec_ccp_global_mlp_regularized_v1")
TRAIN_SIZES = (54, 48, 36, 24)

# A compact search: first isolate width at the middle regularization level,
# then compare weak/strong regularization at the middle width.
CANDIDATES: tuple[dict[str, Any], ...] = (
    {
        "candidate_id": "w32_mid",
        "width": 32,
        "dropout": 0.05,
        "weight_decay": 3.0e-4,
        "ridge": 3.0e-3,
        "output_multiplier": 7.5,
    },
    {
        "candidate_id": "w40_mid",
        "width": 40,
        "dropout": 0.05,
        "weight_decay": 3.0e-4,
        "ridge": 3.0e-3,
        "output_multiplier": 7.5,
    },
    {
        "candidate_id": "w48_mid",
        "width": 48,
        "dropout": 0.05,
        "weight_decay": 3.0e-4,
        "ridge": 3.0e-3,
        "output_multiplier": 7.5,
    },
    {
        "candidate_id": "w40_weak",
        "width": 40,
        "dropout": 0.05,
        "weight_decay": 1.0e-4,
        "ridge": 1.0e-3,
        "output_multiplier": 10.0,
    },
    {
        "candidate_id": "w40_strong",
        "width": 40,
        "dropout": 0.05,
        "weight_decay": 1.0e-3,
        "ridge": 1.0e-2,
        "output_multiplier": 5.0,
    },
)


def _read_mapping(path: Path, *, yaml_file: bool = False) -> dict[str, Any]:
    if yaml_file:
        return read_config(path)
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise TypeError(f"expected mapping: {path}")
    return payload


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_config(path, payload, base_dir=REPOSITORY_ROOT)


def _split_path(train_size: int) -> Path:
    path = BASE_SPLIT if train_size == 54 else ABLATION_SPLIT_ROOT / f"interp_train_{train_size}_val11_test13.json"
    membership = _read_mapping(path)
    sizes = tuple(len(membership.get(key, [])) for key in ("train", "val", "test"))
    unique_cases = {cid for part in ("train", "val", "test") for cid in membership[part]}
    if sizes != (train_size, 11, 13) or len(unique_cases) != sum(sizes):
        raise ValueError(f"unexpected split sizes in {path}: {sizes}")
    return path


def _configured_payload(
    parameters: dict[str, Any],
    *,
    train_size: int,
    output_dir: Path,
    protocol_variant: str,
) -> dict[str, Any]:
    payload = _read_mapping(SOURCE_CONFIG, yaml_file=True)
    payload["run_dir"] = output_dir.as_posix()
    payload["eval"]["protocol_variant"] = protocol_variant
    payload["preprocessing"]["split"]["fixed_interp"] = {
        "path": _split_path(train_size).as_posix(),
        "allow_unassigned": True,
    }
    global_cfg = payload["models"]["global_mlp"]
    global_cfg["model_cfg"] = {
        "hidden": [int(parameters["width"]), int(parameters["width"])],
        "dropout": float(parameters["dropout"]),
        "weight_decay": float(parameters["weight_decay"]),
    }
    global_cfg["layer_lr_multiplier"]["output"] = float(parameters["output_multiplier"])
    global_cfg["output_head_refresh"]["ridge"] = float(parameters["ridge"])
    return payload


def prepare_tuning() -> None:
    _split_path(54)
    rows: list[dict[str, Any]] = []
    for params in CANDIDATES:
        candidate_id = str(params["candidate_id"])
        config_path = (
            CONFIG_ROOT / "tuning" / candidate_id / "seed_412" / "n54/global_mlp.yaml"
        )
        output_dir = RUN_ROOT / "tuning" / candidate_id / "n54" / "global_mlp"
        payload = _configured_payload(
            params,
            train_size=54,
            output_dir=output_dir,
            protocol_variant=f"global_mlp_regularized_v1_tuning_{candidate_id}_val_only",
        )
        _write_yaml(config_path, payload)
        rows.append({**params, "config": config_path.as_posix(), "output_dir": output_dir.as_posix()})
    manifest = CONFIG_ROOT / "tuning_candidates.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "selection_data": "validation only",
        "selection_metric": "validation_selection_value",
        "selection_direction": "minimize",
        "test_metrics_allowed_during_selection": False,
        "base_split": BASE_SPLIT.as_posix(),
        "source_config": SOURCE_CONFIG.as_posix(),
        "candidate_count": len(CANDIDATES),
        "fixed_items": {"dropout": 0.05, "epochs": 200, "seed": 412},
    }
    (CONFIG_ROOT / "tuning_protocol.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"prepared {len(rows)} validation-only candidates")


def select_validation_winner() -> dict[str, Any]:
    """Select without reading any test metric column from leaderboard files."""

    selection_rows: list[dict[str, Any]] = []
    by_id = {str(row["candidate_id"]): dict(row) for row in CANDIDATES}
    for candidate_id, params in by_id.items():
        leaderboard = RUN_ROOT / "tuning" / candidate_id / "n54" / "global_mlp" / "leaderboard.csv"
        with leaderboard.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            row = next(reader)
        # Intentional whitelist: test columns are not parsed or copied.
        reliable = str(row.get("validation_selection_reliable", "")).lower() == "true"
        value = float(row["validation_selection_value"])
        selected_epoch = int(float(row["validation_selected_epoch"]))
        selection_rows.append(
            {
                **params,
                "validation_selected_epoch": selected_epoch,
                "validation_selection_value": value,
                "validation_selection_reliable": reliable,
                "validation_selection_metric": row.get("validation_selection_metric", ""),
            }
        )
    eligible = [row for row in selection_rows if bool(row["validation_selection_reliable"])]
    if not eligible:
        raise RuntimeError("no reliable validation candidate")
    winner = min(eligible, key=lambda row: (float(row["validation_selection_value"]), str(row["candidate_id"])))
    selection_rows.sort(key=lambda row: (float(row["validation_selection_value"]), str(row["candidate_id"])))
    output = RUN_ROOT / "selection"
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "validation_only_selection.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selection_rows[0]))
        writer.writeheader()
        writer.writerows(selection_rows)
    winner_payload = {
        "selection_data": "validation only",
        "test_metrics_read": False,
        "selection_metric": "validation_selection_value",
        "selection_direction": "minimize",
        "winner": winner,
    }
    (output / "winner.json").write_text(
        json.dumps(winner_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(winner_payload, ensure_ascii=False, indent=2))
    return winner


def prepare_final() -> None:
    winner_path = RUN_ROOT / "selection" / "winner.json"
    winner_payload = _read_mapping(winner_path)
    winner = dict(winner_payload["winner"])
    rows: list[dict[str, Any]] = []
    for train_size in TRAIN_SIZES:
        config_path = (
            CONFIG_ROOT / "final/seed_412" / f"n{train_size}" / "global_mlp.yaml"
        )
        output_dir = RUN_ROOT / "final" / f"n{train_size}" / "global_mlp"
        payload = _configured_payload(
            winner,
            train_size=train_size,
            output_dir=output_dir,
            protocol_variant=f"global_mlp_regularized_v1_final_n{train_size}_seed412",
        )
        _write_yaml(config_path, payload)
        rows.append(
            {
                "train_size": train_size,
                "val_size": 11,
                "test_size": 13,
                "candidate_id": winner["candidate_id"],
                "width": winner["width"],
                "dropout": winner["dropout"],
                "weight_decay": winner["weight_decay"],
                "ridge": winner["ridge"],
                "output_multiplier": winner["output_multiplier"],
                "config": config_path.as_posix(),
                "output_dir": output_dir.as_posix(),
            }
        )
    manifest = CONFIG_ROOT / "final_configs.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"prepared final configs for sizes={TRAIN_SIZES} winner={winner['candidate_id']}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare-tuning", "select", "prepare-final"))
    return parser.parse_args()


def main() -> None:
    action = _parse_args().action
    if action == "prepare-tuning":
        prepare_tuning()
    elif action == "select":
        select_validation_winner()
    else:
        prepare_final()


if __name__ == "__main__":
    main()
