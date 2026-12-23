#!/usr/bin/env python3
"""Prepare a nested GEC-CCP training-size ablation with frozen val/test cases."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT))
from scripts.prepare_gec_ccp_nn_operator_comparison_v1_configs import MODELS, ADDITION_MODELS
from plasma_surrogate.core.config import read_config, write_config


CONDITION_COLUMNS = ("PP0", "Td", "gamma", "PA")
TRAIN_SIZES = (48, 36, 24)
BASE_SPLIT = Path("configs/experimental/gec_ccp_global_mlp_regularized_v1/splits/interp_train_54_val11_test13.json")
DATASET_INDEX = Path("data/outputs_merged_td_csv_periodic_ext0520_v2/index_78.csv")
SOURCE_CONFIGS = {
    model: Path("configs/experimental") / suite / "seed_412/n78" / f"{model}.yaml"
    for suite, models in (
        ("gec_ccp_nn_operator_comparison_v1", MODELS),
        ("gec_ccp_nn_operator_comparison_v2_single_run_additions", ADDITION_MODELS),
    )
    for model in models
}
DEFAULT_MODELS = ("ffno", "deeponet_pod", "global_mlp")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise TypeError(f"expected JSON mapping: {path}")
    return payload


def _dataset_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = {str(row["case_id"]): dict(row) for row in csv.DictReader(stream)}
    if not rows:
        raise ValueError(f"dataset index is empty: {path}")
    return rows


def _normalized_conditions(
    case_ids: list[str],
    rows: dict[str, dict[str, str]],
) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    raw = np.asarray(
        [[float(rows[case_id][column]) for column in CONDITION_COLUMNS] for case_id in case_ids],
        dtype=np.float64,
    )
    lower = raw.min(axis=0)
    upper = raw.max(axis=0)
    span = np.where(upper > lower, upper - lower, 1.0)
    normalized = (raw - lower) / span
    ranges = {
        column: (float(lower[idx]), float(upper[idx]))
        for idx, column in enumerate(CONDITION_COLUMNS)
    }
    return normalized, ranges


def _kennard_stone_order(case_ids: list[str], x: np.ndarray) -> list[str]:
    """Return a deterministic maximin ordering of the candidate conditions."""

    if len(case_ids) != int(x.shape[0]) or len(case_ids) < 2:
        raise ValueError("Kennard-Stone selection requires at least two aligned cases")
    delta = x[:, None, :] - x[None, :, :]
    distance = np.sqrt(np.sum(delta * delta, axis=2))
    upper_i, upper_j = np.triu_indices(len(case_ids), k=1)
    pair_dist = distance[upper_i, upper_j]
    max_dist = float(np.max(pair_dist))
    pair_candidates = [
        (str(case_ids[int(i)]), str(case_ids[int(j)]), int(i), int(j))
        for i, j, value in zip(upper_i, upper_j, pair_dist)
        if np.isclose(float(value), max_dist, rtol=0.0, atol=1.0e-12)
    ]
    _, _, first, second = min(pair_candidates)
    selected = [first, second]
    remaining = set(range(len(case_ids))) - set(selected)
    while remaining:
        scores = {
            idx: float(np.min(distance[idx, selected]))
            for idx in remaining
        }
        best_score = max(scores.values())
        tied = [
            idx for idx, score in scores.items()
            if np.isclose(score, best_score, rtol=0.0, atol=1.0e-12)
        ]
        chosen = min(tied, key=lambda idx: str(case_ids[idx]))
        selected.append(chosen)
        remaining.remove(chosen)
    return [str(case_ids[idx]) for idx in selected]


def _coverage_radius(full_x: np.ndarray, selected_indices: list[int]) -> float:
    selected = full_x[np.asarray(selected_indices, dtype=np.int64)]
    delta = full_x[:, None, :] - selected[None, :, :]
    distance = np.sqrt(np.sum(delta * delta, axis=2))
    return float(np.max(np.min(distance, axis=1)))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-root",
        type=Path,
        default=Path("configs/experimental/gec_ccp_training_size_ablation_v1"),
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs/gec_ccp_training_size_ablation_v1"),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=tuple(SOURCE_CONFIGS),
        default=list(DEFAULT_MODELS),
        help="Models whose n48/n36/n24 configs are generated.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    split = _read_json(BASE_SPLIT)
    base_train = [str(value) for value in split.get("train", [])]
    base_val = [str(value) for value in split.get("val", [])]
    base_test = [str(value) for value in split.get("test", [])]
    if (len(base_train), len(base_val), len(base_test)) != (54, 11, 13):
        raise ValueError(
            "expected production interpolation split sizes 54/11/13, got "
            f"{len(base_train)}/{len(base_val)}/{len(base_test)}"
        )
    if set(base_train) & set(base_val) or set(base_train) & set(base_test) or set(base_val) & set(base_test):
        raise ValueError("production interpolation split partitions overlap")

    rows = _dataset_rows(DATASET_INDEX)
    ordered_ids = sorted(base_train)
    x, ranges = _normalized_conditions(ordered_ids, rows)
    ranking = _kennard_stone_order(ordered_ids, x)
    index_by_case = {case_id: idx for idx, case_id in enumerate(ordered_ids)}

    split_dir = args.config_root / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    coverage_rows: list[dict[str, Any]] = []
    for train_size in TRAIN_SIZES:
        selected = ranking[:train_size]
        selected_indices = [index_by_case[case_id] for case_id in selected]
        membership = {"train": selected, "val": base_val, "test": base_test}
        split_path = split_dir / f"interp_train_{train_size}_val11_test13.json"
        split_path.write_text(
            json.dumps(membership, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        coverage_row: dict[str, Any] = {
            "train_size": train_size,
            "val_size": len(base_val),
            "test_size": len(base_test),
            "omitted_from_original_train": len(base_train) - train_size,
            "normalized_coverage_radius": _coverage_radius(x, selected_indices),
        }
        for column in CONDITION_COLUMNS:
            levels = sorted({float(rows[case_id][column]) for case_id in selected})
            coverage_row[f"{column}_levels"] = ";".join(f"{value:g}" for value in levels)
            coverage_row[f"{column}_level_count"] = len(levels)
        coverage_rows.append(coverage_row)

        for model in args.models:
            payload = read_config(SOURCE_CONFIGS[model])
            payload["run_dir"] = (args.run_root / f"n{train_size}" / model).as_posix()
            payload["eval"]["protocol_variant"] = f"{model}_gec_ccp_train_size_ablation_v1_n{train_size}_seed412"
            payload["preprocessing"]["split"]["fixed_interp"] = {
                "path": split_path.as_posix(),
                "allow_unassigned": True,
            }
            out_path = args.config_root / "seed_412" / f"n{train_size}" / f"{model}.yaml"
            write_config(out_path, payload, base_dir=REPOSITORY_ROOT)

    sampling_path = args.config_root / "sampling_manifest.csv"
    with sampling_path.open("w", encoding="utf-8", newline="") as stream:
        fieldnames = (
            "case_id",
            "maximin_rank",
            *CONDITION_COLUMNS,
            "selected_n48",
            "selected_n36",
            "selected_n24",
        )
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for rank, case_id in enumerate(ranking, start=1):
            writer.writerow(
                {
                    "case_id": case_id,
                    "maximin_rank": rank,
                    **{column: rows[case_id][column] for column in CONDITION_COLUMNS},
                    **{
                        f"selected_n{size}": rank <= size
                        for size in TRAIN_SIZES
                    },
                }
            )

    coverage_path = args.config_root / "coverage_summary.csv"
    with coverage_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(coverage_rows[0]))
        writer.writeheader()
        writer.writerows(coverage_rows)

    metadata = {
        "method": "deterministic Kennard-Stone maximin on min-max normalized conditions",
        "condition_columns": list(CONDITION_COLUMNS),
        "condition_ranges_in_original_train": {
            key: list(value) for key, value in ranges.items()
        },
        "nested_contract": "train24 subset train36 subset train48 subset original train54",
        "base_split": BASE_SPLIT.as_posix(),
        "dataset_index": DATASET_INDEX.as_posix(),
        "base_sizes": {"train": 54, "val": 11, "test": 13},
        "requested_train_sizes": list(TRAIN_SIZES),
        "seed": 412,
        "generated_models": list(args.models),
        "source_configs": {key: SOURCE_CONFIGS[key].as_posix() for key in args.models},
    }
    (args.config_root / "sampling_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(args.config_root)
    print(f"configs={len(TRAIN_SIZES) * len(args.models)} nested_sizes={TRAIN_SIZES}")


if __name__ == "__main__":
    main()
