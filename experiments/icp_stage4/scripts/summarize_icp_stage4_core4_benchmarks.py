"""Summarize verified Core4 results without loading raw fields or running inference again."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.foundation.run_frozen_task import execution_seconds
from experiments.icp_stage4.scripts.generate_icp_stage4_core4_benchmark_configs import (
    CORE_MODELS as GENERATED_MODELS, DEFAULT_MODELS, DEFAULT_OUT_ROOT, DEFAULT_RUN_ROOT, INDEX, config_path,
)
from experiments.icp_stage4.scripts.icp_stage4_protocol_reliability import assess_protocol_reliability
from plasma_surrogate.core.config import read_config
from scripts.compare_selected_models import evaluation_conditions, read_comparison_row


CORE_MODELS = (*GENERATED_MODELS, "u_no")


def _summary_row(*, size: str, leaderboard: Path, row: dict[str, str]) -> dict[str, str]:
    protocol = assess_protocol_reliability(leaderboard.parent, leaderboard_row=row)
    reliable = protocol["primary_metric_protocol_reliable"] == "true"
    if row.get("primary_metric_protocol_reliable", "true").lower() != "true":
        reliable = False
    return {
        "dataset_size": size, "model_id": row["model_id"],
        "status": "ok" if reliable else "unreliable_protocol",
        "primary_metric": row["primary_metric"], "primary_metric_value": row["primary_metric_value"],
        **row, **protocol,
        "primary_metric_reliable": str(reliable).lower(),
        "primary_metric_protocol_reliable": str(reliable).lower(),
        "scaler_fit_split": row.get("scaler_fit_split") or protocol["scaler_fit_split"],
        "leaderboard": str(leaderboard),
    }


def _density_rows(run: Path, summary: dict, metrics: dict, transforms: dict):
    """Report both regions independently, including undefined or incomplete metrics."""
    model = summary["model_id"]
    for split, scores in metrics.items():
        lane = run / "models" / model
        if split != "random":
            lane = lane / "eval_protocol" / split
        for name in ("ne", "ni"):
            values = {}
            issues = []
            for region, suffix, flags in (
                ("plasma", "_plasma", scores["validity_flags"]),
                ("full", "", scores["validity_flags_all"]),
            ):
                for key in ("rmse", "r2"):
                    value = scores[key + suffix].get(name)
                    column = f"{region}_float64_{key}"
                    if value is None or not math.isfinite(value):
                        reasons = flags["invalid_reasons"].get(name, [])
                        if key == "r2" and name in flags["undefined_r2_target_vars"]:
                            reasons = ["constant_truth"]
                        issues.append(f"{column}: {','.join(reasons) or 'unavailable'}")
                        value = None
                    values[column] = value
            yield {
                "dataset_size": summary["dataset_size"], "model_id": model,
                "eval_split": split, "status": "incomplete" if issues else "ok",
                "n_cases": scores["n_cases"], "var": name,
                "target_value_transform": transforms[name]["value_transform"],
                **values, "checkpoint": str(lane / "checkpoints"),
                "error": " | ".join(issues),
            }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", choices=tuple(INDEX), default=["smoke"])
    parser.add_argument("--models", nargs="+", choices=CORE_MODELS, default=list(DEFAULT_MODELS))
    parser.add_argument("--config-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--skip-density-aux", action="store_true")
    args = parser.parse_args()
    out = args.out_dir or args.run_root / "summary"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a fresh Core4 summary directory: {out}")
    summaries, density = [], []
    for size in args.sizes:
        reference = None
        for model in args.models:
            run = args.run_root.resolve() / size / model
            config = config_path(args.config_root, size, model)
            seconds = execution_seconds(run, config=config)
            leaderboard = run / "leaderboard.csv"
            raw = read_comparison_row(leaderboard, model)
            conditions, source, metrics = evaluation_conditions(leaderboard, raw, raw["primary_metric"])
            if source["evidence"] != "validated_retained_pairs":
                raise FileNotFoundError(f"Missing held-out test_predictions.npz under {run}")
            comparison = (conditions, source["objective_mode"], source["retained_truth"])
            if reference is None:
                reference = comparison
            elif comparison != reference:
                raise ValueError(f"Incompatible evaluation conditions, test truth or domains: {run}")
            row = _summary_row(size=size, leaderboard=leaderboard, row=raw)
            transforms = read_config(config)["preprocessing"]["scalers"]["target_transforms"]
            summaries.append({
                **row, "elapsed_seconds": seconds,
                "density_transform_ne": transforms["ne"]["value_transform"],
                "density_transform_ni": transforms["ni"]["value_transform"],
            })
            if not args.skip_density_aux:
                density.extend(_density_rows(run, row, metrics, transforms))
    _write_csv(out / "comparison_summary.csv", summaries)
    if density:
        _write_csv(out / "density_aux_metrics.csv", density)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
