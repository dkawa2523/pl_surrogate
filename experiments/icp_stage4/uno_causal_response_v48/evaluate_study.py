#!/usr/bin/env python
"""Run frozen-unknown inference and aggregate v48 across three seeds."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MANIFEST = HERE / "configs/manifest_final.json"
REPORT = ROOT / "reports/icp_conference_materials/icp_uno_causal_response_v48"
FAMILIES = ("unknown_gap_topology", "unseen_rank_height_size", "coupled_transform")
CASE_METRICS = ("ne_rel_l2_pct", "ni_rel_l2_pct", "Te_rel_l2_pct", "phi_rel_l2_pct", "bohm_profile_rel_l2_pct")
RESPONSE_METRICS = (
    "ni_delta_rel_l2_pct",
    "ni_delta_cosine",
    "ni_delta_gain",
    "bohm_delta_rel_l2_pct",
    "bohm_delta_cosine",
    "bohm_delta_gain",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run_workers(manifest: list[dict[str, Any]], batch_size: int) -> None:
    python = ROOT / ".venv-torch/Scripts/python.exe"
    worker = HERE / "evaluate_one.py"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    for item in manifest:
        out = REPORT / "per_run" / item["variant"] / f"seed_{item['seed']}"
        if (out / "case_metrics_unknown75.csv").is_file():
            print(f"SKIP evaluated {item['variant']} seed={item['seed']}", flush=True)
            continue
        command = [
            str(python),
            str(worker),
            "--variant",
            str(item["variant"]),
            "--seed",
            str(item["seed"]),
            "--run",
            str(ROOT / item["run"]),
            "--out-dir",
            str(out),
            "--batch-size",
            str(max(1, int(batch_size))),
        ]
        subprocess.run(command, cwd=ROOT, env=env, check=True)


def _aggregate(manifest: list[dict[str, Any]]) -> dict[str, Any]:
    case_rows: list[dict[str, str]] = []
    response_rows: list[dict[str, str]] = []
    for item in manifest:
        base = REPORT / "per_run" / item["variant"] / f"seed_{item['seed']}"
        case_rows.extend(_read_csv(base / "case_metrics_unknown75.csv"))
        response_rows.extend(_read_csv(base / "structural_response_metrics_unknown75.csv"))
    _write_csv(REPORT / "case_metrics_unknown75_all_seeds.csv", case_rows)
    _write_csv(REPORT / "structural_response_metrics_unknown75_all_seeds.csv", response_rows)
    seed_summary: list[dict[str, Any]] = []
    model_summary: list[dict[str, Any]] = []
    variants = list(dict.fromkeys(str(item["variant"]) for item in manifest))
    for source, rows, metrics in (
        ("case", case_rows, CASE_METRICS),
        ("response", response_rows, RESPONSE_METRICS),
    ):
        for variant in variants:
            for family in (*FAMILIES, "all_unknown"):
                for metric in metrics:
                    by_seed: dict[int, float] = {}
                    for seed in (411, 823, 1237):
                        values = np.asarray(
                            [
                                float(row[metric])
                                for row in rows
                                if row["model"] == variant
                                and int(row["seed"]) == seed
                                and (family == "all_unknown" or row["layout_kind"] == family)
                                and np.isfinite(float(row[metric]))
                            ],
                            dtype=np.float64,
                        )
                        if values.size == 0:
                            continue
                        by_seed[seed] = float(np.median(values))
                        seed_summary.append(
                            {
                                "source": source,
                                "model": variant,
                                "seed": seed,
                                "layout_kind": family,
                                "metric": metric,
                                "case_count": int(values.size),
                                "case_median": float(np.median(values)),
                                "case_p90": float(np.quantile(values, 0.90)),
                            }
                        )
                    if len(by_seed) == 3:
                        seed_values = np.asarray(list(by_seed.values()), dtype=np.float64)
                        model_summary.append(
                            {
                                "source": source,
                                "model": variant,
                                "layout_kind": family,
                                "metric": metric,
                                "seed_count": 3,
                                "seed_median_of_case_medians": float(np.median(seed_values)),
                                "seed_min_of_case_medians": float(np.min(seed_values)),
                                "seed_max_of_case_medians": float(np.max(seed_values)),
                            }
                        )
    _write_csv(REPORT / "per_seed_summary.csv", seed_summary)
    _write_csv(REPORT / "three_seed_summary.csv", model_summary)

    paired: list[dict[str, Any]] = []
    for rows, metrics, source in ((case_rows, CASE_METRICS, "case"), (response_rows, RESPONSE_METRICS, "response")):
        lookup = {
            (row["model"], int(row["seed"]), row["case_id"]): row
            for row in rows
        }
        for reference in ("D0_formal_dimension", "E0_formal_sdf"):
            for variant in variants:
                if variant == reference:
                    continue
                for metric in metrics:
                    seed_effects = []
                    seed_wins = []
                    for seed in (411, 823, 1237):
                        ids = sorted(
                            case_id
                            for model, row_seed, case_id in lookup
                            if model == variant
                            and row_seed == seed
                            and (reference, seed, case_id) in lookup
                        )
                        effects = np.asarray(
                            [float(lookup[(variant, seed, case_id)][metric]) - float(lookup[(reference, seed, case_id)][metric]) for case_id in ids],
                            dtype=np.float64,
                        )
                        finite = np.isfinite(effects)
                        if not np.any(finite):
                            continue
                        effect = float(np.median(effects[finite]))
                        seed_effects.append(effect)
                        # Lower is better for errors.  Cosine/gain are retained
                        # as descriptive metrics and do not use this win rate.
                        if "rel_l2" in metric:
                            seed_wins.append(float(100.0 * np.mean(effects[finite] < 0.0)))
                    if len(seed_effects) == 3:
                        paired.append(
                            {
                                "source": source,
                                "model": variant,
                                "reference": reference,
                                "metric": metric,
                                "seed_count": 3,
                                "seed_median_paired_case_effect": float(np.median(seed_effects)),
                                "seed_min_paired_case_effect": float(np.min(seed_effects)),
                                "seed_max_paired_case_effect": float(np.max(seed_effects)),
                                "seed_median_case_win_rate_pct": float(np.median(seed_wins)) if seed_wins else "",
                            }
                        )
    _write_csv(REPORT / "paired_effects_three_seed.csv", paired)
    audit = {
        "schema": "icp-v48-three-seed-evaluation-v1",
        "models": variants,
        "seeds": [411, 823, 1237],
        "case_rows": len(case_rows),
        "response_rows": len(response_rows),
        "expected_each": len(variants) * 3 * 75,
        "statistical_unit": "seed; per-case metrics are paired within seed",
        "complete": len(case_rows) == len(variants) * 3 * 75 and len(response_rows) == len(variants) * 3 * 75,
    }
    (REPORT / "evaluation_contract.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("infer", "aggregate", "all"), default="all")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    incomplete = [item for item in manifest if not (ROOT / item["run"] / "leaderboard.csv").is_file()]
    if incomplete:
        print(json.dumps({"status": "training_incomplete", "remaining": incomplete}, indent=2))
        return 3
    if args.stage in {"infer", "all"}:
        _run_workers(manifest, args.batch_size)
    if args.stage in {"aggregate", "all"}:
        audit = _aggregate(manifest)
        print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
