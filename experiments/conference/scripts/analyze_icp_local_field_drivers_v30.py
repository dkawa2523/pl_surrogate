#!/usr/bin/env python3
"""Diagnose why the v29 local-field SDF pilot improved external response.

The analysis is read-only with respect to model/data state.  It performs
inference interventions on the already-trained three-seed v29 ensemble and
does not fit, tune, or select a model with the locked external COMSOL cases.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
V29_PATH = ROOT / "experiments/conference/scripts/run_icp_local_field_operator_v29.py"
OUT = ROOT / "reports/icp_conference_materials/uno_local_field_drivers_v30"
SEEDS = (411, 823, 1237)
CASES = ("left", "anchor", "right")


def _load_v29() -> Any:
    spec = importlib.util.spec_from_file_location("icp_v29_driver_module", V29_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {V29_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.dot(first.ravel(), second.ravel()) / max(denominator, 1.0e-30))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    v29 = _load_v29()
    device = v29._device()
    with np.load(v29.LOCKED_SOURCE, allow_pickle=False) as locked:
        truth = np.asarray(locked["comsol_wafer_profiles"], dtype=np.float64)

    stage_names = ("coil", "vacuum", "common", "aphi", "pabs", "profile", "flux")
    stage_by_seed: dict[str, list[np.ndarray]] = {stage: [] for stage in stage_names}
    mode_by_seed: dict[str, list[np.ndarray]] = {
        mode: [] for mode in ("both", "vacuum_only", "coil_only", "neither")
    }

    for seed in SEEDS:
        model, payload = v29._restore(v29.RUN_ROOT / f"seed_{seed}/best.pt", device)
        state = {key: np.asarray(value) for key, value in payload["normalization"].items()}
        coils, counts, condition, vacuum, _ = v29._external_raw_inputs(state)
        coils_t = torch.from_numpy(coils).to(device)
        counts_t = torch.from_numpy(counts).to(device)
        condition_t = torch.from_numpy(condition).to(device)
        vacuum_t = torch.from_numpy(vacuum).to(device)

        with torch.no_grad():
            output = model(coils_t, counts_t, condition_t, vacuum_t)
            coil_field = model.coils(coils_t, counts_t)
        for stage, values in (
            ("coil", coil_field), ("vacuum", vacuum_t), ("common", output["common"]),
            ("aphi", output["aphi"]), ("pabs", output["pabs"]), ("profile", output["profile"]),
        ):
            stage_by_seed[stage].append(values.detach().cpu().numpy())
        _, _, flux = v29.v25._decode_profile(output["profile"].cpu().numpy(), condition, state)
        stage_by_seed["flux"].append(flux)

        modes = {
            "both": (coils_t, vacuum_t),
            "vacuum_only": (coils_t[1:2].repeat(3, 1, 1, 1, 1), vacuum_t),
            "coil_only": (coils_t, vacuum_t[1:2].repeat(3, 1, 1, 1)),
            "neither": (
                coils_t[1:2].repeat(3, 1, 1, 1, 1),
                vacuum_t[1:2].repeat(3, 1, 1, 1),
            ),
        }
        for mode, (coils_used, vacuum_used) in modes.items():
            with torch.no_grad():
                intervened = model(coils_used, counts_t, condition_t, vacuum_used)
            _, _, intervened_flux = v29.v25._decode_profile(
                intervened["profile"].cpu().numpy(), condition, state
            )
            mode_by_seed[mode].append(intervened_flux)

    stages = {key: np.mean(np.asarray(values), axis=0) for key, values in stage_by_seed.items()}
    modes = {key: np.mean(np.asarray(values), axis=0) for key, values in mode_by_seed.items()}

    stage_rows: list[dict[str, Any]] = []
    for stage in stage_names:
        for index, case in ((0, "left"), (2, "right")):
            values = stages[stage]
            stage_rows.append({
                "stage": stage,
                "case": case,
                "response_relative_anchor_pct": float(
                    100.0 * np.linalg.norm(values[index] - values[1])
                    / max(np.linalg.norm(values[1]), 1.0e-30)
                ),
            })
    for index, case in ((0, "left"), (2, "right")):
        stage_rows.append({
            "stage": "comsol_flux",
            "case": case,
            "response_relative_anchor_pct": float(
                100.0 * np.linalg.norm(truth[index] - truth[1])
                / max(np.linalg.norm(truth[1]), 1.0e-30)
            ),
        })

    intervention_rows: list[dict[str, Any]] = []
    full = modes["both"]
    for mode, prediction in modes.items():
        errors = 100.0 * np.linalg.norm(prediction - truth, axis=1) / np.linalg.norm(truth, axis=1)
        for index, case in enumerate(CASES):
            if case == "anchor":
                ratio = 0.0
                direction = 0.0
                full_fraction = 0.0
            else:
                pred_delta = prediction[index] - prediction[1]
                truth_delta = truth[index] - truth[1]
                full_delta = full[index] - full[1]
                ratio = float(np.linalg.norm(pred_delta) / max(np.linalg.norm(truth_delta), 1.0e-30))
                direction = _cosine(pred_delta, truth_delta)
                full_fraction = float(np.linalg.norm(pred_delta) / max(np.linalg.norm(full_delta), 1.0e-30))
            intervention_rows.append({
                "mode": mode,
                "case": case,
                "relative_l2_error_pct": float(errors[index]),
                "response_norm_ratio_pred_over_comsol": ratio,
                "response_direction_cosine": direction,
                "response_norm_fraction_of_full_v29": full_fraction,
            })

    decomposition_rows: list[dict[str, Any]] = []
    for index, case in ((0, "left"), (2, "right")):
        pred_delta = full[index] - full[1]
        truth_delta = truth[index] - truth[1]
        alpha = float(np.dot(pred_delta, truth_delta) / max(np.dot(pred_delta, pred_delta), 1.0e-30))
        candidates = {
            "actual_v29": full[index],
            "truth_anchor_plus_v29_delta": truth[1] + pred_delta,
            "v29_anchor_plus_truth_delta": full[1] + truth_delta,
            "v29_anchor_plus_scaled_v29_delta": full[1] + alpha * pred_delta,
        }
        for scenario, values in candidates.items():
            decomposition_rows.append({
                "case": case,
                "scenario": scenario,
                "relative_l2_error_pct": float(
                    100.0 * np.linalg.norm(values - truth[index]) / np.linalg.norm(truth[index])
                ),
                "best_delta_scale": alpha,
            })

    OUT.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT / "stage_response.csv", stage_rows)
    _write_csv(OUT / "input_intervention.csv", intervention_rows)
    _write_csv(OUT / "error_decomposition.csv", decomposition_rows)
    result = {
        "schema": "icp_local_field_driver_diagnostics_v30",
        "seeds": list(SEEDS),
        "new_training": False,
        "external_used_for_model_selection": False,
        "stage_response": stage_rows,
        "input_intervention": intervention_rows,
        "error_decomposition": decomposition_rows,
        "verified_findings": {
            "vacuum_only_fraction_of_full_left": next(
                row["response_norm_fraction_of_full_v29"] for row in intervention_rows
                if row["mode"] == "vacuum_only" and row["case"] == "left"
            ),
            "vacuum_only_fraction_of_full_right": next(
                row["response_norm_fraction_of_full_v29"] for row in intervention_rows
                if row["mode"] == "vacuum_only" and row["case"] == "right"
            ),
            "coil_only_fraction_of_full_left": next(
                row["response_norm_fraction_of_full_v29"] for row in intervention_rows
                if row["mode"] == "coil_only" and row["case"] == "left"
            ),
            "coil_only_fraction_of_full_right": next(
                row["response_norm_fraction_of_full_v29"] for row in intervention_rows
                if row["mode"] == "coil_only" and row["case"] == "right"
            ),
        },
    }
    (OUT / "driver_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["verified_findings"], indent=2), flush=True)


if __name__ == "__main__":
    main()
