#!/usr/bin/env python3
"""Diagnose where unseen coil-height response is attenuated in frozen v29.

This is an isolated read-only model diagnostic.  It does not train, select, or
modify a surrogate.  Existing height-gradient COMSOL profiles are used only to
measure the already-frozen response.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import prepare_icp_uno_gradient_geometry_inference_v32 as height_v34  # noqa: E402
from experiments.conference.scripts import run_icp_local_field_operator_v29 as v29  # noqa: E402
from experiments.conference.scripts import run_icp_two_route_accuracy_v25 as v25  # noqa: E402


OUT = ROOT / "reports/icp_conference_materials/uno_height_em_bottleneck_review_v39"
TRUTH_PATH = ROOT / "reports/icp_conference_materials/uno_local_field_height_gradient_levels_v34/comparison_arrays.npz"
SEEDS = (411, 823, 1237)
CASES = ("anchor", "height_gradient_mild", "height_gradient")
MODES = ("both", "vacuum_only", "sdf_only", "neither")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _relative_change(values: np.ndarray, index: int) -> float:
    anchor = np.asarray(values[0], dtype=np.float64)
    delta = np.asarray(values[index], dtype=np.float64) - anchor
    return 100.0 * float(np.linalg.norm(delta)) / max(float(np.linalg.norm(anchor)), 1.0e-30)


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    lhs = np.asarray(first, dtype=np.float64).ravel()
    rhs = np.asarray(second, dtype=np.float64).ravel()
    return float(np.dot(lhs, rhs) / max(float(np.linalg.norm(lhs) * np.linalg.norm(rhs)), 1.0e-30))


@torch.no_grad()
def main() -> None:
    device = v29._device()
    stored: dict[str, dict[str, list[np.ndarray]]] = {
        mode: {stage: [] for stage in ("vacuum", "coil", "common", "aphi", "pabs", "profile", "flux")}
        for mode in MODES
    }
    skip_rows: list[dict[str, Any]] = []

    for seed in SEEDS:
        checkpoint = v29.RUN_ROOT / f"seed_{seed}/best.pt"
        model, payload = v29._restore(checkpoint, device)
        state = {key: np.asarray(value) for key, value in payload["normalization"].items()}
        coils, counts, condition, vacuum, _, _ = height_v34._raw_inputs(state)
        tensors = {
            "coils": torch.from_numpy(coils).to(device),
            "counts": torch.from_numpy(counts).to(device),
            "condition": torch.from_numpy(condition).to(device),
            "vacuum": torch.from_numpy(vacuum).to(device),
        }

        weight = model.aphi_skip.weight.detach().cpu().numpy()[:, :, 0, 0]
        skip_rows.append(
            {
                "seed": seed,
                "vacuum_weight_frobenius": float(np.linalg.norm(weight[:, :4])),
                "condition_weight_frobenius": float(np.linalg.norm(weight[:, 4:20])),
                "coordinate_weight_frobenius": float(np.linalg.norm(weight[:, 20:22])),
            }
        )

        for mode in MODES:
            use_coils = tensors["coils"] if mode in {"both", "sdf_only"} else tensors["coils"][:1].expand_as(tensors["coils"])
            use_vacuum = tensors["vacuum"] if mode in {"both", "vacuum_only"} else tensors["vacuum"][:1].expand_as(tensors["vacuum"])
            coil_field = model.coils(use_coils, tensors["counts"])
            output = model(use_coils, tensors["counts"], tensors["condition"], use_vacuum)
            _, _, flux = v25._decode_profile(output["profile"].cpu().numpy(), condition, state)
            values = {
                "vacuum": use_vacuum.cpu().numpy(),
                "coil": coil_field.cpu().numpy(),
                "common": output["common"].cpu().numpy(),
                "aphi": output["aphi"].cpu().numpy(),
                "pabs": output["pabs"].cpu().numpy(),
                "profile": output["profile"].cpu().numpy(),
                "flux": np.asarray(flux, dtype=np.float64),
            }
            for stage, value in values.items():
                stored[mode][stage].append(np.asarray(value))

    ensemble = {
        mode: {stage: np.mean(np.asarray(seed_values, dtype=np.float64), axis=0) for stage, seed_values in stages.items()}
        for mode, stages in stored.items()
    }
    with np.load(TRUTH_PATH, allow_pickle=False) as pack:
        truth = np.asarray(pack["comsol"], dtype=np.float64)

    stage_rows: list[dict[str, Any]] = []
    for mode in MODES:
        for stage, values in ensemble[mode].items():
            for index, case in enumerate(CASES[1:], start=1):
                stage_rows.append(
                    {
                        "mode": mode,
                        "stage": stage,
                        "case": case,
                        "response_relative_anchor_pct": _relative_change(values, index),
                    }
                )

    response_rows: list[dict[str, Any]] = []
    full = ensemble["both"]["flux"]
    for mode in MODES:
        prediction = ensemble[mode]["flux"]
        for index, case in enumerate(CASES[1:], start=1):
            pred_delta = prediction[index] - prediction[0]
            full_delta = full[index] - full[0]
            truth_delta = truth[index] - truth[0]
            response_rows.append(
                {
                    "mode": mode,
                    "case": case,
                    "profile_relative_l2_error_pct": 100.0 * float(np.linalg.norm(prediction[index] - truth[index])) / max(float(np.linalg.norm(truth[index])), 1.0e-30),
                    "response_gain_vs_comsol": float(np.linalg.norm(pred_delta)) / max(float(np.linalg.norm(truth_delta)), 1.0e-30),
                    "direction_cosine_vs_comsol": _cosine(pred_delta, truth_delta),
                    "response_fraction_of_full_v29": float(np.linalg.norm(pred_delta)) / max(float(np.linalg.norm(full_delta)), 1.0e-30),
                }
            )

    summary = {
        "schema": "icp_height_em_bottleneck_review_v39",
        "training_or_checkpoint_selection": False,
        "seeds": list(SEEDS),
        "cases": list(CASES),
        "external_height_comsol_used_only_for_frozen_evaluation": True,
        "stage_response": stage_rows,
        "input_intervention": response_rows,
        "aphi_skip_weight_norms": skip_rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT / "height_stage_response.csv", stage_rows)
    _write_csv(OUT / "height_input_intervention.csv", response_rows)
    _write_csv(OUT / "aphi_skip_weight_norms.csv", skip_rows)
    (OUT / "diagnostics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
