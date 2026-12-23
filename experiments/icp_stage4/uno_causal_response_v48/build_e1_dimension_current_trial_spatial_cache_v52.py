#!/usr/bin/env python
"""Build 2D Bohm fields for the sampled current trials used by v52 GIFs.

The earlier cache contained only running-best states.  This builder evaluates
the exact history indices shown by the 90 animation frames so that the 1D
profile, 2D field, coil geometry, Dmax annotation, and pink current marker all
refer to the same candidate.  It does not rerun training or optimization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from render_e1_dimension_animation_v50 import (
    DATASET,
    REPRESENTATIONS,
    ROOT,
    SOURCE,
    _display_limits,
    _frame_plan,
    _infer_unique_spatial_fields,
    _load_payload,
    _read_history,
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--animation-frames", type=int, default=90)
    parser.add_argument("--animation-fps", type=float, default=12.0)
    parser.add_argument("--final-hold-seconds", type=float, default=1.5)
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--radial-bins", type=int, default=200)
    parser.add_argument("--max-height-offset-cm", type=float, default=0.50)
    parser.add_argument("--min-edge-gap-size-fraction", type=float, default=0.50)
    return parser.parse_args()


def main() -> int:
    args = _args()
    source = args.source.resolve()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to reconstruct current-trial spatial predictions")
    histories = {
        name: _read_history(source / f"{name}_optimization_history.csv")
        for name in REPRESENTATIONS
    }
    payloads = {
        name: _load_payload(source, name, len(histories[name]))
        for name in REPRESENTATIONS
    }
    if any(len(histories[name]) != 7040 for name in REPRESENTATIONS):
        raise ValueError("expected the validated 7,040-candidate histories")
    plan = _frame_plan(
        histories,
        int(args.animation_frames),
        float(args.animation_fps),
        float(args.final_hold_seconds),
    )
    frame_positions: dict[str, np.ndarray] = {}
    fields: dict[str, dict[int, np.ndarray]] = {}
    inference_qa: dict[str, dict[str, object]] = {}
    grids: dict[str, dict[str, np.ndarray]] = {}
    for name in REPRESENTATIONS:
        rows = histories[name]
        frame_positions[name] = np.asarray(
            [
                min(len(rows) - 1, int(round(float(fraction) * (len(rows) - 1))))
                for fraction in plan["progress"]
            ],
            dtype=np.int64,
        )
        fields[name], inference_qa[name], grids[name] = _infer_unique_spatial_fields(
            name,
            histories[name],
            payloads[name],
            frame_positions[name],
            args,
        )
    if not np.array_equal(grids["dimension"]["plasma"], grids["e1"]["plasma"]):
        raise ValueError("model plasma masks differ")
    if not np.allclose(grids["dimension"]["r"], grids["e1"]["r"]) or not np.allclose(
        grids["dimension"]["z"], grids["e1"]["z"]
    ):
        raise ValueError("model spatial grids differ")
    lower, upper, display_qa = _display_limits(fields)
    cache_path = source / "animation_trial_spatial_cache_v52.npz"
    cache_payload: dict[str, np.ndarray] = {
        "r": grids["dimension"]["r"],
        "z": grids["dimension"]["z"],
        "plasma": grids["dimension"]["plasma"],
        "selector": grids["dimension"]["selector"],
    }
    for name in REPRESENTATIONS:
        indices = sorted(fields[name])
        cache_payload[f"{name}_history_indices"] = np.asarray(indices, dtype=np.int64)
        cache_payload[f"{name}_normalized_bohm"] = np.stack([fields[name][index] for index in indices])
    np.savez_compressed(cache_path, **cache_payload)
    exact_index_coverage = {
        name: bool(set(map(int, np.unique(frame_positions[name]))) == set(fields[name]))
        for name in REPRESENTATIONS
    }
    summary = {
        "schema": "icp-uno-e1-dimension-current-trial-spatial-cache-v52",
        "source": source.relative_to(ROOT).as_posix(),
        "dataset": DATASET.relative_to(ROOT).as_posix(),
        "history_rows": {name: len(histories[name]) for name in REPRESENTATIONS},
        "displayed_trial_states": {
            name: int(np.unique(frame_positions[name]).size) for name in REPRESENTATIONS
        },
        "first_history_index": {name: int(frame_positions[name][0]) for name in REPRESENTATIONS},
        "last_history_index": {name: int(frame_positions[name][-1]) for name in REPRESENTATIONS},
        "exact_index_coverage": exact_index_coverage,
        "inference_qa": inference_qa,
        "display": display_qa,
        "cache": cache_path.relative_to(ROOT).as_posix(),
        "frame_index_invariant": "profile = spatial field = geometry = Dmax annotation = current marker",
        "running_best_usage": "optimization-history line only",
        "surrogate_only_pending_COMSOL_validation": True,
        "reconstruction_tolerances": {
            "dmax_absolute": 5.0e-4,
            "mean_flux_relative": 1.0e-3,
        },
        "validation_passed": bool(
            all(exact_index_coverage.values())
            and all(
                float(inference_qa[name]["max_recomputed_dmax_abs_delta"]) < 5.0e-4
                for name in REPRESENTATIONS
            )
            and all(
                float(inference_qa[name]["max_recomputed_mean_flux_relative_delta"]) < 1.0e-3
                for name in REPRESENTATIONS
            )
            and upper > lower >= 0.0
        ),
    }
    summary_path = source / "animation_trial_spatial_cache_v52_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0 if summary["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
