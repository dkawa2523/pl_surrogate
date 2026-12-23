#!/usr/bin/env python
"""One-batch forward/backward contract test for the v48 causal variants."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from plasma_surrogate.cli.main import main as _cli_import_guard  # noqa: E402,F401
import batch_context  # noqa: E402
from run_study import ASSET_ROOT, CAUSAL_FEATURES, VARIANTS, _base_benchmark, _causal_model  # noqa: E402


def check(variant: str) -> dict[str, object]:
    spec = VARIANTS[variant]
    model = _causal_model(_base_benchmark("E0_formal_sdf"), variant, spec, seed=411)
    metadata = json.loads((ASSET_ROOT / "aux_targets_native.json").read_text(encoding="utf-8"))
    batch_context.configure(ASSET_ROOT / "aux_targets_native.npy", metadata)
    batch_context.set_indices(np.asarray([0], dtype=np.int64))
    cond = np.zeros((1, 2), dtype=np.float32)
    spatial = np.zeros((1, 440, 600, len(CAUSAL_FEATURES)), dtype=np.float32)
    spatial[..., CAUSAL_FEATURES.index("mask_plasma")] = 1.0
    for slot in range(1, 7):
        spatial[..., CAUSAL_FEATURES.index(f"sdf_coil_{slot:02d}")] = -0.1
    train_prediction = model.forward_raw(cond, training=True, spatial_features=spatial)
    grad = np.full_like(train_prediction, 1.0 / float(train_prediction.size), dtype=np.float32)
    diagnostics = model.backward_raw(
        grad,
        lr=3.0e-4,
        apply_step=False,
        target_raw=np.zeros_like(train_prediction, dtype=np.float32),
        supervised_mask=np.ones((1, 440, 600), dtype=np.float32),
    )
    inference_prediction = model.forward_raw(cond, training=False, spatial_features=spatial)
    validation_diagnostics = model.evaluate_auxiliary_losses(
        cond,
        np.zeros_like(inference_prediction, dtype=np.float32),
        spatial_features=spatial,
        supervised_mask=np.ones((1, 440, 600), dtype=np.float32),
    )
    result = {
        "variant": variant,
        "output_shape": list(inference_prediction.shape),
        "finite_train": bool(np.all(np.isfinite(train_prediction))),
        "finite_inference": bool(np.all(np.isfinite(inference_prediction))),
        "backward": diagnostics,
        "validation": validation_diagnostics,
    }
    del model, train_prediction, inference_prediction, spatial
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        nargs="*",
        choices=tuple(name for name, spec in VARIANTS.items() if spec["kind"] == "causal"),
        default=["E3_causal_em_pair_inventory"],
    )
    args = parser.parse_args()
    results = [check(name) for name in args.variants]
    print(json.dumps(results, indent=2))
    valid = all(
        bool(item["finite_train"])
        and bool(item["finite_inference"])
        and item["output_shape"] == [1, 4, 440, 600]
        for item in results
    )
    return 0 if valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
