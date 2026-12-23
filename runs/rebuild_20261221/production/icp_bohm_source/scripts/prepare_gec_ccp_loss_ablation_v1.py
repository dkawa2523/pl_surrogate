#!/usr/bin/env python3
"""Create a controlled GEC-CCP loss ablation for FFNO, POD-DeepONet and DenseMLP."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
from plasma_surrogate.core.config import read_config, write_config


MODELS = ("ffno", "deeponet_pod", "global_densemlp")
VARIANTS = {
    "point_mse": {"type": "mse", "gradient_weight": 0.0, "multiscale_weight": 0.0, "boundary_weight": 0.0},
    "point_huber": {"type": "huber", "gradient_weight": 0.0, "multiscale_weight": 0.0, "boundary_weight": 0.0},
    "spatial_composite": {"type": "huber", "gradient_weight": 0.1, "multiscale_weight": 0.05, "boundary_weight": 0.25},
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", default="configs/experimental/gec_ccp_nn_operator_comparison_v2/seed_413/n78")
    parser.add_argument("--out-root", default="runs/gec_ccp_loss_ablation_v1")
    args = parser.parse_args()
    source_root = Path(args.source_root)
    out_root = Path(args.out_root)
    rows: list[dict[str, str]] = []

    for variant, spec in VARIANTS.items():
        config_root = out_root / variant / "configs" / "seed_413" / "n78"
        config_root.mkdir(parents=True, exist_ok=True)
        for model in MODELS:
            source = source_root / f"{model}.yaml"
            payload = read_config(source)
            payload["run_dir"] = str(out_root / variant / "n78" / model).replace("\\", "/")
            payload["eval"]["protocol_variant"] = f"gec_ccp_loss_ablation_v1_{variant}_{model}_seed413"
            # A single interpolation lane isolates loss behaviour and halves the
            # compute cost; validation remains distinct from the reporting test.
            payload["eval_protocol"].update({"mode": "primary_axis", "primary_split": "interp"})
            loss = payload["train"]["loss"]
            supervised = loss["supervised"]
            supervised["type"] = spec["type"]
            supervised.setdefault("huber_delta", 1.0)
            spatial = supervised["spatial"]
            for key in ("gradient_weight", "multiscale_weight", "boundary_weight"):
                spatial[key] = float(spec[key])
            # Checkpoint selection is deliberately identical across variants.
            # Therefore it measures the learned field, not the training-loss scale.
            target = config_root / source.name
            write_config(target, payload, base_dir=REPOSITORY_ROOT)
            rows.append({"variant": variant, "model": model, "config": str(target), "output_dir": payload["run_dir"]})

    manifest = out_root / "experiment_matrix.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("variant", "model", "config", "output_dir"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} configs and {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
