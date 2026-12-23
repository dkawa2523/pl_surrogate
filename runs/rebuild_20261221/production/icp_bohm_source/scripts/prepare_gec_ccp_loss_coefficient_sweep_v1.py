#!/usr/bin/env python3
"""Prepare an interpretable one-factor-at-a-time GEC-CCP loss-weight sweep."""

from __future__ import annotations

import csv
import copy
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
from plasma_surrogate.core.config import read_config, write_config


ROOT = Path("runs/gec_ccp_loss_coefficient_sweep_v1")
BASE_CONFIG = Path("runs/gec_ccp_loss_ablation_v1/spatial_composite/configs/seed_413/n78/ffno.yaml")
BASE_RUN = Path("runs/gec_ccp_loss_ablation_v1/spatial_composite/n78/ffno")
LEVELS = (0.0, 0.05, 0.10, 0.25, 0.50)
BASELINE = {"gradient_weight": 0.10, "multiscale_weight": 0.05, "boundary_weight": 0.25}


def tag(value: float) -> str:
    return f"{value:.2f}".replace(".", "p")


def main() -> int:
    base = read_config(BASE_CONFIG)
    rows: list[dict[str, str]] = []
    for coefficient in BASELINE:
        for value in LEVELS:
            weights = dict(BASELINE)
            weights[coefficient] = value
            is_baseline = weights == BASELINE
            run_id = f"{coefficient.removesuffix('_weight')}_{tag(value)}"
            if is_baseline:
                output_dir = BASE_RUN
                config_path = BASE_CONFIG
                source = "reused_adopted_run"
            else:
                payload = copy.deepcopy(base)
                output_dir = ROOT / run_id / "n78" / "ffno"
                payload["run_dir"] = str(output_dir).replace("\\", "/")
                payload["eval"]["protocol_variant"] = f"gec_ccp_loss_coefficient_sweep_v1_{run_id}_seed413"
                spatial = payload["train"]["loss"]["supervised"]["spatial"]
                spatial.update(weights)
                config_path = ROOT / run_id / "configs" / "seed_413" / "n78" / "ffno.yaml"
                config_path.parent.mkdir(parents=True, exist_ok=True)
                write_config(config_path, payload, base_dir=REPOSITORY_ROOT)
                source = "new_training"
            rows.append({
                "coefficient": coefficient, "value": f"{value:.2f}", "run_id": run_id,
                "gradient_weight": f'{weights["gradient_weight"]:.2f}',
                "multiscale_weight": f'{weights["multiscale_weight"]:.2f}',
                "boundary_weight": f'{weights["boundary_weight"]:.2f}',
                "source": source, "config": str(config_path), "output_dir": str(output_dir),
            })
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "experiment_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"prepared {sum(r['source'] == 'new_training' for r in rows)} new runs; 3 baseline references reused")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
