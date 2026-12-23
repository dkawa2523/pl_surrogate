"""Prepare and run a controlled GEC-CCP target-preprocessing ablation."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT))
from plasma_surrogate.core.config import read_config, write_config
from scripts.run_benchmarkrun_ext0520 import run_config
from experiments.foundation.run_frozen_task import execution_seconds


BASE_CONFIGS = REPOSITORY_ROOT / "configs/experimental/gec_ccp_nn_operator_comparison_v2/seed_412/n78"
MODELS = ("ffno", "deeponet_pod", "global_densemlp")
SCHEMES: dict[str, dict[str, str]] = {
    "linear": {"ne": "identity", "ni": "identity", "Te": "identity", "phi": "identity"},
    "density_log": {"ne": "log10_floor", "ni": "log10_floor", "Te": "identity", "phi": "identity"},
    "temperature_log": {"ne": "identity", "ni": "identity", "Te": "log1p", "phi": "identity"},
    "potential_slog": {"ne": "identity", "ni": "identity", "Te": "identity", "phi": "signed_log1p"},
    "physics_hybrid": {"ne": "log10_floor", "ni": "log10_floor", "Te": "log1p", "phi": "signed_log1p"},
}
FLOORS = {"ne": 1.0e8, "ni": 1.0e8, "Te": 0.0, "phi": 0.0}


def ablation_args(description: str, study: str, schemes: dict, models: tuple[str, ...]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--schemes", nargs="+", choices=tuple(schemes), default=list(schemes))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(models))
    parser.add_argument("--epochs-cap", type=int)
    parser.add_argument("--seed", type=int, default=412)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--config-root", type=Path)
    parser.add_argument("--status-path", type=Path)
    parser.add_argument("--manifest-path", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    if "zscore_plasma" in schemes:
        parser.add_argument("--force", action="store_true", help="Train the reference in the new run directory too.")
    args = parser.parse_args()
    args.run_root = args.run_root or Path("runs") / study / f"seed_{args.seed}"
    args.config_root = args.config_root or Path("configs/experimental") / study / f"seed_{args.seed}"
    return args


def run_ablation(
    args: argparse.Namespace, protocol: str, transforms: dict, manifest: dict, references: dict[str, Path]
) -> int:
    """Run one frozen fit per transform and model, retaining validation-only selection."""
    configs = {}
    for scheme in args.schemes:
        for model in args.models:
            cfg = read_config(BASE_CONFIGS / f"{model}.yaml")
            cfg["run_dir"] = str((args.run_root / scheme / model).resolve())
            cfg["seed"] = args.seed
            cfg["eval"]["protocol_variant"] = f"{protocol}_{scheme}_{model}_seed{args.seed}"
            cfg["preprocessing"]["scalers"]["target_transforms"] = transforms[scheme]
            if args.epochs_cap is not None:
                train = cfg["models"][model]
                train["epochs"] = min(train["epochs"], args.epochs_cap)
                selection = train["selection"]
                if train["epochs"] <= selection["warmup_epochs"]:
                    selection["warmup_epochs"] = 0
                early = selection.get("early_stopping")
                if early:
                    early["patience_epochs"] = min(early["patience_epochs"], max(4, args.epochs_cap // 3))
            path = args.config_root / scheme / f"{model}.yaml"
            write_config(path, cfg, base_dir=REPOSITORY_ROOT)
            configs[scheme, model] = path
    manifest.update(
        seed=args.seed, models=args.models, epochs_cap=args.epochs_cap,
        split="frozen train54/validation11/test13, validation-only checkpoint selection",
        configs={f"{s}/{m}": str(p) for (s, m), p in configs.items()},
    )
    manifest_path = args.manifest_path or args.run_root / "experiment_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.prepare_only:
        return 0

    status_path = args.status_path or args.run_root / "run_status.csv"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    failed = False
    with status_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("scheme", "model", "status", "seconds", "leaderboard", "log"))
        writer.writeheader()
        for (scheme, model), config in configs.items():
            root = references.get(scheme, args.run_root / scheme)
            run = root / model
            seconds = None
            try:
                if scheme in references:
                    reference = Path("configs/experimental") / root.relative_to("runs") / f"{model}.yaml"
                    seconds = execution_seconds(run, config=reference)
                    status = "referenced_existing"
                else:
                    seconds = run_config(config, model, args.seed)
                    status = "passed"
            except Exception:
                traceback.print_exc()
                status = "failed"
                failed = True
            writer.writerow({
                "scheme": scheme, "model": model, "status": status, "seconds": seconds,
                "leaderboard": run / "leaderboard.csv", "log": root / ".records" / model / "execution.log",
            })
            stream.flush()
            print(scheme, model, status, flush=True)
    return int(failed)


def main() -> int:
    args = ablation_args(__doc__, "gec_ccp_target_preprocessing_ablation_v1", SCHEMES, MODELS)
    transforms = {
        scheme: {
            name: {
                "value_transform": mode, "scaler": "zscore", "fit_scope": "plasma_only",
                "clip": {"mode": "none"}, "floor": FLOORS[name],
            }
            for name, mode in modes.items()
        }
        for scheme, modes in SCHEMES.items()
    }
    manifest = {"experiment": "GEC-CCP target preprocessing ablation v1", "schemes": SCHEMES}
    return run_ablation(args, "target_preproc_v1", transforms, manifest, {})


if __name__ == "__main__":
    raise SystemExit(main())
