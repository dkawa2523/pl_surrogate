"""Prepare fair GEC-CCP FFNO joint-versus-independent target configs.

The adopted four-target FFNO config is treated as the immutable comparison
source.  Each independent config changes only target-dependent declarations
and the output directory; the split, seed, input features, architecture,
optimizer, epoch budget, and validation-selection rule remain unchanged.
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
from plasma_surrogate.core.config import read_config, write_config


TARGETS = ("ne", "ni", "Te", "phi")
DEFAULT_SOURCE = Path(
    "configs/experimental/gec_ccp_nn_operator_comparison_v1/seed_412/n78/"
    "ffno.yaml"
)
DEFAULT_OUT_DIR = Path("configs/experimental/gec_ccp_ffno_joint_vs_independent_v1")
DEFAULT_RUN_ROOT = Path("runs/gec_ccp_ffno_joint_vs_independent_v1")


def independent_config(
    source: dict[str, Any],
    *,
    target: str,
    run_root: Path,
    epochs: int | None = None,
) -> dict[str, Any]:
    if target not in TARGETS:
        raise ValueError(f"unsupported target: {target}")

    cfg = deepcopy(source)
    available = {item["id"]: item for item in cfg["dataset"]["targets"]}
    if target not in available:
        raise ValueError(f"target {target!r} is absent from source dataset.targets")

    cfg["run_dir"] = (run_root / target).as_posix()
    cfg["eval"]["protocol_variant"] = f"gec_ccp_ffno_independent_{target}_v1_seed412"
    cfg["eval"]["target_vars_for_score"] = [target]
    cfg["dataset"]["targets"] = [deepcopy(available[target])]
    cfg["preprocessing"]["scalers"]["target_transforms"] = {
        target: deepcopy(cfg["preprocessing"]["scalers"]["target_transforms"][target])
    }

    train = cfg["models"]["ffno"]
    train["target_vars"] = [target]
    train["selection"]["weights"] = {target: 1.0}
    if epochs is not None:
        train["epochs"] = int(epochs)
        train["selection"]["early_stopping"]["patience_epochs"] = min(
            int(train["selection"]["early_stopping"]["patience_epochs"]),
            max(2, int(epochs)),
        )

    # Cross-field OOD diagnostics are evaluated later after predictions from
    # the four independent checkpoints have been reassembled.
    cfg["inference"]["ood"]["physics"] = {"enabled": False}
    cfg["inference"]["ood"]["qoi"] = {"uniformity": {"target": target}}
    return cfg


def write_configs(
    *,
    source_path: Path,
    out_dir: Path,
    run_root: Path,
    epochs: int | None = None,
) -> list[Path]:
    source = read_config(source_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for target in TARGETS:
        cfg = independent_config(source, target=target, run_root=run_root, epochs=epochs)
        path = out_dir / f"ffno_{target}.yaml"
        write_config(path, cfg, base_dir=REPOSITORY_ROOT)
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    for path in write_configs(
        source_path=args.source,
        out_dir=args.out_dir,
        run_root=args.run_root,
        epochs=args.epochs,
    ):
        print(path)


if __name__ == "__main__":
    main()
