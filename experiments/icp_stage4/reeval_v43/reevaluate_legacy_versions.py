#!/usr/bin/env python3
"""Re-evaluate frozen ICP v38--v41 checkpoints without touching legacy reports.

This wrapper deliberately reuses each historical implementation and checkpoint,
but redirects every generated report into one isolated audit directory.  It is
an evaluation-only tool: no checkpoint is trained or overwritten.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / "runs/icp_stage4_reeval_v43/legacy_common_height_v1"
SEEDS = "411,823,1237"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--versions",
        default="v38,v39,v40p,v40g,v41k1,v41cvj",
        help="Comma-separated subset of v38,v39,v40p,v40g,v41k1,v41cvj",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_main(module: Any, argv: list[str]) -> None:
    previous = sys.argv[:]
    try:
        sys.argv = [str(Path(module.__file__).name), *argv]
        module.main()
    finally:
        sys.argv = previous
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _checkpoint_inventory(modules: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for version, module in modules.items():
        if version == "v39":
            entries = [
                (f"v39{variant}", int(seed), module._checkpoint_path(variant, int(seed)))
                for variant in ("A", "B")
                for seed in SEEDS.split(",")
            ]
        elif version in {"v41k1", "v41cvj"}:
            variant = "k1" if version == "v41k1" else "cvj"
            entries = [
                (version, int(seed), module._checkpoint_path(variant, int(seed)))
                for seed in SEEDS.split(",")
            ]
        else:
            entries = [
                (version, int(seed), module._checkpoint_path(int(seed)))
                for seed in SEEDS.split(",")
            ]
        for label, seed, path in entries:
            if not path.is_file():
                raise FileNotFoundError(path)
            rows.append(
                {
                    "version": label,
                    "seed": seed,
                    "path": str(path.relative_to(ROOT)),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    return rows


def main() -> None:
    args = _args()
    selected = {item.strip().lower() for item in args.versions.split(",") if item.strip()}
    allowed = {"v38", "v39", "v40p", "v40g", "v41k1", "v41cvj"}
    unknown = selected - allowed
    if unknown:
        raise ValueError(f"unknown versions: {sorted(unknown)}")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    from experiments.conference.scripts import run_icp_shared_coil_lowrank_v38 as v38
    from experiments.conference.scripts import run_icp_exact_source_em_bottleneck_v39 as v39
    from experiments.conference.scripts import run_icp_geometry_path_response_v40 as v40p
    from experiments.conference.scripts import run_icp_local_frame_green_v40 as v40g
    from experiments.conference.scripts import run_icp_conditional_volterra_jacobian_v41 as v41

    modules = {
        "v38": v38,
        "v39": v39,
        "v40p": v40p,
        "v40g": v40g,
        "v41k1": v41,
        "v41cvj": v41,
    }
    inventory = _checkpoint_inventory({key: modules[key] for key in sorted(selected)})

    # Redirect only report outputs.  RUN_ROOT and all checkpoints stay frozen.
    v38.REPORT_ROOT = output / "v38"
    v39.REPORT_ROOT = output / "v39"
    v39.V38_ARRAYS = v38.REPORT_ROOT / "comparison_arrays.npz"
    v40p.REPORT_ROOT = output / "v40p"
    v40p.V39_ARRAYS = v39.REPORT_ROOT / "comparison_arrays.npz"
    v40g.REPORT_ROOT = output / "v40g"
    v40g.V39_ARRAYS = v39.REPORT_ROOT / "comparison_arrays.npz"

    executed: list[str] = []
    if "v38" in selected:
        _run_main(v38, ["--stage", "evaluate", "--seeds", SEEDS])
        executed.append("v38")
    if "v39" in selected:
        if not (v38.REPORT_ROOT / "comparison_arrays.npz").is_file():
            raise FileNotFoundError("v39 audit requires the isolated v38 result")
        _run_main(v39, ["--stage", "external", "--variants", "A,B", "--seeds", SEEDS])
        executed.extend(["v39A", "v39B"])
    if "v40p" in selected:
        if not (v39.REPORT_ROOT / "comparison_arrays.npz").is_file():
            raise FileNotFoundError("v40-P audit requires the isolated v39 result")
        _run_main(v40p, ["--stage", "evaluate", "--seeds", SEEDS])
        executed.append("v40-P")
    if "v40g" in selected:
        if not (v39.REPORT_ROOT / "comparison_arrays.npz").is_file():
            raise FileNotFoundError("v40-G audit requires the isolated v39 result")
        _run_main(v40g, ["--stage", "evaluate", "--seeds", SEEDS])
        executed.append("v40-G")
    if "v41k1" in selected:
        v41.REPORT_ROOT = output / "v41k1"
        _run_main(v41, ["--stage", "evaluate", "--variant", "k1", "--seeds", SEEDS])
        executed.append("v41-K1")
    if "v41cvj" in selected:
        v41.REPORT_ROOT = output / "v41cvj"
        _run_main(v41, ["--stage", "evaluate", "--variant", "cvj", "--seeds", SEEDS])
        executed.append("v41-CVJ")

    source_scripts = [
        Path(v38.__file__).resolve(),
        Path(v39.__file__).resolve(),
        Path(v40p.__file__).resolve(),
        Path(v40g.__file__).resolve(),
        Path(v41.__file__).resolve(),
    ]
    audit = {
        "schema": "icp_legacy_common_height_reevaluation_v1",
        "evaluation_only": True,
        "output_root": str(output.relative_to(ROOT)),
        "executed": executed,
        "seeds": [int(seed) for seed in SEEDS.split(",")],
        "external_cohort": ["anchor", "height_gradient_mild", "height_gradient"],
        "external_role": "previously observed development stress test; not a pristine final test",
        "checkpoint_inventory": inventory,
        "source_scripts": [
            {"path": str(path.relative_to(ROOT)), "sha256": _sha256(path)} for path in source_scripts
        ],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    (output / "reevaluation_manifest.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output": str(output), "executed": executed}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
