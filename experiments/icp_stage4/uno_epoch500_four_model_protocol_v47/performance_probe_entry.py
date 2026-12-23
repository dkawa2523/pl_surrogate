#!/usr/bin/env python
"""Run one v47 performance-probe config with immutable preprocessing reuse."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import yaml



HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V46 = ROOT / "experiments/icp_stage4/uno_structure_em_v46"
for path in (ROOT / "src", V46):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _clone_preprocessing(source: Path, target: Path) -> None:
    allowed = ROOT / "runs/icp_uno_epoch500_four_model_v47"
    source = source.resolve()
    target = target.resolve()
    if not _inside(target, allowed):
        raise ValueError(f"probe preprocessing target escapes isolated v47 root: {target}")
    if not (source / "validation/report.json").is_file():
        raise FileNotFoundError(f"source preprocessing bundle is incomplete: {source}")
    if (target / "validation/report.json").is_file():
        return
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"partial preprocessing target must be inspected manually: {target}")
    for source_file in source.rglob("*"):
        if not source_file.is_file():
            continue
        destination = target / source_file.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source_file, destination)
        except OSError:
            shutil.copy2(source_file, destination)


def _install_preprocessing_reuse(benchmark: dict) -> None:
    from plasma_surrogate.preprocessing import runner as preprocessing_runner

    metadata = dict(benchmark.get("metadata", {}))
    source_relative = str(metadata["performance_probe_source_preprocessing"])
    source = ROOT / source_relative
    run_dir = ROOT / str(benchmark["output_dir"])
    target = run_dir / "preprocessing"
    _clone_preprocessing(source, target)

    def _reuse_run(self, *, cases, geometry_root, target_metadata=None):
        del self, cases, geometry_root, target_metadata
        return None

    preprocessing_runner.PreprocessRunner.run = _reuse_run


def main(argv: list[str] | None = None) -> int:
    cli_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        config_path = Path(cli_argv[cli_argv.index("--config") + 1])
    except (ValueError, IndexError) as exc:
        raise ValueError("performance probe requires --config") from exc
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    benchmark = dict(payload.get("benchmark", payload))
    metadata = dict(benchmark.get("metadata", {}))
    if str(metadata.get("performance_probe_kind", "")) == "abc":
        from run_entry import install_isolated_factory

        profile_channels = tuple(
            metadata.get(
                "experimental_profile_channels",
                benchmark["train"]["u_no"]["input_features"]["features"],
            )
        )
        install_isolated_factory(profile_channels)
    _install_preprocessing_reuse(benchmark)

    from plasma_surrogate.cli.main import main as cli_main

    return int(cli_main(cli_argv))


if __name__ == "__main__":
    raise SystemExit(main())
