"""Finish the one-shot learned-stem runs serially and resumably."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.icp_stage4.scripts.generate_icp_unetpp_learned_stem_v1 import RUN_ROOT, write_configs
from experiments.foundation.run_frozen_task import fit_comparison
from plasma_surrogate.core.config import read_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    root = parser.parse_args().run_root.resolve()
    for config in write_configs(root):
        if not config.is_relative_to(root / "configs/full"):
            continue
        run = Path(read_config(config)["run_dir"])
        # A foreground run may already be writing this directory.
        record = run.parent / ".records" / run.name / "execution.json"
        deadline = time.monotonic() + 6 * 60 * 60
        while record.exists():
            state = json.loads(record.read_text(encoding="utf-8"))
            if state["status"] == "failed" or "subprocess_exit_code" in state:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Training still in progress at {run}")
            time.sleep(30)
        fit_comparison(config, run)


if __name__ == "__main__":
    main()
