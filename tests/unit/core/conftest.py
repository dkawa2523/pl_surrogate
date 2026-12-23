from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    from plasma_surrogate.pipeline.workflows import execute
    from tests._config_presets import default_target_transforms_four_field_example, runtime_table_only
    import yaml

    run_root = tmp_path / "run_bundle_case"
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump({
        "run_dir": str(run_root),
        "runtime": runtime_table_only(),
        "dataset": {"type": "synthetic", "n_cases": 9, "height": 8, "width": 8, "cond_dim": 3, "seed": 3},
        "preprocessing": {
            "scalers": {"target_transforms": default_target_transforms_four_field_example()},
        },
    }), encoding="utf-8")
    execute("prepare", config)
    return run_root
