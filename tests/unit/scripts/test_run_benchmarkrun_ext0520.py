import subprocess
import sys
import json
import pytest
from pathlib import Path

from experiments.foundation.run_frozen_task import fit_comparison
from plasma_surrogate.core.config import write_config
from tests._config_presets import default_target_transforms_four_field_example, runtime_table_only


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "run_benchmarkrun_ext0520.py"


def test_runner_uses_configured_output_instead_of_unrelated_log_root(tmp_path: Path) -> None:
    output = tmp_path / "actual_model_output"
    log_root = tmp_path / "grouped_logs"
    misleading = log_root / "n8/global_mlp/leaderboard.csv"
    misleading.parent.mkdir(parents=True)
    misleading.write_text("unrelated\nold_result\n", encoding="utf-8")
    config_root = log_root / "configs"
    path = config_root / "seed_411/n8/global_mlp.yaml"
    write_config(path, {
        "run_dir": str(output), "runtime": runtime_table_only(),
        "seed": 411, "models": {"global_mlp": {"epochs": 1}},
        "eval": {"primary_metric": "test_rmse_ne"},
        "dataset": {"type": "synthetic", "n_cases": 8, "height": 4, "width": 4},
        "preprocessing": {"scalers": {"target_transforms": default_target_transforms_four_field_example()}},
    }, base_dir=tmp_path)
    command = [
        sys.executable, str(SCRIPT), "--sizes", "8", "--models", "global_mlp",
        "--run-root", str(log_root), "--seeds", "411", "--load-profile", "normal",
    ]
    subprocess.run(command, check=True, cwd=tmp_path)
    record = json.loads((output.parent / ".records" / output.name / "execution.json").read_text())
    assert record["status"] == "succeeded"
    assert fit_comparison(path, output) == record["elapsed_seconds"]
    for artifact, reason in (
        (path, "Different configuration"),
        (Path(record["snapshot"]) / "config.effective.yaml", "Effective configuration"),
        (output / "leaderboard.csv", "changed comparison"),
    ):
        original = artifact.read_bytes()
        artifact.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match=reason):
            fit_comparison(path, output)
        artifact.write_bytes(original)
