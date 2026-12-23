from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess

import pytest


SCRIPT = Path(__file__).resolve().parents[3] / "experiments/foundation/run_frozen_task.py"


def test_saved_driver_executes_frozen_bytes_in_the_observed_cli_process(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("frozen_task", SCRIPT)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    live = tmp_path / "live/src/plasma_surrogate"
    (live / "core").mkdir(parents=True)
    (live / "cli").mkdir()
    (live / "__init__.py").write_text("VALUE = 1\n")
    (live / "core/__init__.py").write_text("")
    (live / "cli/__init__.py").write_text("")
    (live / "core/config.py").write_text("def resolve_config_paths(cfg, base):\n    return cfg\n")
    config = tmp_path / "recipe.yaml"
    original = "seed: 42\n"
    config.write_text(original)
    (live / "cli/main.py").write_text(
        "import json, os, yaml, plasma_surrogate\nfrom pathlib import Path\n"
        "def main(argv):\n"
        "    cfg = yaml.safe_load(Path(argv[-1]).read_text())\n"
        "    output = Path(cfg['run_dir']); output.mkdir(parents=True)\n"
        "    (output/'observed.json').write_text(json.dumps({'pid':os.getpid(), 'value':plasma_surrogate.VALUE, 'seed':cfg['seed'], 'argv':argv}))\n"
        f"    Path({str(live / '__init__.py')!r}).write_text('VALUE = 999')\n"
        f"    Path({str(config)!r}).write_text('seed: 999')\n"
        "    if cfg.get('edit_effective'):\n"
        "        Path(argv[-1]).write_text('changed_during_cli: true\\n')\n"
        "    return int(cfg.get('exit_code', 0))\n"
    )
    monkeypatch.setattr(runner, "ROOT", tmp_path / "live")
    monkeypatch.setenv("FROZEN_TASK_TEST_SECRET", "must-not-be-dumped")
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    output = tmp_path / "record"
    record = runner.run_frozen_task("fit", config, output)
    observed = json.loads((output / "run/observed.json").read_text())
    assert observed["value"] == 1 and observed["seed"] == 42
    assert observed["pid"] == record["process"]["pid"]
    assert Path(record["source_import"]).is_relative_to(output / "execution_source/src")
    assert (output / "execution_source/config.original.yaml").read_text() == original
    assert record["runtime_before"]["torch"]["imported"] is False
    assert record["runtime_after"]["torch"]["imported"] is False
    assert record["runtime_before"]["environment"]["NVIDIA_TF32_OVERRIDE"] == "1"
    assert "must-not-be-dumped" not in (output / "execution.json").read_text()
    previous = (output / "execution.json").read_bytes()
    with pytest.raises(FileExistsError, match="new or empty"):
        runner.run_frozen_task("fit", config, output)
    assert (output / "execution.json").read_bytes() == previous
    failed_config = tmp_path / "failed.yaml"
    failed_config.write_text("seed: 42\nexit_code: 1\n")
    with pytest.raises(subprocess.CalledProcessError):
        runner.run_frozen_task("fit", failed_config, tmp_path / "failed_record")
    failed = json.loads((tmp_path / "failed_record/execution.json").read_text())
    assert failed["status"] == "failed" and failed["cli_exit_code"] == 1
    assert failed["subprocess_exit_code"] == 1 and "runtime_after" in failed
    tampered_config = tmp_path / "tampered.yaml"
    tampered_config.write_text("seed: 42\nedit_effective: true\n")
    with pytest.raises(subprocess.CalledProcessError):
        runner.run_frozen_task("fit", tampered_config, tmp_path / "tampered_record")
    tampered = json.loads((tmp_path / "tampered_record/execution.json").read_text())
    assert tampered["cli_exit_code"] == 0  # Producer success cannot hide changed saved settings.
    assert tampered["status"] == "failed" and tampered["subprocess_exit_code"] != 0
    assert "Effective CLI configuration changed" in tampered["source_verification_error"]
