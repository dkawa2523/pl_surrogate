from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[3] / "experiments/foundation/run_conference_reproduction.py"


def _runner():
    spec = importlib.util.spec_from_file_location("conference_reproduction_runner", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_campaign_source_and_config_bytes_stay_fixed_across_later_live_edits(tmp_path, monkeypatch):
    runner = _runner()
    package = tmp_path / "live/src/plasma_surrogate"
    (package / "core").mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 1\n")
    (package / "core/__init__.py").write_text("")
    (package / "core/config.py").write_text("def resolve_config_paths(settings, base):\n    return settings\n")
    config = tmp_path / "recipe.yaml"
    config.write_text("seed: 412\n")
    (package / "__main__.py").write_text(
        "import json, sys, yaml, plasma_surrogate\nfrom pathlib import Path\n"
        "config = yaml.safe_load(Path(sys.argv[-1]).read_text())\n"
        "output = Path(config['run_dir'])\n"
        "(output / 'observed.json').write_text(json.dumps({'value': plasma_surrogate.VALUE, 'seed': config['seed'], 'file': plasma_surrogate.__file__}))\n"
        f"Path({str(package / '__init__.py')!r}).write_text('VALUE = 999')\n"
        f"Path({str(config)!r}).write_text('seed: 999')\n"
    )
    monkeypatch.setattr(runner, "ROOT", tmp_path / "live")
    monkeypatch.setattr(runner, "_OBSERVE_RUNTIME", "import json, plasma_surrogate\nprint(json.dumps({'package_file':plasma_surrogate.__file__}))")
    recipes = [{"model": name, "config": str(config), "output_dir": "unused", "epochs": 1} for name in ("first", "second")]
    campaign = tmp_path / "campaign"
    runner.run_campaign(recipes, ["first", "second"], output_root=campaign)
    digests = []
    for model in ("first", "second"):
        output = campaign / model
        observed = json.loads((output / "observed.json").read_text())
        snapshot = output / "execution_source"
        assert observed["value"] == 1
        assert observed["seed"] == 412
        assert Path(observed["file"]).resolve().is_relative_to(snapshot / "src")
        assert (snapshot / "config.original.yaml").read_text() == "seed: 412\n"
        digests.append(json.loads((output / "execution.json").read_text())["snapshot"]["campaign_source_sha256"])
    assert len(set(digests)) == 1


def test_all_outputs_are_checked_before_any_new_run_is_written(tmp_path):
    runner = _runner()
    untouched = tmp_path / "new_run"
    completed = tmp_path / "completed"
    completed.mkdir()
    record = completed / "execution.json"
    record.write_text('{"status": "succeeded"}')
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        runner.require_fresh_outputs({"first": untouched, "second": completed})
    assert not untouched.exists()
    assert record.read_text() == '{"status": "succeeded"}'
    with pytest.raises(FileExistsError, match="new or empty campaign"):
        runner.require_fresh_outputs({"first": untouched}, output_root=completed)
