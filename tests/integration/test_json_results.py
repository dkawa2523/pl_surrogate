import json
from pathlib import Path

import numpy as np
import yaml

from plasma_surrogate.cli.main import main
from plasma_surrogate.core.run_bundle import RunBundleLoader
from plasma_surrogate.eval.held_out import evaluate_test_predictions
from plasma_surrogate.models.checkpoint import read_checkpoint_metadata
from tests._config_presets import runtime_table_only


def _read_strict(text):
    def reject(number):
        raise ValueError(f"Nonstandard JSON number: {number}")

    return json.loads(text, parse_constant=reject)


def test_constant_field_can_be_trained_evaluated_and_reused_as_standard_json(tmp_path: Path, capsys):
    dataset = tmp_path / "data"
    dataset.mkdir()
    np.savez(dataset / "field.npz", temperature=np.full((4, 5), 300.0, dtype=np.float32))
    (dataset / "index.csv").write_text(
        "case_id,axis,power,fields_npz\n" + "".join(f"c{i},0,{i + 1},field.npz\n" for i in range(9)), encoding="utf-8"
    )
    run = tmp_path / "run"
    path = tmp_path / "settings.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "run_dir": str(run),
                "runtime": runtime_table_only(),
                "dataset": {
                    "type": "csv_npz",
                    "root": str(dataset),
                    "cond_columns": ["power"],
                    "targets": [{"id": "temperature", "units": "K"}],
                },
                "preprocessing": {
                    "split": {"seed": 3, "ratios": [0.6, 0.2, 0.2]},
                    "scalers": {
                        "target_transforms": {
                            "temperature": {
                                "value_transform": "identity",
                                "scaler": "zscore",
                                "fit_scope": "all",
                                "clip": {"mode": "none"},
                            }
                        }
                    },
                },
                "models": {"global_mlp": {"epochs": 1, "model_cfg": {"hidden": [4]}}},
            }
        ),
        encoding="utf-8",
    )
    for operation in ("fit", "evaluate"):
        assert main([operation, "--config", str(path)]) == 0
        assert _read_strict(capsys.readouterr().out)["status"] == "succeeded"
    for name in ("test_metrics.json", "summary.json"):
        result = _read_strict((run / "eval" / name).read_text(encoding="utf-8"))
        assert np.isfinite(result["rmse"]["temperature"])
        assert result["r2"]["temperature"] is None
        assert result["validity_flags"]["target_metrics_valid"] is True
        assert result["validity_flags"]["undefined_r2_target_vars"] == ["temperature"]
    # Python computations keep numerical missingness; only the JSON boundary changes.
    bundle = RunBundleLoader.load(run, load_model=False)
    numerical = evaluate_test_predictions(
        run / "eval/test_predictions.npz",
        checkpoint_meta=read_checkpoint_metadata(run / "checkpoints"),
        case_ids=bundle.split("random")["test"],
        targets=["temperature"],
        spatial_shape=(4, 5),
    )
    assert np.isnan(numerical["r2"]["temperature"])
