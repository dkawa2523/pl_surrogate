from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from plasma_surrogate.cli.main import main
from plasma_surrogate.eval.held_out import save_test_predictions
from plasma_surrogate.models.checkpoint import read_checkpoint_metadata
from scripts.compare_selected_models import compare
from tests._config_presets import runtime_table_only


@pytest.mark.parametrize("plasma", [False, True], ids=["single-target-all-domain", "multi-target-plasma"])
def test_saved_comparison_uses_real_benchmark_artifacts(tmp_path: Path, plasma: bool) -> None:
    dataset = tmp_path / "data"
    dataset.mkdir()
    yy, xx = np.meshgrid(np.arange(5), np.arange(6), indexing="ij")
    targets = (
        [
            {"id": "ne", "units": "m^-3", "role": "density_electron", "field_family": "density", "positive": True},
            {"id": "ni", "units": "m^-3", "role": "density_ion", "field_family": "density", "positive": True},
            {
                "id": "Te",
                "units": "eV",
                "role": "temperature_electron",
                "field_family": "temperature",
                "positive": True,
            },
            {"id": "phi", "units": "V", "role": "potential", "field_family": "electrostatic", "positive": False},
        ]
        if plasma
        else [{"id": "temperature", "units": "K"}]
    )
    for index in range(8):
        fields = (
            {
                "ne": 1.0e15 * (1 + index + 0.2 * xx),
                "ni": 1.1e15 * (1 + index + 0.2 * xx),
                "Te": 2 + 0.2 * index + yy,
                "phi": 10 + index + xx + yy,
            }
            if plasma
            else {"temperature": 310 + index + xx + yy}
        )
        np.savez(
            dataset / f"case_{index}.npz",
            **{key: np.asarray(value, dtype=np.float32) for key, value in fields.items()},
        )
    (dataset / "index.csv").write_text(
        "case_id,axis,power,fields_npz\n" + "".join(f"c{i},0,{i},case_{i}.npz\n" for i in range(8)),
        encoding="utf-8",
    )
    if plasma:
        geometry = dataset / "geometry"
        geometry.mkdir()
        mask = np.ones((5, 6), dtype=np.float32)
        mask[0] = 0
        np.save(geometry / "mask_plasma.npy", mask)
        np.save(geometry / "eps.npy", np.ones_like(mask))
    sources = []
    for index, rate in enumerate([0.01, 0.02]):
        run = tmp_path / f"run_{index}"
        config = tmp_path / f"benchmark_{index}.yaml"
        cfg = {
            "run_dir": str(run),
            "runtime": runtime_table_only(),
            "dataset": {"type": "csv_npz", "root": str(dataset), "cond_columns": ["power"], "targets": targets},
            "eval_protocol": {"mode": "primary_axis", "primary_split": "interp"},
            "preprocessing": {
                "split": {
                    "fixed_interp": {
                        "only": True,
                        "membership": {
                            "train": ["c0", "c1", "c2", "c3"],
                            "val": ["c4", "c5"],
                            "test": ["c6", "c7"],
                        },
                    }
                },
                "scalers": {
                    "target_transforms": {
                        target["id"]: {
                            "value_transform": "identity",
                            "scaler": "zscore",
                            "fit_scope": "plasma_only" if plasma else "all",
                            "clip": {"mode": "none"},
                        }
                        for target in targets
                    }
                },
            },
            "eval": {
                "primary_metric": "surrogate_quality_score" if plasma else "test_rmse_temperature",
                "objective_mode": "min",
                "mask_metrics": "plasma_only" if plasma else "none",
                "save_test_predictions": True,
                "quality_score": {
                    "mode": "spatial_huber",
                    "target_aggregation": "uniform_by_group" if plasma else "uniform_by_target",
                },
            },
            "inference": {"benchmark_probe": {"enabled": False}},
            "models": {"global_mlp": {"epochs": 1, "lr": rate, "model_cfg": {"hidden": [3], "dropout": 0}}},
            "train": {"loss": {"supervised": {"mask": "plasma_only" if plasma else "none"}}},
        }
        config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        assert main(["fit", "--config", str(config)]) == 0
        sources.append(
            {"name": f"rate {rate}", "model_id": "global_mlp", "leaderboard_csv": str(run / "leaderboard.csv")}
        )
    config = tmp_path / "compare.yaml"
    config.write_text(yaml.safe_dump({"compare": {"rows": sources, "output_dir": "comparison"}}), encoding="utf-8")
    output = compare(config)
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert float(rows[0]["objective_value"]) <= float(rows[1]["objective_value"])
    evidence_path = output.parent / "comparison_conditions.json"
    evidence = json.loads(evidence_path.read_text())
    assert evidence["evaluation"]["evaluation_region"] == ("plasma_only" if plasma else "all_domain")
    assert all(source["evidence"] == "validated_retained_pairs" for source in evidence["sources"])
    assert evidence["sources"][0]["retained_truth"] == evidence["sources"][1]["retained_truth"]
    assert evidence["evaluation"]["target_units"] == {target["id"]: target["units"] for target in targets}
    lane = tmp_path / "run_1/models/global_mlp/eval_protocol/interp"
    metadata = lane / "checkpoints/meta.json"
    saved_meta = metadata.read_bytes()
    metadata.write_text(json.dumps({**json.loads(saved_meta), "scaler_fit_split": "extrap"}), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint model or split"):
        compare(config)
    metadata.write_bytes(saved_meta)
    archive = lane / "eval/test_predictions.npz"
    original = archive.read_bytes()
    with np.load(archive, allow_pickle=False) as saved:
        names = saved["targets"].tolist()
        truth = {name: saved[f"true_{i}"].copy() for i, name in enumerate(names)}
        predictions = {name: saved[f"pred_{i}"].copy() for i, name in enumerate(names)}
        case_ids = saved["case_ids"].tolist()
        masks = saved["mask_plasma"].copy()
        potential_key = str(saved["potential_key"].item()) or None
        region = str(saved["metric_region"].item())

    def write_truth(values, domain):
        save_test_predictions(
            lane / "eval",
            checkpoint_meta=read_checkpoint_metadata(lane / "checkpoints"),
            case_ids=case_ids,
            targets=names,
            true_eval=values,
            pred_eval=predictions,
            mask_plasma=domain,
            potential_key=potential_key,
            metric_region=region,
        )

    if plasma:
        excluded = {name: values.copy() for name, values in truth.items()}
        excluded[names[0]][0, 0, 0, 0] = np.nan
        write_truth(excluded, masks)
        compare(config)
        assert json.loads(evidence_path.read_text())["evidence"]["retained_truth_compared_for_every_source"]
        changed_domain = masks.copy()
        changed_domain[..., -1, -1] = 0
        write_truth(truth, changed_domain)
        with pytest.raises(ValueError, match="Retained test truth or evaluation domain differs"):
            compare(config)
    changed_truth = {name: values.copy() for name, values in truth.items()}
    changed_truth[names[0]][0, 0, -1, -1] *= 1.1
    write_truth(changed_truth, masks)
    with pytest.raises(ValueError, match="Retained test truth or evaluation domain differs"):
        compare(config)
    archive.write_bytes(original)
    # Retention is optional. The remaining evidence must be described accurately.
    archive.unlink()
    compare(config)
    evidence = json.loads(evidence_path.read_text())
    assert evidence["sources"][1]["evidence"] == "metadata_only_or_partial"
    manifest = tmp_path / "run_1/manifest.json"
    saved = json.loads(manifest.read_text())
    saved["training"]["evaluation_protocol"]["objective_mode"] = "wrong"
    manifest.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="protocol differs from manifest"):
        compare(config)
