from __future__ import annotations

import csv
import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
import yaml

from plasma_surrogate.cli.main import main
from plasma_surrogate.pipeline.workflows import execute
from plasma_surrogate.eval.sanity_checks import evaluate_target_metrics
from plasma_surrogate.features.geometry_feature_store import hash_array, hash_json
from plasma_surrogate.models.checkpoint import read_checkpoint_metadata
from tests._config_presets import runtime_table_plus_structure
from tests._runtime_requirements import require_torch_runtime


@pytest.mark.torch_runtime
@pytest.mark.parametrize(
    ("varying_domain", "case_input_fields", "material_only_npz"),
    [(False, False, False), (True, False, False), (False, True, False), (False, True, True)],
    ids=["fixed-domain", "varying-domain", "material-field", "material-without-duplicate-mask"],
)
def test_benchmark_case_structures_replay_physical_fields_in_standalone_inference(
    tmp_path: Path,
    case_structure_dataset: tuple[Path, list[str], dict[str, float]],
    varying_domain: bool,
    case_input_fields: bool,
    material_only_npz: bool,
) -> None:
    require_torch_runtime()
    dataset, case_ids, held_out_cond = case_structure_dataset
    run_dir = tmp_path / "benchmark"
    models = ["ffno"] if varying_domain or case_input_fields else ["fno", "ffno"]
    if varying_domain:
        y, _ = np.indices((8, 8))
        np.save(dataset / "geometry/r_coords.npy", np.arange(8, dtype=np.float32) * 0.005)
        np.save(dataset / "geometry/z_coords.npy", np.arange(8, dtype=np.float32) * 0.01)
        for i, case_id in enumerate(case_ids):
            path = dataset / f"{case_id}-structure.npz"
            with np.load(path) as original:
                arrays = {name: original[name] for name in original.files if name not in {"valid_field_mask", "outside_mask"}}
            mask = (y > i % 3).astype(np.float32)
            arrays["mask_plasma"] = mask
            np.savez(path, **arrays)
    if case_input_fields:
        # Material maps vary at an identical operating point, so the automatic
        # condition-grouped split has only one group in this dataset.
        index_path = dataset / "index.csv"
        with index_path.open(newline="", encoding="utf-8") as source:
            index = csv.DictReader(source)
            columns = index.fieldnames
            rows = [dict(row, power=held_out_cond["power"]) for row in index]
        with index_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        y, x = np.indices((8, 8), dtype=np.float32)
        with np.load(dataset / f"{case_ids[0]}-structure.npz") as original:
            shared_geometry = {"mask_plasma": original["mask_plasma"]}
        material_maps = []
        for i, case_id in enumerate(case_ids):
            offset = i if i < 6 else 30 + i
            material = (0.5 + 0.1 * offset + 0.6 * (x >= 2 + (i % 3))).astype(np.float32)
            material_maps.append(material)
            np.savez(dataset / f"{case_id}-structure.npz", **({} if material_only_npz else shared_geometry), material_coefficient=material)
            np.savez(
                dataset / f"{case_id}-fields.npz",
                potential_v=8.0 + 2.0 * material + 0.3 * y,
                density_m3=(1.0 + 0.2 * material + y / 8.0) * 1e17,
            )
    targets = [
        {"id": "voltage", "source_key": "potential_v", "units": "V", "role": "potential"},
        {"id": "electrons", "source_key": "density_m3", "units": "m^-3", "role": "density_electron"},
    ]
    target_transforms = {
        target["id"]: {
            "value_transform": "identity",
            "scaler": "zscore",
            "fit_scope": "plasma_only" if varying_domain else "all",
            "clip": {"mode": "none"},
        }
        for target in targets
    }
    if varying_domain:
        target_transforms["voltage"].pop("scaler")
    profile = "geom_v1_mainline" if case_input_fields else "icp_struct_spatial_v1"
    membership = {"train": case_ids[:6], "val": case_ids[6:8], "test": case_ids[8:]}
    config = tmp_path / "benchmark.yaml"
    config.write_text(yaml.safe_dump({
        "run_dir": str(run_dir),
        "models": {
            name: {"model_cfg": {"n_modes": 2, "spectral_cfg": {"width": 4, "n_layers": 1}}}
            for name in models
        },
        "runtime": runtime_table_plus_structure(feature_profile=profile),
        "dataset": {
            "type": "csv_npz",
            "root": str(dataset),
            "cond_columns": ["power"],
            "targets": targets,
            "structure_npz_column": "structure_npz",
        },
        "eval": {
            "primary_metric": f"test_rmse_{targets[0]['id']}_plasma",
            "mask_metrics": "plasma_only", "save_test_predictions": True,
            **({
                "case_pairs": [{"reference": case_ids[8], "variant": case_ids[9]}],
            } if varying_domain else {}),
        },
        "eval_protocol": {"mode": "primary_axis", "primary_split": "interp"},
        "inference": {"benchmark_probe": {"enabled": True}},
        **({"task_spec": {"grid_spec": {"coord_units": {"r": "m", "z": "m"}}}} if varying_domain else {}),
        "preprocessing": {
            "split": {"seed": 1, "ratios": [0.6, 0.2, 0.2], "fixed_interp": {"membership": membership}},
            "scalers": {"target": "robust" if varying_domain else "zscore", "target_transforms": target_transforms},
            **({"coord_grid_source": "rz_linear"} if varying_domain else {}),
            "coord_features": {
                "enabled": True,
                "channels_from_profile": profile,
                "case_varying_domain": varying_domain,
                "distance_transform_stats": {"enabled": True, "fit_scope": "train_split"},
                "scaling": {
                    "enabled": True, "mode": "zscore", "fit_scope": "train_split",
                    **({"mask_scope": "all"} if case_input_fields else {}),
                },
                **({"case_input_fields": {"material_coefficient": "1"}} if case_input_fields else {}),
            },
        },
        "train": {
            "epochs": 1,
            "unet_like": {"batch_size_cases": 1},
        },
    }), encoding="utf-8")

    assert main(["fit", "--config", str(config)]) == 0
    evaluated = {}
    for model_name in models:
        archive_path = run_dir / "models" / model_name / "eval_protocol/interp/eval/test_predictions.npz"
        with np.load(archive_path, allow_pickle=False) as archive:
            evaluated[model_name] = {
                str(case_id): {str(target): archive[f"pred_{column}"][row].copy()
                               for column, target in enumerate(archive["targets"])}
                for row, case_id in enumerate(archive["case_ids"])
            }

    if case_input_fields:
        preprocessing = run_dir / "preprocessing"
        split_path = preprocessing / "split" / "split_interp_v1.json"
        assert json.loads(split_path.read_text(encoding="utf-8")) == membership
        assert list(split_path.parent.glob("split_*_v1.json")) == [split_path]
        scaler_lanes = preprocessing / "scalers" / "by_split"
        assert {path.name for path in scaler_lanes.iterdir() if path.is_dir()} == {"interp"}
        pack_path = preprocessing / "features" / "case_structure_feature_pack.npz"
        meta = json.loads(pack_path.with_name(f"{pack_path.stem}_meta.json").read_text(encoding="utf-8"))
        assert meta["case_input_fields"] == {"material_coefficient": "1"}
        assert meta["logical_channels"][-1] == "material_coefficient"
        with np.load(pack_path, allow_pickle=True) as pack:
            material_idx = list(pack["channels"]).index("material_coefficient")
            np.testing.assert_array_equal(pack["data"][:, material_idx], np.stack(material_maps))
        scaler_path = preprocessing / "scalers" / "by_split" / "interp" / "coord_feature_scaler.json"
        scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
        assert scaler["train_only"]
        assert scaler["channels"]["material_coefficient"]["mean"] == pytest.approx([
            np.mean(material_maps[:6], dtype=np.float64)
        ])

    if varying_domain or case_input_fields:
        targets_by_id = {target["id"]: target["source_key"] for target in targets}
        test_cases = case_ids[8:]
        truth = {key: [] for key in targets_by_id}
        masks = []
        for case_id in test_cases:
            with np.load(dataset / f"{case_id}-fields.npz") as fields:
                for key, source in targets_by_id.items():
                    truth[key].append(fields[source][None])
            with np.load(dataset / f"{case_id}-structure.npz") as structure:
                masks.append(np.load(dataset / "geometry/mask_plasma.npy") if material_only_npz else structure["mask_plasma"])
        rmse, _, _, flags = evaluate_target_metrics(
            target_vars=list(targets_by_id),
            true_eval={key: np.stack(values) for key, values in truth.items()},
            pred_eval={key: np.stack([evaluated["ffno"][case][key] for case in test_cases]) for key in targets_by_id},
            mask_plasma=np.stack(masks),
        )
        assert flags["target_metrics_valid"]
        with (run_dir / "leaderboard.csv").open(newline="", encoding="utf-8") as handle:
            scores, = csv.DictReader(handle)
        for key, value in rmse.items():
            assert float(scores[f"test_rmse_{key}_plasma"]) == pytest.approx(value)
        if varying_domain:
            reference, variant = test_cases
            summary_path = run_dir / "models" / "ffno" / "eval_protocol" / "interp" / "summary.json"
            response = json.loads(summary_path.read_text(encoding="utf-8"))["case_pairs"]
            assert response["region"] == "plasma_intersection"
            pair, = response["pairs"]
            assert (pair["reference"], pair["variant"]) == (reference, variant)
            intersection = (masks[0] > 0.5) & (masks[1] > 0.5)
            assert pair["active_cells"] == np.count_nonzero(intersection)
            for key in targets_by_id:
                true_delta = truth[key][1].astype(np.float64) - truth[key][0]
                variant_prediction = evaluated["ffno"][variant][key].astype(np.float64)
                pred_delta = variant_prediction - evaluated["ffno"][reference][key]
                error = (pred_delta - true_delta)[0, intersection]
                metrics = pair["targets"][key]
                assert metrics["rmse"] == pytest.approx(np.sqrt(np.mean(error ** 2)))
                assert metrics["relative_l2"] == pytest.approx(
                    np.linalg.norm(error) / np.linalg.norm(true_delta[0, intersection])
                )

    if varying_domain:
        task_spec = json.loads((run_dir / "preprocessing/schema.json").read_text(encoding="utf-8"))
        rz = np.stack(np.meshgrid(
            np.load(dataset / "geometry/r_coords.npy"), np.load(dataset / "geometry/z_coords.npy"), indexing="xy",
        ))
        expected_grid = {
            "axes_order": ["z", "r"], "coord_components": ["r", "z"], "shape": [8, 8],
            "coord_system": "rz", "coord_source": "rz_linear", "coord_units": {"r": "m", "z": "m"},
            "coord_grid_hash": hash_array(rz),
        }
        assert {key: task_spec["grid_spec"][key] for key in expected_grid} == expected_grid
        assert {item["id"]: item["units"] for item in task_spec["targets"]} == {"voltage": "V", "electrons": "m^-3"}
        scalers = json.loads((run_dir / "preprocessing/scalers/by_split/interp/y_scalers.json").read_text())
        assert {key: cfg["type"] for key, cfg in scalers.items()} == {"voltage": "robust", "electrons": "zscore"}

    requests = tmp_path / "requests"
    requests.mkdir()
    (dataset / "index.csv").unlink()
    (run_dir / "preprocessing" / "features" / "case_structure_feature_pack.npz").unlink()
    for fields_file in dataset.glob("*-fields.npz"):
        fields_file.unlink()
    if varying_domain:
        lane = run_dir / "models" / "ffno" / "eval_protocol" / "interp"
        checkpoint_dir = lane / "checkpoints"
        held_out = lane / "eval" / "test_predictions.npz"
        saved_digest = sha256(held_out.read_bytes()).hexdigest()
        checkpoint_hash = hash_json(read_checkpoint_metadata(checkpoint_dir))
        with np.load(held_out) as saved:
            assert saved["checkpoint_hash"].item() == checkpoint_hash
            assert saved["case_ids"].tolist() == test_cases
            assert saved["targets"].tolist() == list(targets_by_id)
            for i, key in enumerate(targets_by_id):
                np.testing.assert_array_equal(saved[f"true_{i}"], np.stack(truth[key]))
                np.testing.assert_array_equal(
                    saved[f"pred_{i}"], np.stack([evaluated["ffno"][case][key] for case in test_cases])
                )
        evaluation_request = requests / "evaluate.yaml"
        evaluation_request.write_text(yaml.safe_dump({'run_dir': str(run_dir), 'evaluation': {'case_pairs': [{'reference': variant, 'variant': reference}]}, 'checkpoint_dir': checkpoint_dir.relative_to(run_dir).as_posix()}), encoding="utf-8")
        assert main(["evaluate", "--config", str(evaluation_request)]) == 0
        reevaluated = json.loads((lane / "eval" / "summary.json").read_text(encoding="utf-8"))
        assert reevaluated["checkpoint_hash"] == checkpoint_hash
        assert reevaluated["rmse_plasma"] == pytest.approx(rmse)
        reversed_pair, = reevaluated["case_pairs"]["pairs"]
        assert (reversed_pair["reference"], reversed_pair["variant"]) == (variant, reference)
        assert reversed_pair["targets"] == pair["targets"]
        assert sha256(held_out.read_bytes()).hexdigest() == saved_digest
        assert hash_json(read_checkpoint_metadata(checkpoint_dir)) == checkpoint_hash
        # The case NPZ supplies the domain at inference; the base grid still supplies coordinates.
        mask_path = dataset / "geometry" / "mask_plasma.npy"
        base_mask = np.load(mask_path)
        base_mask[-1] = 0.0
        np.save(mask_path, base_mask)
    single_id, batch_id = case_ids[8:]
    copyfile(dataset / f"{single_id}-structure.npz", requests / "single.npz")
    batch_dir = requests / "batch"
    batch_dir.mkdir()
    copyfile(dataset / f"{batch_id}-structure.npz", batch_dir / "batch.npz")
    with (batch_dir / "cases.csv").open("w", newline="", encoding="utf-8") as f:
        batch_cases = csv.writer(f)
        batch_cases.writerow(["case_id", "power", "structure_file"])
        batch_cases.writerow([batch_id, held_out_cond["power"], "batch.npz"])

    for model_name in models:
        checkpoint = run_dir / "models" / model_name / "eval_protocol" / "interp" / "checkpoints"
        lane_summary = json.loads((checkpoint.parent / "summary.json").read_text(encoding="utf-8"))
        assert lane_summary["probe_skip_reason"] == "benchmark_probe_optimization_unavailable_for_case_structure"
        assert set(evaluated[model_name]) == set(case_ids[8:])
        request = requests / f"{model_name}.yaml"
        request_cfg = {
            "run_dir": str(run_dir),
            "checkpoint_dir": checkpoint.relative_to(run_dir).as_posix(),
            "inference": {
                "single": {"case_id": single_id, "cond": held_out_cond, "geom": {"structure_npz": "single.npz"}},
                "batch": {"csv": {
                    "path": "batch/cases.csv", "case_id_column": "case_id",
                    "cond_columns": ["power"], "structure_npz_column": "structure_file",
                }},
                "qoi": {"enabled": False},
            },
        }
        request.write_text(yaml.safe_dump(request_cfg), encoding="utf-8")
        assert main(["predict", "--config", str(request)]) == 0
        prediction_dir = checkpoint.parent / "predictions"
        rows = json.loads((prediction_dir / "cases_summary.json").read_text(encoding="utf-8"))["cases"]
        assert [(row["role"], row["case_id"]) for row in rows] == [("single", single_id), ("batch", batch_id)]
        predictions = []
        for row in rows:
            assert row["metadata"]["inputs"]["conditions"] == ["power"]
            if case_input_fields:
                assert row["metadata"]["inputs"]["case_input_fields"] == {"material_coefficient": "1"}
                assert "material_coefficient" in row["metadata"]["inputs"]["spatial_channels"]
            structure_path = Path(row["geom"]["structure_npz"])
            assert row["diagnostics"]["structure_sha256"] == sha256(structure_path.read_bytes()).hexdigest()
            if varying_domain:
                with np.load(structure_path) as structure:
                    assert row["diagnostics"]["n_active"] == int(np.count_nonzero(structure["mask_plasma"]))
                unavailable = row["diagnostics"]["diagnostic_unavailable_reasons"]
                assert unavailable["bc_potential_mae"] == "missing_dirichlet_data"
                assert unavailable["potential_grid_laplacian_mae"] == "missing_case_permittivity"
            prediction_file = prediction_dir / "single" / row["case_key"] / "fields_phys.npz"
            with np.load(prediction_file) as fields:
                assert fields.files[:len(targets)] == [target["id"] for target in targets]
                for target in targets:
                    key = target["id"]
                    expected = evaluated[model_name][row["case_id"]][key]
                    assert np.isfinite(fields[key]).all()
                    np.testing.assert_allclose(fields[key], expected, rtol=2e-6, atol=1e-6)
                predictions.append(fields["voltage"])
        assert not np.allclose(predictions[0], predictions[1])
        if case_input_fields:
            single_path = requests / "single.npz"
            with np.load(single_path) as structure:
                incomplete_structure = {key: structure[key] for key in structure.files if key != "material_coefficient"}
            np.savez(single_path, **incomplete_structure)
            with pytest.raises(ValueError, match="material_coefficient"):
                main(["predict", "--config", str(request)])
        if model_name == models[0]:
            del request_cfg["inference"]["single"]["geom"]
            request.write_text(yaml.safe_dump(request_cfg), encoding="utf-8")
            with pytest.raises(ValueError, match=r"geom\.structure_npz is required"):
                main(["predict", "--config", str(request)])


@pytest.mark.torch_runtime
def test_pod_case_structure_descriptor_replays_held_out_predictions(
    tmp_path: Path,
    case_structure_dataset: tuple[Path, list[str], dict[str, float]],
) -> None:
    require_torch_runtime()
    dataset, case_ids, held_out_cond = case_structure_dataset
    run_dir = tmp_path / "pod"
    config = tmp_path / "pod.yaml"
    targets = [
        {"id": "voltage", "source_key": "potential_v", "units": "V", "role": "potential"},
        {"id": "electrons", "source_key": "density_m3", "units": "m^-3", "role": "density_electron"},
    ]
    target_ids = [target["id"] for target in targets]
    config.write_text(yaml.safe_dump({
        "run_dir": str(run_dir),
        "runtime": runtime_table_plus_structure(
            adapter_mode="descriptor_branch", descriptor_profile="struct_desc_v2"
        ),
        "dataset": {
            "type": "csv_npz",
            "root": str(dataset),
            "cond_columns": ["power"],
            "targets": targets,
            "structure_npz_column": "structure_npz",
        },
        "preprocessing": {
            "split": {
                "seed": 1,
                "ratios": [0.6, 0.2, 0.2],
                "fixed_interp": {"membership": {"train": case_ids[:6], "val": case_ids[6:8], "test": case_ids[8:]}},
            },
            "scalers": {"fit_split": "interp", "target_transforms": {
                name: {"value_transform": "identity", "scaler": "zscore", "fit_scope": "all", "clip": {"mode": "none"}}
                for name in target_ids
            }},
        },
        "seed": 7,
        "models": {"deeponet_pod": {
            "epochs": 1,
            "target_vars": target_ids,
            "model_cfg": {"hidden_dim": 8, "latent_dim": 4, "basis": {"rank": 4}},
        }},
    }), encoding="utf-8")
    assert main(["fit", "--config", str(config)]) == 0
    (dataset / "index.csv").unlink()
    for fields_file in dataset.glob("*-fields.npz"):
        fields_file.unlink()

    request = tmp_path / "pod-infer.yaml"
    request.write_text(yaml.safe_dump({
        "run_dir": str(run_dir),
        "inference": {
            "batch": {"enabled": True, "cases": [
                {"case_id": case_id, "cond": held_out_cond,
                 "geom": {"structure_npz": f"dataset/{case_id}-structure.npz"}}
                for case_id in case_ids[8:]
            ]},
            "qoi": {"enabled": False},
        },
    }), encoding="utf-8")
    infer_out = execute("predict", request)
    rows = json.loads(Path(infer_out["cases_summary"]["json"]).read_text(encoding="utf-8"))["cases"]
    assert [row["case_id"] for row in rows] == case_ids[8:]
    with np.load(run_dir / "eval" / "test_predictions.npz") as expected:
        assert expected["case_ids"].tolist() == case_ids[8:]
        assert expected["targets"].tolist() == target_ids
        assert not np.allclose(expected["pred_0"][0], expected["pred_0"][1])
        for case_index, row in enumerate(rows):
            fields_path = run_dir / "inference" / "single" / row["case_key"] / "fields_phys.npz"
            with np.load(fields_path) as fields:
                assert [name for name in fields.files if name in target_ids] == target_ids
                for target_index, name in enumerate(target_ids):
                    np.testing.assert_allclose(
                        fields[name], expected[f"pred_{target_index}"][case_index], rtol=2e-6, atol=1e-6
                    )

    # Descriptor inputs can change the mask without supplying matching permittivity.
    with np.load(dataset / f"{case_ids[8]}-structure.npz") as original:
        structure = dict(original)
    structure["mask_plasma"][-1] = 0
    structure["outside_mask"] = 1.0 - structure["mask_plasma"]
    np.savez(dataset / "changed-mask.npz", **structure)
    request.write_text(yaml.safe_dump({
        "run_dir": str(run_dir),
        "inference": {
            "single": {
                "cond": held_out_cond,
                "geom": {"structure_npz": "dataset/changed-mask.npz"},
            },
            "qoi": {"enabled": False},
        },
    }), encoding="utf-8")
    changed = execute("predict", request)
    result = json.loads(Path(changed["cases_summary"]["json"]).read_text(encoding="utf-8"))["cases"][0]
    assert result["diagnostics"]["n_active"] == int(np.count_nonzero(structure["mask_plasma"]))
    assert result["diagnostics"]["diagnostic_unavailable_reasons"]["potential_grid_laplacian_mae"] == (
        "missing_case_permittivity"
    )
