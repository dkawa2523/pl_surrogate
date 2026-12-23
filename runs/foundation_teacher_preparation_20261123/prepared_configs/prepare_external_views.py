"""Run only after both new compact cohorts and their existing audits finish."""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import yaml

from plasma_surrogate.infer.engine import InferenceEngine

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "runs/foundation_teacher_preparation_20261123"
CONFIGS = BASE / "prepared_configs"
REFERENCE = BASE / "new_reference"
OUT = BASE / "prepared_external_views"
TARGET_UNITS = {"ne": "m^-3", "ni": "m^-3", "Te": "eV", "phi": "V"}
TARGETS = list(TARGET_UNITS)
COIL_KEYS = ("active", "r_center", "z_center", "width", "height")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_rows(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def completed_compact(label, root, case_file, expected_count, r, z, mask):
    # Read observed artifacts and numeric payloads; a completion label alone
    # is insufficient, and a partially written compact index is not accepted.
    quality = read_json(REFERENCE / f"{label}_compact_quality.json")
    audit = read_json(REFERENCE / f"{label}_compact_independent_audit.json")
    if (quality["trust_status"] != "accepted" or quality["failure_count"] != 0
            or audit["status"] != "passed" or audit["case_count"] != expected_count):
        raise ValueError(f"Compact cohort is not verified: {label}")
    summary = read_json(root / "conversion_summary.json")
    if summary["n_cases"] != expected_count or summary["preserve_target_values"] is not True:
        raise ValueError(f"Unexpected cohort size or target conversion: {label}")
    for name in TARGETS:
        if summary["targets"][name]["units"] != TARGET_UNITS[name] or summary["targets"][name]["floor"] is not None:
            raise ValueError(f"Unexpected target unit/floor: {label}/{name}")
    design = read_rows(case_file)
    cases = read_rows(root / "index.csv")
    ids = [row["case_id"] for row in cases]
    if len(ids) != expected_count or len(set(ids)) != expected_count or set(ids) != {row["case_id"] for row in design}:
        raise ValueError(f"Compact cases differ from the predeclared cohort: {label}")
    by_id = {row["case_id"]: row for row in design}
    evidence = {case["case_id"]: case for case in audit["cases"]}
    verified = []
    for row in cases:
        case_id = row["case_id"]
        expected = by_id[case_id]
        field, structure = root / row["fields_npz"], root / row["structure_npz"]
        if not field.is_file() or not structure.is_file():
            raise FileNotFoundError(f"Missing compact payload: {case_id}")
        if (sha(field) != evidence[case_id]["fields_file_sha256"]
                or sha(structure) != evidence[case_id]["structure_file_sha256"]):
            raise ValueError(f"Payload changed after independent audit: {case_id}")
        with np.load(structure, allow_pickle=False) as pack:
            np.testing.assert_array_equal(pack["r_coords"], r)
            np.testing.assert_array_equal(pack["z_coords"], z)
            np.testing.assert_array_equal(pack["mask_plasma"] > .5, mask)
        with np.load(field, allow_pickle=False) as pack:
            for name in TARGETS:
                values = pack[name]
                if values.shape != (440, 600) or values.dtype != np.float32 or not np.isfinite(values[mask]).all():
                    raise ValueError(f"Invalid new teacher representation: {case_id}/{name}")
                np.testing.assert_array_equal(pack[f"valid_{name}"] > .5, mask)
        for key in ("pp", "pp0"):
            if float(row[key]) != float(expected[key]):
                raise ValueError(f"Process input changed: {case_id}/{key}")
        verified.append((row, expected, field, structure))
    return verified, {"cohort": label, "case_count": expected_count,
                      "quality_sha256": sha(REFERENCE / f"{label}_compact_quality.json"),
                      "audit_sha256": sha(REFERENCE / f"{label}_compact_independent_audit.json"),
                      "index_sha256": sha(root / "index.csv"), "all_payloads_rechecked": True}


def prepare_rows(verified, shape_inputs, r, z, generator):
    new_rows = []
    for row, expected, field, structure in verified:
        layout = expected["layout_id"]
        coil_path = REFERENCE / "design" / expected["coil_layout_csv"]
        coils = [item for item in read_rows(coil_path) if int(float(item["active"])) == 1]
        coils.sort(key=lambda item: float(item["r_center"]))
        if len(coils) != int(float(expected["nncoil"])):
            raise ValueError(f"Coil source count mismatch: {row['case_id']}")
        sdf = generator.union_sdf(coils, r.astype(float), z.astype(float))
        sdf_path = shape_inputs / f"{layout}.npz"
        if sdf_path.exists():
            with np.load(sdf_path, allow_pickle=False) as pack:
                np.testing.assert_array_equal(pack["union_sdf"], sdf)
        else:
            np.savez_compressed(sdf_path, union_sdf=sdf)
        result = dict(row, fields_npz=str(field), structure_npz=str(structure),
                      source_structure_npz=str(structure), source_split_original=row["source_split"], source_split="test",
                      layout_id=layout, layout_kind=expected["layout_kind"], base_case_id=layout, split_group=layout,
                      coil_layout_csv=str(coil_path), union_sdf_cm_npz=str(sdf_path),
                      off_state_candidate="", off_state_status="not classified by this preparation; every new case retained")
        for slot in range(6):
            values = ((1, *(float(coils[slot][key]) for key in COIL_KEYS[1:])) if slot < len(coils) else (0, 0., 0., 0., 0.))
            result.update({f"coil_{slot + 1:02d}_{key}": value for key, value in zip(COIL_KEYS, values)})
        new_rows.append(result)
    return new_rows


def make_view(name, external, old_table, old_spatial, old_membership):
    directory = OUT / name
    directory.mkdir()
    kept = set(old_membership["train"] + old_membership["val"])
    membership = {"train": old_membership["train"], "val": old_membership["val"],
                  "test": [row["case_id"] for row in external]}
    assert len(membership["train"]) == 400 and len(membership["val"]) == 75
    assert not kept.intersection(membership["test"])
    membership_path = directory / "split_membership.json"
    save_json(membership_path, membership)
    configurations = {}
    for label, original in (("table", old_table), ("union_sdf_cm", old_spatial)):
        spatial = label == "union_sdf_cm"
        retained = [row for row in original if row["case_id"] in kept]
        appended = [dict(row, structure_npz=row["union_sdf_cm_npz"]) if spatial else dict(row) for row in external]
        combined = retained + appended
        assert len(combined) == 475 + len(external)
        assert len({row["case_id"] for row in combined}) == len(combined)
        index_path = directory / f"index_{label}.csv"
        write_rows(index_path, combined)
        cfg = yaml.safe_load((CONFIGS / f"preprocess_{label}_clean550.yaml").read_text(encoding="utf-8"))
        cfg["run_dir"] = str(BASE / "prepared_runs" / f"preprocess_{label}_{name}")
        cfg["dataset"]["root"] = str(directory)
        cfg["dataset"]["index_csv"] = str(index_path)
        cfg["preprocessing"]["split"]["fixed_interp"]["path"] = str(membership_path)
        cfg["task_spec"]["metadata"].update(
            cohort=name, fixed_existing_training_cases=400, fixed_existing_validation_cases=75,
            new_test_case_count=len(external), historical_test75="preserved in original clean550, not included in this new-test view",
            test_policy="never use these new test teachers for parameter/model selection; cohorts are not pooled")
        config = directory / f"preprocess_{label}.yaml"
        config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        configurations[label] = str(config)
    return {"case_count": 475 + len(external), "split_sizes": {key: len(value) for key, value in membership.items()},
            "membership": str(membership_path), "configs": configurations, "preprocess_executed": False,
            "training_executed": False}


def reuse_smoke(first, r, z, mask):
    demonstration = {}
    for label in ("table", "union_sdf_cm"):
        run = BASE / "prepared_runs" / f"smoke_{label}_12"
        checkpoint = run / "checkpoints"
        before = {path.name: sha(path) for path in checkpoint.iterdir() if path.is_file()}
        config = yaml.safe_load((CONFIGS / f"smoke_{label}_12.yaml").read_text(encoding="utf-8"))
        cond = {key: float(first[key]) for key in config["dataset"]["cond_columns"]}
        geom = {"structure_npz": first["union_sdf_cm_npz"]} if label == "union_sdf_cm" else {}
        output = OUT / "saved_smoke_demo" / label
        engine = InferenceEngine.from_run(run, output_dir=output,
                                         inference={"qoi": {"enabled": False}, "derived_fields": []})
        result = engine.single_run(cond=cond, geom=geom, axis={"mode": "steady", "value": 0.}, save_outputs=True)
        # The declared four teachers are required; existing prediction heads
        # may additionally return auxiliary boundary fields such as phi_bc_ext.
        assert set(TARGETS).issubset(result.fields_phys)
        assert result.metadata["cond"] == cond
        assert result.metadata["grid"]["coord_units"] == {"r": "cm", "z": "cm"}
        assert result.metadata["targets"] == [{"id": key, "units": TARGET_UNITS[key]} for key in TARGETS]
        rr, zz = np.meshgrid(r, z, indexing="xy")
        np.testing.assert_array_equal(result.geometry["coord_grid"], np.stack([rr, zz]))
        np.testing.assert_array_equal(result.geometry["mask_plasma"] > .5, mask)
        with np.load(output / result.artifacts["fields_phys"], allow_pickle=False) as saved:
            for key in TARGETS:
                assert result.fields_phys[key].shape == (1, 440, 600) and np.isfinite(result.fields_phys[key]).all()
                np.testing.assert_array_equal(saved[key], result.fields_phys[key])
        stored_metadata = read_json(output / result.artifacts["metadata"])
        assert stored_metadata["cond"] == cond and stored_metadata["targets"] == result.metadata["targets"]
        if geom:
            assert stored_metadata["inputs"]["case_input_fields"] == {"union_sdf": "cm"}
            assert stored_metadata["geom"]["structure_sha256"] == sha(first["union_sdf_cm_npz"])
        assert before == {path.name: sha(path) for path in checkpoint.iterdir() if path.is_file()}
        demonstration[label] = {"case_id": first["case_id"], "output_dir": str(output), "artifacts": result.artifacts,
                                "teacher_reference": first["fields_npz"], "teacher_reference_sha256": sha(first["fields_npz"]),
                                "actual_conditions": cond, "actual_geometry": geom,
                                "four_fields_coordinates_units_and_inputs_verified": True,
                                "checkpoint_files_unchanged": True, "training_performed": False,
                                "performance_acceptance": False, "test_metric_used_for_selection": False}
    return demonstration


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Preserve existing preparation: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    status = {"status": "validating_inputs_not_ready", "script_sha256": sha(__file__)}
    save_json(OUT / "preparation_status.json", status)
    try:
        old_root = ROOT / "data/outputs_icp_v43_structure_600_csv_npz_causal_em_pabs_v1"
        r, z = np.load(old_root / "geometry/r_coords.npy"), np.load(old_root / "geometry/z_coords.npy")
        mask = np.load(old_root / "geometry/mask_plasma.npy") > .5
        cohorts = [
            ("primary", ROOT / "data/outputs_icp_foundation_reference_20261123_csv_npz", REFERENCE / "design/cases_primary.csv", 30),
            ("geometry_center", ROOT / "data/outputs_icp_foundation_geometry_center_20261123_csv_npz", REFERENCE / "design/cases_geometry_center.csv", 10),
        ]
        verified, audits = {}, []
        for label, root, case_file, size in cohorts:
            verified[label], report = completed_compact(label, root, case_file, size, r, z, mask)
            audits.append(report)
        shape_inputs = OUT / "new_shape_inputs"
        shape_inputs.mkdir()
        spec = importlib.util.spec_from_file_location("recorded_sdf_generator", CONFIGS / "build_prepared.py")
        generator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generator)
        center = prepare_rows(verified["geometry_center"], shape_inputs, r, z, generator)
        mixed = prepare_rows(verified["primary"], shape_inputs, r, z, generator)
        assert len(list(shape_inputs.glob("*.npz"))) == 10
        old_membership = read_json(BASE / "existing_v43_cohorts/split_membership_clean_550.json")
        old_table = read_rows(BASE / "existing_v43_cohorts/index_clean_550.csv")
        old_spatial = read_rows(BASE / "prepared_input_views/union_sdf_cm/index_clean_550.csv")
        status["cohorts"] = {
            "geometry485": make_view("geometry485", center, old_table, old_spatial, old_membership),
            "mixed505": make_view("mixed505", mixed, old_table, old_spatial, old_membership),
        }
        status["input_and_teacher_audits"] = audits
        status["saved_smoke_reuse"] = reuse_smoke(center[0], r, z, mask)
        status.update(status="ready", original_assets_modified=False, new_test_cohorts_pooled=False,
                      full_training_performed=False, recipe_budget_selected=False)
    except Exception as error:
        status.update(status="failed_not_ready", error=repr(error))
        raise
    finally:
        save_json(OUT / "preparation_status.json", status)
    print(json.dumps({"status": status["status"], "record": str(OUT / "preparation_status.json")}, indent=2))


if __name__ == "__main__":
    main()
