"""Independent raw-input check of the completed public 550-case spatial fit."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from plasma_surrogate.core.run_bundle import RunBundleLoader

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "runs/foundation_teacher_preparation_20261123"
CONFIGS = BASE / "prepared_configs"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def moments(rows):
    # Merge physical raw-input groups in f64, independently of the product's
    # concatenated StandardScaler fit. Repeated operation rows retain weight.
    sources = Counter(row["structure_npz"] for row in rows)
    count, mean, m2 = 0, 0., 0.
    for filename, repeats in sources.items():
        with np.load(filename, allow_pickle=False) as source:
            values = source["union_sdf"].astype(np.float64)
        n = values.size * repeats
        group_mean = float(values.mean())
        group_m2 = float(np.sum((values - group_mean) ** 2)) * repeats
        if count == 0:
            count, mean, m2 = n, group_mean, group_m2
        else:
            delta = group_mean - mean
            m2 += group_m2 + delta * delta * count * n / (count + n)
            mean += delta * n / (count + n)
            count += n
    return {"case_count": len(rows), "unique_input_files": len(sources),
            "active_input_values": count, "mean_cm": mean,
            "std_cm": float(np.sqrt(m2 / count))}


cfg = yaml.safe_load((CONFIGS / "preprocess_union_sdf_cm_clean550.yaml").read_text(encoding="utf-8"))
run = Path(cfg["run_dir"])
bundle = RunBundleLoader.load(run, load_model=False)
with Path(cfg["dataset"]["index_csv"]).open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))
membership = read_json(cfg["preprocessing"]["split"]["fixed_interp"]["path"])
assert bundle.split("interp") == membership
bundle.verify_scaler_training_cases("interp", membership["train"])
assert {key: len(value) for key, value in membership.items()} == {"train": 400, "val": 75, "test": 75}
assert bundle.cond_schema_obj().order == ["pp", "pp0"]
assert bundle.schemas["output_layout"]["vars"] == ["ne", "ni", "Te", "phi"]
assert bundle.task_spec.grid_spec.coord_units == {"r": "cm", "z": "cm"}
assert bundle.task_spec.grid_spec.coord_source == "rz_linear"
assert bundle.task_spec.units == {"ne": "m^-3", "ni": "m^-3", "Te": "eV", "phi": "V"}
assert not (run / "checkpoints").exists()
meta = bundle.schemas["case_structure_feature_pack_meta"]
assert meta["logical_channels"] == ["x", "y", "union_sdf"]
assert meta["case_channels"] == ["union_sdf"]
assert meta["case_input_fields"] == {"union_sdf": "cm"}
assert meta["case_ids"] == [row["case_id"] for row in rows]
assert meta["case_shape"] == [550, 1, 440, 600]
assert meta["case_feature_varies"] is True

pack = bundle.schemas["case_structure_feature_pack"]
data = np.asarray(pack["data"])
assert data.shape == (550, 1, 440, 600)
cached = {}
for position, row in enumerate(rows):
    path = row["structure_npz"]
    if path not in cached:
        with np.load(path, allow_pickle=False) as source:
            cached[path] = source["union_sdf"].copy()
    np.testing.assert_array_equal(data[position, 0], cached[path])

train_ids = set(membership["train"])
train_rows = [row for row in rows if row["case_id"] in train_ids]
train_stats, all_stats = moments(train_rows), moments(rows)
scalers = run / "preprocessing/scalers/by_split/interp"
feature_scaler = read_json(scalers / "coord_feature_scaler.json")
assert feature_scaler["fit_split"] == "interp"
assert feature_scaler["fit_train_case_count"] == 400
assert feature_scaler["train_only"] is True
assert feature_scaler["mask_scope"] == "all"
assert feature_scaler["distance_transform_effective"]["mode"] == "raw"
fitted = feature_scaler["channels"]["union_sdf"]
np.testing.assert_allclose(fitted["mean"], [train_stats["mean_cm"]], rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(fitted["std"], [train_stats["std_cm"]], rtol=1e-12, atol=1e-12)
table = BASE / "prepared_runs/preprocess_table_clean550/preprocessing/scalers/by_split/interp"
assert read_json(scalers / "y_scalers.json") == read_json(table / "y_scalers.json")
cond = read_json(scalers / "cond_scaler.json")
assert cond["fit_train_case_count"] == 400
assert cond["fit_train_case_ids_hash"] == read_json(table / "cond_scaler.json")["fit_train_case_ids_hash"]

result = {
    "status": "passed", "entrypoint": "python -m plasma_surrogate preprocess",
    "config": str(CONFIGS / "preprocess_union_sdf_cm_clean550.yaml"),
    "run_dir": str(run), "case_count": 550,
    "split_sizes": {key: len(value) for key, value in membership.items()},
    "condition_order": ["pp", "pp0"], "logical_input_order": meta["logical_channels"],
    "case_input_fields": meta["case_input_fields"],
    "target_order": bundle.schemas["output_layout"]["vars"],
    "target_units": bundle.task_spec.units,
    "grid_units": bundle.task_spec.grid_spec.coord_units,
    "stored_case_input_arrays_exact_to_all_550_source_rows": True,
    "raw_source_sdf_statistics_train400": train_stats,
    "raw_source_sdf_statistics_all550_for_contrast_only": all_stats,
    "saved_sdf_mean_cm": fitted["mean"], "saved_sdf_std_cm": fitted["std"],
    "train_only_fit_verified_independently": True,
    "same_target_transforms_as_table550": True,
    "same_training_case_identity_as_table550": True,
    "scaler_training_case_ids_hash": cond["fit_train_case_ids_hash"],
    "training_performed": False, "checkpoint_created": False,
    "product_source_changed": False, "original_data_changed": False,
    "verification_source": str(Path(__file__)),
    "verification_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
(CONFIGS / "full_spatial_preprocess_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
