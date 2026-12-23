"""One recorded experiment preparation; uses existing public CLI stages only."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "runs/foundation_teacher_preparation_20261123"
CONFIGS = BASE / "prepared_configs"
COHORT = BASE / "existing_v43_cohorts"
SOURCE = ROOT / "data/outputs_icp_v43_structure_600_csv_npz_causal_em_pabs_v1"
VIEW = BASE / "prepared_input_views/union_sdf_cm"
RUNS = BASE / "prepared_runs"
COIL_COLUMNS = [f"coil_{i:02d}_{key}" for i in range(1, 7)
                for key in ("active", "r_center", "z_center", "width", "height")]
TARGETS = [
    {"id": "ne", "units": "m^-3", "role": "density_electron"},
    {"id": "ni", "units": "m^-3", "role": "density_ion"},
    {"id": "Te", "units": "eV", "role": "temperature_electron"},
    {"id": "phi", "units": "V", "role": "potential"},
]


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def write_rows(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def union_sdf(coils, r, z):
    """Signed Euclidean distance to the union of axis-aligned rectangles, cm."""
    distance = np.full((len(z), len(r)), np.inf, dtype=np.float64)
    for coil in coils:
        qr = np.abs(r[None, :] - float(coil["r_center"])) - float(coil["width"]) / 2
        qz = np.abs(z[:, None] - float(coil["z_center"])) - float(coil["height"]) / 2
        single = np.hypot(np.maximum(qr, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qr, qz), 0)
        distance = np.minimum(distance, single)
    if not np.isfinite(distance).all():
        raise ValueError("SDF generation requires finite coil geometry and coordinates")
    return distance.astype(np.float32)


def make_inputs(rows):
    if VIEW.exists() and any(VIEW.iterdir()):
        raise FileExistsError(VIEW)
    (VIEW / "structure").mkdir(parents=True)
    r = np.load(SOURCE / "geometry/r_coords.npy").astype(np.float64)
    z = np.load(SOURCE / "geometry/z_coords.npy").astype(np.float64)
    assert r.shape == (600,) and z.shape == (440,)
    layouts = {}
    generated = []
    for row in rows:
        lid = row["layout_id"]
        if lid in layouts:
            continue
        coils = [x for x in read_rows(row["coil_layout_csv"]) if int(float(x["active"])) == 1]
        sdf = union_sdf(coils, r, z)
        # Independent sign/containment check against the raw physical boxes.
        occupancy = np.zeros(sdf.shape, dtype=bool)
        for coil in coils:
            occupancy |= ((np.abs(r[None, :] - float(coil["r_center"])) <= float(coil["width"]) / 2)
                          & (np.abs(z[:, None] - float(coil["z_center"])) <= float(coil["height"]) / 2))
        np.testing.assert_array_equal(sdf <= 0, occupancy)
        path = VIEW / "structure" / f"{lid}.npz"
        np.savez_compressed(path, union_sdf=sdf)
        layouts[lid] = path
        generated.append({"layout_id": lid, "source_coil_csv": row["coil_layout_csv"],
                          "source_sha256": digest(row["coil_layout_csv"]), "path": str(path),
                          "sha256": digest(path), "min_cm": float(sdf.min()), "max_cm": float(sdf.max()),
                          "inside_cells": int(occupancy.sum())})
    sdf_rows = [dict(row, source_structure_npz=row["structure_npz"], structure_npz=str(layouts[row["layout_id"]]))
                for row in rows]
    write_rows(VIEW / "index_clean_550.csv", sdf_rows)
    save_json(VIEW / "input_generation.json", {
        "status": "verified", "layout_count": len(layouts), "case_count": len(rows), "units": "cm",
        "shape": [440, 600], "definition": "analytic Euclidean rectangle-union signed distance; negative inside",
        "teacher_fields_used": False, "source_assets_modified": False, "cases": generated,
        "historical_union_sdf": "Existing NPZ union_sdf uses converter grid-index distances; it is neither relabeled nor overwritten.",
        "producer": str(Path(__file__)), "producer_sha256": digest(__file__),
    })
    return sdf_rows


def base_config(name, spatial, *, index, membership, run_dir):
    metadata = {
        "purpose": "surrogate-foundation teacher preparation; not an accuracy acceptance run",
        "cohort": "clean physical-geometry holdout; fixed source assignments",
        "teacher_temperature": {"source_expression": "plas.Te", "source_unit": "V",
                                "declared_target_unit": "eV", "numeric_conversion": "none",
                                "meaning": "electron-temperature voltage Te=kBT/e; same numeric electron energy in eV"},
        "coordinate_unit": "cm", "original_teacher_values_modified": False,
    }
    cfg = {
        "run_dir": str(run_dir),
        "runtime": {"input_mode": "table_plus_structure" if spatial else "table_only",
                    "structure": {"adapter_mode": "grid_pack" if spatial else "none", "provider_mode": "fixed",
                                  "feature_profile": "none", "descriptor_profile": "none"}},
        "dataset": {"type": "csv_npz", "root": str(VIEW if spatial else COHORT), "index_csv": str(index),
                    "geometry_root": str(SOURCE / "geometry"), "cond_columns": ["pp", "pp0"] + ([] if spatial else COIL_COLUMNS),
                    "base_case_id_column": "layout_id", "split_group_column": "layout_id", "targets": TARGETS,
                    **({"structure_npz_column": "structure_npz"} if spatial else {})},
        "task_spec": {"grid_spec": {"coord_units": {"r": "cm", "z": "cm"}}, "metadata": metadata},
        "preprocessing": {
            "coord_grid_source": "rz_linear",
            "split": {"fixed_interp": {"only": True, "path": str(membership)}},
            "scalers": {"fit_split": "interp", "cond": "zscore", "target_transforms": {
                t["id"]: {"value_transform": "identity", "scaler": "zscore", "fit_scope": "plasma_only", "clip": {"mode": "none"}}
                for t in TARGETS}},
            "coord_features": ({"enabled": True, "channels": ["x", "y", "union_sdf"], "case_input_fields": {"union_sdf": "cm"},
                                "scaling": {"enabled": True, "mode": "zscore", "fit_scope": "train_split", "mask_scope": "all"}}
                               if spatial else {"enabled": False}),
        },
        "model": {"name": name, "seed": 411},
        "train": {"loss": {"supervised": {"type": "mse", "mask": "plasma_only", "normalization": "sample_mean"}},
                  "physics": {"enabled": False},
                  **({name: {"input_features": {"mode": "geom_feature_pack", "features": ["x", "y", "union_sdf"]}}} if spatial else {})},
    }
    return cfg


def generate():
    rows = read_rows(COHORT / "index_clean_550.csv")
    sdf_rows = make_inputs(rows)
    pairs = {}
    # Six train cases, three validation and three test cases; every selected
    # layout stays in its original split. This is a route smoke check only.
    for split in ("train", "val", "test"):
        candidates = [r for r in rows if r["source_split"] == split and r["operation_id"] == "center"]
        chosen = []
        for count in (2, 3, 4):
            chosen.append(next(r for r in candidates if int(float(r["nncoil"])) == count))
        ids = [r["case_id"] for r in chosen]
        if split == "train":
            ids += [next(r["case_id"] for r in rows if r["layout_id"] == c["layout_id"] and r["operation_id"] == "high_high") for c in chosen]
        pairs[split] = ids
    wanted = set(sum(pairs.values(), []))
    assert len(wanted) == 12
    write_rows(CONFIGS / "index_smoke_table_12.csv", [r for r in rows if r["case_id"] in wanted])
    write_rows(CONFIGS / "index_smoke_sdf_12.csv", [r for r in sdf_rows if r["case_id"] in wanted])
    save_json(CONFIGS / "split_smoke_12.json", pairs)
    outputs = {}
    for name, spatial, label in (("global_mlp", False, "table"), ("ffno", True, "union_sdf_cm")):
        cfg = base_config(name, spatial, index=VIEW / "index_clean_550.csv" if spatial else COHORT / "index_clean_550.csv",
                          membership=COHORT / "split_membership_clean_550.json", run_dir=RUNS / f"preprocess_{label}_clean550")
        cfg["task_spec"]["metadata"]["training_budget"] = "not selected; this YAML is for preprocess only"
        full = CONFIGS / f"preprocess_{label}_clean550.yaml"
        full.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        smoke = copy.deepcopy(cfg)
        smoke["run_dir"] = str(RUNS / f"smoke_{label}_12")
        smoke["dataset"]["index_csv"] = str(CONFIGS / ("index_smoke_sdf_12.csv" if spatial else "index_smoke_table_12.csv"))
        smoke["preprocessing"]["split"]["fixed_interp"]["path"] = str(CONFIGS / "split_smoke_12.json")
        smoke["task_spec"]["metadata"]["training_budget"] = "2 epochs, 12 original cases, CPU only; functionality not performance"
        smoke["train"][name] = {**smoke["train"].get(name, {}), "epochs": 2, "lr": .001,
                                "selection": {"mode": "best_val_loss"},
                                "model_cfg": ({"n_modes": 2, "spectral_cfg": {"width": 4, "n_layers": 1}}
                                              if spatial else {"hidden": [4], "dropout": 0.0})}
        if spatial:
            smoke["train"]["unet_like"] = {"batch_size_cases": 2}
        smoke["inference"] = {"batch": {"cases": []}, "qoi": {"enabled": False}, "derived_fields": []}
        for case_id in pairs["test"]:
            row = next(r for r in (sdf_rows if spatial else rows) if r["case_id"] == case_id)
            request = {"case_id": case_id, "cond": {key: float(row[key]) for key in smoke["dataset"]["cond_columns"]}}
            if spatial:
                request["geom"] = {"structure_npz": row["structure_npz"]}
            smoke["inference"]["batch"]["cases"].append(request)
        path = CONFIGS / f"smoke_{label}_12.yaml"
        path.write_text(yaml.safe_dump(smoke, sort_keys=False), encoding="utf-8")
        outputs[label] = {"preprocess_config": str(full), "smoke_config": str(path)}
    save_json(CONFIGS / "prepared_settings.json", {"status": "generated", "models": outputs,
                                                  "full_split": {"train": 400, "val": 75, "test": 75},
                                                  "smoke_split": {key: len(value) for key, value in pairs.items()}})
    print(json.dumps(outputs), flush=True)


if __name__ == "__main__":
    generate()
