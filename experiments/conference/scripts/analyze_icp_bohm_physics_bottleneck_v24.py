"""Quantify which existing physics fields explain wafer-near Bohm profiles.

The analysis uses only the existing 359 ignited cases and their locked
structure-holdout split.  It is a diagnostic screening study, not a new
surrogate: transparent ridge regressions measure how much test-profile error
remains when the condition-only baseline is augmented with existing structure,
magnetic, vector-potential, or absorbed-power information.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1"
MAGNETIC_DATASET = ROOT / "data/outputs_icp_stage4_enriched_360_csv_npz_multifield_structure_v1"
DEFAULT_OUT = (
    ROOT
    / "reports/icp_conference_materials/uno_bohm_accuracy_improvement_v24/evidence"
)

E_CHARGE = 1.602176634e-19
ARGON_ION_MASS = 39.948 * 1.66053906660e-27
CASES = ("train", "val", "test")
RIDGE_GRID = np.logspace(-5, 5, 31)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--radial-bins", type=int, default=20)
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--block", type=int, default=20)
    parser.add_argument("--pca-components", type=int, default=24)
    return parser.parse_args()


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _wafer_selector(mask: np.ndarray, layers: int) -> tuple[np.ndarray, np.ndarray]:
    active = np.asarray(mask, dtype=bool)
    first = np.asarray(
        [np.flatnonzero(active[:, col])[0] if np.any(active[:, col]) else -1 for col in range(active.shape[1])]
    )
    global_first = int(np.min(first[first >= 0]))
    columns = first > global_first
    rows = np.unique(first[columns])
    if rows.size != 1:
        raise ValueError(f"wafer surface is not a single row: {rows.tolist()}")
    row0 = int(rows[0])
    selector = np.zeros_like(active)
    selector[row0 : row0 + max(1, int(layers)), columns] = active[
        row0 : row0 + max(1, int(layers)), columns
    ]
    return selector, columns


def _bohm_profile(
    ni: np.ndarray,
    te: np.ndarray,
    selector: np.ndarray,
    columns: np.ndarray,
    radius: np.ndarray,
    edges: np.ndarray,
) -> np.ndarray:
    flux = np.maximum(ni, 1.0e8) * np.sqrt(
        np.maximum(te, 0.05) * E_CHARGE / ARGON_ION_MASS
    )
    counts = np.sum(selector[:, columns], axis=0)
    column_flux = np.sum(np.where(selector, flux, 0.0), axis=0)[columns] / counts
    selected_radius = radius[columns]
    indices = np.clip(np.digitize(selected_radius, edges[1:-1]), 0, edges.size - 2)
    profile = np.empty(edges.size - 1, dtype=np.float64)
    for index in range(profile.size):
        choose = indices == index
        weights = selected_radius[choose]
        profile[index] = np.sum(weights * column_flux[choose]) / np.sum(weights)
    return profile


def _pool(field: np.ndarray, mask: np.ndarray, block: int) -> np.ndarray:
    height, width = field.shape
    if height % block or width % block:
        raise ValueError(f"block={block} does not divide shape={field.shape}")
    reshaped_field = field.reshape(height // block, block, width // block, block)
    reshaped_mask = mask.reshape(height // block, block, width // block, block)
    numerator = np.sum(np.where(reshaped_mask, reshaped_field, 0.0), axis=(1, 3))
    denominator = np.sum(reshaped_mask, axis=(1, 3))
    return (numerator / np.maximum(denominator, 1)).reshape(-1)


def _condition_features(pp: np.ndarray, pp0: np.ndarray) -> np.ndarray:
    x = np.log(np.maximum(pp, 1.0e-12))
    y = np.log(np.maximum(pp0, 1.0e-12))
    return np.column_stack(
        [np.ones_like(x), x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3]
    )


class _PCA:
    def __init__(self, components: int) -> None:
        self.components = int(components)

    def fit(self, data: np.ndarray) -> "_PCA":
        self.mean = np.mean(data, axis=0)
        self.std = np.std(data, axis=0)
        self.std[self.std < 1.0e-12] = 1.0
        normalized = (data - self.mean) / self.std
        _, _, vt = np.linalg.svd(normalized, full_matrices=False)
        self.basis = vt[: min(self.components, vt.shape[0])]
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        return ((data - self.mean) / self.std) @ self.basis.T


def _relative_l2_each(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return 100.0 * np.linalg.norm(prediction - truth, axis=1) / np.maximum(
        np.linalg.norm(truth, axis=1), 1.0e-30
    )


def _ridge_fit(x: np.ndarray, y: np.ndarray, penalty: float) -> np.ndarray:
    gram = x.T @ x
    regularizer = float(penalty) * np.eye(gram.shape[0])
    regularizer[0, 0] = 0.0
    return np.linalg.solve(gram + regularizer, x.T @ y)


def _screen_model(
    name: str,
    feature_names: tuple[str, ...],
    conditions: np.ndarray,
    physics_features: dict[str, np.ndarray],
    targets: np.ndarray,
    split: np.ndarray,
    pca_components: int,
) -> dict[str, object]:
    train = split == "train"
    val = split == "val"
    test = split == "test"
    pieces = [conditions]
    fitted_pcas: dict[str, _PCA] = {}
    for field_name in feature_names:
        pca = _PCA(pca_components).fit(physics_features[field_name][train])
        fitted_pcas[field_name] = pca
        pieces.append(pca.transform(physics_features[field_name]))
    x = np.concatenate(pieces, axis=1)
    x_mean = np.mean(x[train, 1:], axis=0)
    x_std = np.std(x[train, 1:], axis=0)
    x_std[x_std < 1.0e-12] = 1.0
    x[:, 1:] = (x[:, 1:] - x_mean) / x_std

    log_target = np.log(np.maximum(targets, 1.0))
    best_penalty = None
    best_val = np.inf
    for penalty in RIDGE_GRID:
        coefficients = _ridge_fit(x[train], log_target[train], float(penalty))
        prediction = np.exp(x[val] @ coefficients)
        score = float(np.mean(_relative_l2_each(prediction, targets[val])))
        if score < best_val:
            best_val = score
            best_penalty = float(penalty)
    assert best_penalty is not None
    fit = train | val
    coefficients = _ridge_fit(x[fit], log_target[fit], best_penalty)
    prediction = np.exp(x[test] @ coefficients)
    errors = _relative_l2_each(prediction, targets[test])
    return {
        "model": name,
        "additional_information": "+".join(feature_names) if feature_names else "none",
        "feature_count": int(x.shape[1]),
        "selected_ridge_penalty": best_penalty,
        "validation_mean_profile_rel_l2_pct": best_val,
        "test_mean_profile_rel_l2_pct": float(np.mean(errors)),
        "test_median_profile_rel_l2_pct": float(np.median(errors)),
        "test_p90_profile_rel_l2_pct": float(np.quantile(errors, 0.9)),
        "test_case_count": int(np.count_nonzero(test)),
    }


def main() -> None:
    args = _args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _rows(DATASET / "index_ignited.csv")
    magnetic_rows = {row["case_id"]: row for row in _rows(MAGNETIC_DATASET / "index.csv")}

    with np.load(DATASET / rows[0]["structure_npz"], allow_pickle=False) as structure:
        mask = np.asarray(structure["mask_plasma"], dtype=bool)
        radius = np.asarray(structure["r_coords"], dtype=np.float64)
    selector, profile_columns = _wafer_selector(mask, int(args.wafer_layers))
    selected_radius = radius[profile_columns]
    edges = np.sqrt(
        np.linspace(float(selected_radius.min()) ** 2, float(selected_radius.max()) ** 2, int(args.radial_bins) + 1)
    )

    targets = []
    union_sdf_features = []
    magnetic_features = []
    aphi_real_features = []
    aphi_imag_features = []
    pabs_features = []
    split = []
    pp = []
    pp0 = []
    ids = []
    for index, row in enumerate(rows, start=1):
        case_id = row["case_id"]
        with np.load(DATASET / row["fields_npz"], allow_pickle=False) as fields:
            ni = np.asarray(fields["ni"], dtype=np.float64)
            te = np.asarray(fields["Te"], dtype=np.float64)
            aphi_real = np.asarray(fields["Aphi_real"], dtype=np.float64)
            aphi_imag = np.asarray(fields["Aphi_imag"], dtype=np.float64)
            pabs = np.asarray(fields["P_abs"], dtype=np.float64)
        with np.load(DATASET / row["structure_npz"], allow_pickle=False) as structure:
            count = int(round(float(row["nncoil"])))
            part_sdfs = np.stack(
                [np.asarray(structure[f"sdf_coil_{slot:02d}"], dtype=np.float64) for slot in range(1, count + 1)]
            )
            union_sdf = np.min(part_sdfs, axis=0)
        magnetic_row = magnetic_rows[case_id]
        with np.load(MAGNETIC_DATASET / magnetic_row["fields_npz"], allow_pickle=False) as fields:
            br = np.asarray(fields["Br"], dtype=np.float64)
            bz = np.asarray(fields["Bz"], dtype=np.float64)
            magnetic = np.sqrt(np.square(np.abs(br)) + np.square(np.abs(bz)))

        targets.append(_bohm_profile(ni, te, selector, profile_columns, radius, edges))
        union_sdf_features.append(_pool(union_sdf, np.ones_like(mask), int(args.block)))
        magnetic_features.append(_pool(magnetic, mask, int(args.block)))
        aphi_real_features.append(_pool(aphi_real, mask, int(args.block)))
        aphi_imag_features.append(_pool(aphi_imag, mask, int(args.block)))
        pabs_features.append(_pool(pabs, mask, int(args.block)))
        split.append(str(row["source_split"]).strip().lower())
        pp.append(float(row["pp"]))
        pp0.append(float(row["pp0"]))
        ids.append(case_id)
        if index % 48 == 0 or index == len(rows):
            print(f"[load] {index}/{len(rows)}", flush=True)

    target_array = np.asarray(targets, dtype=np.float64)
    split_array = np.asarray(split)
    condition_array = _condition_features(np.asarray(pp), np.asarray(pp0))
    features = {
        "union_sdf": np.asarray(union_sdf_features),
        "B_magnitude": np.asarray(magnetic_features),
        "Aphi_real": np.asarray(aphi_real_features),
        "Aphi_imag": np.asarray(aphi_imag_features),
        "P_abs": np.sign(np.asarray(pabs_features))
        * np.log1p(np.abs(np.asarray(pabs_features)) / 1.0e3),
    }

    definitions: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("Condition only", ()),
        ("Condition + union SDF", ("union_sdf",)),
        ("Condition + true |B|", ("B_magnitude",)),
        ("Condition + true complex Aphi", ("Aphi_real", "Aphi_imag")),
        ("Condition + true P_abs", ("P_abs",)),
        ("Condition + true Aphi + P_abs", ("Aphi_real", "Aphi_imag", "P_abs")),
    )
    results = [
        _screen_model(
            name,
            fields,
            condition_array.copy(),
            features,
            target_array,
            split_array,
            int(args.pca_components),
        )
        for name, fields in definitions
    ]
    results.sort(key=lambda row: float(row["test_mean_profile_rel_l2_pct"]))
    for rank, row in enumerate(results, start=1):
        row["test_rank"] = rank
    _write_csv(out_dir / "physics_intermediate_screening.csv", results)

    source_counts = {name: int(np.count_nonzero(split_array == name)) for name in CASES}
    summary = {
        "schema": "icp_bohm_physics_bottleneck_v24",
        "purpose": "diagnostic informativeness screening, not a deployable surrogate",
        "dataset_cases": len(rows),
        "structure_groups": len({row["base_case_id"] for row in rows}),
        "split_counts": source_counts,
        "new_comsol_cases": 0,
        "radial_bins": int(args.radial_bins),
        "wafer_layers": int(args.wafer_layers),
        "spatial_pool_block": int(args.block),
        "pca_components_per_field": int(args.pca_components),
        "target": "Gamma_B = ni * sqrt(e * Te / m_Ar+)",
        "selection": "ridge penalty selected on validation; final coefficients fit on train+validation; test untouched",
        "important_limit": "True intermediate fields are used only to measure potential explanatory value. They must be predicted or physics-computed at inference.",
        "results": results,
    }
    (out_dir / "physics_intermediate_screening.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
