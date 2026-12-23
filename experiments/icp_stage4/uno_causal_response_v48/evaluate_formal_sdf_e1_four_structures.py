#!/usr/bin/env python
"""Evaluate the latest Formal-SDF and E1 checkpoints on four COMSOL structures.

The four structures are the fixed COMSOL 6.4 validation cases derived from
``case_g023_op03``:

* reference layout;
* middle-coil radial shift of +2.5 cm (simple unequal spacing);
* middle-coil side-length scale of 1.6;
* middle-coil axial shift of +1.5 cm.

No checkpoint, training artifact, source dataset, or COMSOL result is modified.
The script rebuilds only the structure-dependent inference features and checks
that the reference feature tensor reproduces the canonical saved input.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from experiments.conference.scripts import (  # noqa: E402
    compare_icp_uno_three_geometry_comsol_v1 as comsol_eval,
)
from experiments.icp_stage4.conference_continuity_v45 import (  # noqa: E402
    evaluate_unknown_structures as frozen_eval,
)
from plasma_surrogate.core.cond_utils import build_cond_matrix_with_axis  # noqa: E402
from plasma_surrogate.core.dataset_io import load_dataset  # noqa: E402
from plasma_surrogate.core.input_modes import (  # noqa: E402
    load_checkpoint_metadata_with_input_mode,
)
from plasma_surrogate.core.run_bundle import RunBundleLoader  # noqa: E402
from experiments.icp_stage4.axisymmetric_vacuum_field import (  # noqa: E402
    coil_layout_vacuum_field,
)
from plasma_surrogate.models.checkpoint import load_checkpoint  # noqa: E402
from plasma_surrogate.preprocessing.scalers import Scaler  # noqa: E402
from plasma_surrogate.preprocessing.spatial_features import (  # noqa: E402
    part_source_maps_from_stack,
)
from scripts.convert_outputs_icp_stage4_enriched_to_csv_npz_core4 import (  # noqa: E402
    _signed_distance_for_part,
)


DATASET = ROOT / "data/outputs_icp_stage4_plus_v43_vacuum_q3_v45"
RAW_LAYOUT = (
    ROOT
    / "data/outputs_icp_stage4_enriched_360/structure/coil_layout"
    / "case_g023_op03__coil_layout.csv"
)
COMSOL = ROOT / "artifacts/comsol_validation/uno_three_geometry_v1"
FORMAL_RUN = (
    ROOT
    / "runs/icp_uno_epoch500_four_model_v47/formal_200epoch/formal_sdf/seed_1237"
)
E1_RUN = ROOT / "runs/icp_uno_causal_response_v48/final/E1_causal_em/seed_1237"
DEFAULT_OUT = (
    ROOT
    / "reports/icp_conference_materials/icp_uno_causal_response_v48"
    / "formal_sdf_vs_e1_four_structures_seed1237"
)
ANCHOR_CASE_ID = "case_g023_op03"
CASES = ("reference", "unequal_spacing", "individual_size", "individual_height")
CASE_LABELS = {
    "reference": "Reference layout",
    "unequal_spacing": "Unequal spacing\n(middle coil +2.5 cm r)",
    "individual_size": "Individual size\n(middle coil x1.6)",
    "individual_height": "Individual height\n(middle coil +1.5 cm z)",
}
COMSOL_CASE_NAMES = {
    "reference": "anchor",
    "unequal_spacing": "unequal_spacing",
    "individual_size": "individual_size",
    "individual_height": "individual_height",
}
MODELS = ("formal_sdf", "e1_causal_em")
MODEL_LABELS = {
    "formal_sdf": "Formal SDF",
    "e1_causal_em": "E1: SDF + supervised EM bottleneck",
}
MODEL_COLORS = {"formal_sdf": "#0072B2", "e1_causal_em": "#E69F00"}
MODEL_LINESTYLES = {"formal_sdf": ":", "e1_causal_em": "-"}
FIELDS = ("ne", "ni", "Te", "phi")
VACUUM_CHANNELS = (
    "vacuum_aphi_unit",
    "vacuum_br_unit",
    "vacuum_bz_unit",
    "vacuum_bmag_unit",
)

INK = "#172033"
MID = "#667085"
GRID = "#D8DDE6"
LIGHT = "#EEF2F6"
ORANGE = "#E69F00"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Yu Gothic", "Meiryo", "Arial", "DejaVu Sans"],
            "font.size": 9.2,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.2,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"CSV contains no rows: {path}")
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    generated: list[str] = []
    for suffix, kwargs in (("png", {"dpi": 210}), ("svg", {})):
        path = out_dir / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", facecolor="white", **kwargs)
        generated.append(path.relative_to(ROOT).as_posix())
    plt.close(fig)
    return generated


def _shift_mask(
    mask: np.ndarray, *, row_shift: int = 0, column_shift: int = 0
) -> np.ndarray:
    source = np.asarray(mask, dtype=np.float32)
    shifted = np.zeros_like(source)
    row_source_start = max(0, -int(row_shift))
    row_source_stop = min(source.shape[0], source.shape[0] - int(row_shift))
    column_source_start = max(0, -int(column_shift))
    column_source_stop = min(source.shape[1], source.shape[1] - int(column_shift))
    row_target_start = row_source_start + int(row_shift)
    row_target_stop = row_source_stop + int(row_shift)
    column_target_start = column_source_start + int(column_shift)
    column_target_stop = column_source_stop + int(column_shift)
    shifted[row_target_start:row_target_stop, column_target_start:column_target_stop] = source[
        row_source_start:row_source_stop,
        column_source_start:column_source_stop,
    ]
    if int(np.count_nonzero(shifted)) != int(np.count_nonzero(source)):
        raise ValueError("translated coil was clipped by the inference grid")
    return shifted


def _resize_square(mask: np.ndarray, factor: float) -> np.ndarray:
    if not np.isfinite(factor) or factor <= 0.0:
        raise ValueError("size factor must be finite and positive")
    rows, columns = np.where(np.asarray(mask) > 0.5)
    center_row = 0.5 * (float(rows.min()) + float(rows.max()))
    center_column = 0.5 * (float(columns.min()) + float(columns.max()))
    original = max(
        int(rows.max() - rows.min() + 1), int(columns.max() - columns.min() + 1)
    )
    target = max(1, int(round(original * float(factor))))
    rr, cc = np.indices(mask.shape, dtype=np.float64)
    half = 0.5 * float(target - 1)
    return (
        (np.abs(rr - center_row) <= half + 1.0e-9)
        & (np.abs(cc - center_column) <= half + 1.0e-9)
    ).astype(np.float32)


def _active_slots(stack: np.ndarray) -> list[int]:
    active = [index for index in range(stack.shape[0]) if np.any(stack[index] > 0.5)]
    if len(active) != 3:
        raise ValueError(f"expected exactly three active coils, got {active}")
    centers = []
    for index in active:
        _, columns = np.where(stack[index] > 0.5)
        centers.append((float(np.mean(columns)), index))
    return [index for _, index in sorted(centers)]


def _no_overlap(stack: np.ndarray, active: list[int], label: str) -> None:
    if np.any(np.sum(np.asarray(stack)[active] > 0.5, axis=0) > 1):
        raise ValueError(f"coil overlap in {label}")


def _active_layout() -> list[dict[str, float]]:
    rows = _read_csv(RAW_LAYOUT)
    active = [row for row in rows if int(round(float(row.get("active", 0) or 0))) == 1]
    active.sort(
        key=lambda row: (int(float(row.get("order", 0) or 0)), int(float(row["coil_index"])))
    )
    if len(active) != 3:
        raise ValueError(f"expected three active layout rows, got {len(active)}")
    return [
        {
            "r_center": float(row["r_center"]),
            "z_center": float(row["z_center"]),
            "width": float(row["width"]),
            "height": float(row["height"]),
        }
        for row in active
    ]


def _layout_variants() -> dict[str, list[dict[str, float]]]:
    anchor = _active_layout()
    middle = len(anchor) // 2
    variants = {name: [dict(coil) for coil in anchor] for name in CASES}
    variants["unequal_spacing"][middle]["r_center"] += 2.5
    variants["individual_size"][middle]["width"] *= 1.6
    variants["individual_size"][middle]["height"] *= 1.6
    variants["individual_height"][middle]["z_center"] += 1.5
    return variants


def _legacy_part_sdfs(stack: np.ndarray) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for index in range(6):
        result[f"sdf_coil_{index + 1:02d}"] = _signed_distance_for_part(
            np.asarray(stack[index], dtype=np.float32)
        ).astype(np.float32)
    return result


def _load_structural_features() -> tuple[
    dict[str, dict[str, np.ndarray]],
    dict[str, np.ndarray],
    dict[str, list[dict[str, float]]],
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    index_rows = _read_csv(DATASET / "index.csv")
    matches = [row for row in index_rows if row["case_id"] == ANCHOR_CASE_ID]
    if len(matches) != 1:
        raise ValueError(f"expected one {ANCHOR_CASE_ID} row, got {len(matches)}")
    anchor_row = matches[0]
    structure_path = DATASET / anchor_row["structure_npz"]
    with np.load(structure_path, allow_pickle=False) as pack:
        stack = np.asarray(pack["part_mask_stack"], dtype=np.float32)
        r = np.asarray(pack["r_coords"], dtype=np.float32)
        z = np.asarray(pack["z_coords"], dtype=np.float32)
        plasma = np.asarray(pack["mask_plasma"], dtype=np.float32) > 0.5
        stored_part_sdfs = {
            f"sdf_coil_{index:02d}": np.asarray(
                pack[f"sdf_coil_{index:02d}"], dtype=np.float32
            )
            for index in range(1, 7)
        }
        stored_vacuum = {
            name: np.asarray(pack[name], dtype=np.float32) for name in VACUUM_CHANNELS
        }
    if r.ndim != 1 or z.ndim != 1 or stack.shape != (6, z.size, r.size):
        raise ValueError(f"unexpected anchor structure shapes: stack={stack.shape}, r={r.shape}, z={z.shape}")
    dr = float(np.median(np.diff(r)))
    dz = float(np.median(np.diff(z)))
    if not np.isclose(dr, dz, rtol=0.0, atol=1.0e-6):
        raise ValueError("expected an isotropic 0.05 cm structure grid")
    active = _active_slots(stack)
    middle = active[1]
    variants = {name: stack.copy() for name in CASES}
    variants["unequal_spacing"][middle] = _shift_mask(
        stack[middle], column_shift=int(round(2.5 / dr))
    )
    variants["individual_size"][middle] = _resize_square(stack[middle], 1.6)
    variants["individual_height"][middle] = _shift_mask(
        stack[middle], row_shift=int(round(1.5 / dz))
    )
    for name, variant in variants.items():
        _no_overlap(variant, active, name)

    layouts = _layout_variants()
    features: dict[str, dict[str, np.ndarray]] = {}
    for name in CASES:
        source_maps = part_source_maps_from_stack(variants[name])
        per_coil = _legacy_part_sdfs(variants[name])
        vacuum = coil_layout_vacuum_field(
            r_coords=r,
            z_coords=z,
            coils=layouts[name],
            length_unit_to_m=1.0e-2,
            quadrature_order=3,
        )
        features[name] = {
            "part_sdf_union": np.asarray(source_maps["part_sdf_union"], dtype=np.float32),
            "part_source_mean": np.asarray(source_maps["part_source_mean"], dtype=np.float32),
            **{key: np.asarray(value, dtype=np.float32) for key, value in per_coil.items()},
            **{key: np.asarray(vacuum[key], dtype=np.float32) for key in VACUUM_CHANNELS},
        }

    part_sdf_anchor_error = max(
        float(np.max(np.abs(features["reference"][name] - stored_part_sdfs[name])))
        for name in stored_part_sdfs
    )
    vacuum_anchor_error = max(
        float(np.max(np.abs(features["reference"][name] - stored_vacuum[name])))
        for name in VACUUM_CHANNELS
    )
    if part_sdf_anchor_error != 0.0:
        raise RuntimeError(f"anchor per-coil SDF reconstruction failed: {part_sdf_anchor_error}")
    if vacuum_anchor_error != 0.0:
        raise RuntimeError(f"anchor vacuum-field reconstruction failed: {vacuum_anchor_error}")

    checks = {
        "anchor_structure_path": structure_path.relative_to(ROOT).as_posix(),
        "active_slots": [int(value + 1) for value in active],
        "grid_shape": [int(z.size), int(r.size)],
        "grid_spacing_cm": [dz, dr],
        "anchor_part_sdf_reconstruction_max_abs": part_sdf_anchor_error,
        "anchor_vacuum_reconstruction_max_abs": vacuum_anchor_error,
        "distinct_union_sdf_states": len(
            {features[name]["part_sdf_union"].tobytes() for name in CASES}
        ),
        "distinct_vacuum_states": len(
            {
                b"".join(features[name][channel].tobytes() for channel in VACUUM_CHANNELS)
                for name in CASES
            }
        ),
    }
    if checks["distinct_union_sdf_states"] != 4 or checks["distinct_vacuum_states"] != 4:
        raise RuntimeError(f"structure interventions are not distinct: {checks}")
    return features, variants, layouts, r, z, {"anchor_row": anchor_row, "plasma": plasma, **checks}


def _scaled_map(values: np.ndarray, rule: dict[str, Any] | None) -> np.ndarray:
    if not isinstance(rule, dict) or len(rule) == 0:
        return np.asarray(values, dtype=np.float32)
    scaler = Scaler.from_dict(rule)
    flat = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    return scaler.transform(flat).astype(np.float32).reshape(values.shape)


def _install_causal_factory() -> None:
    from run_entry import CAUSAL_FEATURES, _install_causal_factory as install

    install(tuple(CAUSAL_FEATURES))


def _selected_epoch(run: Path) -> int:
    frame = pd.read_csv(run / "leaderboard.csv")
    if len(frame) != 1:
        raise ValueError(f"expected one core-metrics row: {run}")
    return int(round(float(frame.iloc[0]["validation_selected_epoch"])))


def _predict_model(
    *,
    model_name: str,
    run: Path,
    features: dict[str, dict[str, np.ndarray]],
    anchor_row: dict[str, str],
    causal: bool,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    if not (run / "leaderboard.csv").is_file():
        raise FileNotFoundError(f"completed run is unavailable: {run}")
    if causal:
        _install_causal_factory()
    checkpoint = run / "models/u_no/eval_protocol/interp/checkpoints"
    cfg = yaml.safe_load((run / "resolved_config.yaml").read_text(encoding="utf-8"))
    dataset = load_dataset({"dataset": cfg["dataset"]}, run)
    lookup = {str(case["case_id"]): index for index, case in enumerate(dataset.cases)}
    anchor_index = lookup[ANCHOR_CASE_ID]
    model = load_checkpoint(checkpoint)
    checkpoint_meta, _ = load_checkpoint_metadata_with_input_mode(checkpoint / "meta.json")
    bundle = RunBundleLoader.load(run, model=model)
    transforms = bundle.transform_bundle(checkpoint_meta["scaler_fit_split"])
    artifacts = bundle.spatial_transform_artifacts_for_checkpoint(checkpoint_meta)
    cond = build_cond_matrix_with_axis(
        dataset.cases, bundle.cond_schema_obj(), bundle.axis_schema_obj()
    )
    cond_scaled = transforms.transform_cond(cond)
    spatial_source = frozen_eval._case_spatial_features(cfg, bundle, artifacts, dataset)
    canonical_anchor = frozen_eval._spatial_batch(
        spatial_source, np.asarray([anchor_index], dtype=np.int64)
    )[0]
    channels = [str(value) for value in model.input_feature_channels]
    if canonical_anchor.shape[-1] != len(channels):
        raise ValueError(
            f"canonical spatial tensor/channel mismatch for {model_name}: "
            f"{canonical_anchor.shape} vs {channels}"
        )
    coord_scaler = dict(artifacts["coord_feature_scaler"])
    rules = dict(coord_scaler.get("channels", {}))
    custom_spatial: dict[str, np.ndarray] = {}
    anchor_channel_errors: dict[str, float] = {}
    for case_name in CASES:
        value = np.asarray(canonical_anchor, dtype=np.float32).copy()
        for channel_index, channel in enumerate(channels):
            if channel not in features[case_name]:
                continue
            scaled = _scaled_map(features[case_name][channel], rules.get(channel))
            value[..., channel_index] = scaled
            if case_name == "reference":
                anchor_channel_errors[channel] = float(
                    np.max(np.abs(scaled - canonical_anchor[..., channel_index]))
                )
        custom_spatial[case_name] = value
    feature_reproduction = max(anchor_channel_errors.values(), default=0.0)
    if feature_reproduction > 1.0e-6:
        raise RuntimeError(
            f"{model_name} reference input reconstruction differs from canonical input: "
            f"max_abs={feature_reproduction}, channels={anchor_channel_errors}"
        )

    # The completed v47/v48 runs were evaluated with 16 cases per inference
    # batch.  CUDA FFT kernels can differ slightly with batch shape, even
    # though this network has no cross-sample operations.  Repeat each custom
    # case to the recorded evaluation batch size so that the reference case is
    # numerically reconciled against the saved run diagnostics.
    inference_batch_size = int(cfg["train"]["u_no"]["batch_size_cases"])
    cond_batch = np.repeat(
        cond_scaled[np.asarray([anchor_index], dtype=np.int64)],
        inference_batch_size,
        axis=0,
    )
    predictions: dict[str, dict[str, np.ndarray]] = {}
    for case_name in CASES:
        spatial_batch = np.repeat(
            custom_spatial[case_name][None], inference_batch_size, axis=0
        )
        raw = model.forward_features(
            cond_batch,
            spatial_features=spatial_batch,
        )
        physical = transforms.inverse_field_dict(
            {name: np.asarray(values, dtype=np.float32) for name, values in raw.items()}
        )
        predictions[case_name] = {
            field: frozen_eval._squeeze_2d(physical[field][0]).astype(np.float32)
            for field in FIELDS
        }
        print(f"{model_name}: inferred {case_name}", flush=True)

    audit = {
        "model": model_name,
        "run": run.relative_to(ROOT).as_posix(),
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "checkpoint_weights_sha256": _sha256(checkpoint / "weights.npz"),
        "seed": 1237,
        "training_epoch_budget": 200,
        "inference_batch_size": inference_batch_size,
        "validation_selected_epoch": _selected_epoch(run),
        "input_feature_channels": channels,
        "reference_dynamic_feature_max_abs_difference": feature_reproduction,
        "reference_dynamic_feature_errors": anchor_channel_errors,
        "condition_case_id": anchor_row["case_id"],
        "condition_values": {
            name: float(anchor_row[name])
            for name in ("pp", "pp0")
            if name in anchor_row
        },
    }
    del model, bundle, dataset, spatial_source
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return predictions, audit


def _relative_l2(
    truth: np.ndarray, prediction: np.ndarray, mask: np.ndarray | None = None
) -> float:
    reference = np.asarray(truth, dtype=np.float64)
    estimate = np.asarray(prediction, dtype=np.float64)
    if mask is not None:
        selected = np.asarray(mask, dtype=bool)
        reference = reference[selected]
        estimate = estimate[selected]
    return float(
        100.0
        * np.linalg.norm(estimate - reference)
        / max(float(np.linalg.norm(reference)), 1.0e-30)
    )


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    left = np.asarray(first, dtype=np.float64).reshape(-1)
    right = np.asarray(second, dtype=np.float64).reshape(-1)
    return float(
        np.dot(left, right)
        / max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1.0e-30)
    )


def _gain(truth_delta: np.ndarray, predicted_delta: np.ndarray) -> float:
    return float(
        np.linalg.norm(np.asarray(predicted_delta, dtype=np.float64))
        / max(float(np.linalg.norm(np.asarray(truth_delta, dtype=np.float64))), 1.0e-30)
    )


def _projection_gain(truth_delta: np.ndarray, predicted_delta: np.ndarray) -> float:
    truth = np.asarray(truth_delta, dtype=np.float64).reshape(-1)
    prediction = np.asarray(predicted_delta, dtype=np.float64).reshape(-1)
    return float(np.dot(prediction, truth) / max(float(np.dot(truth, truth)), 1.0e-30))


def _metrics(
    *,
    truth: dict[str, dict[str, np.ndarray]],
    predictions: dict[str, dict[str, dict[str, np.ndarray]]],
    mask: np.ndarray,
    r: np.ndarray,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, np.ndarray]],
]:
    truth_profiles: dict[str, np.ndarray] = {}
    truth_uniformity: dict[str, float] = {}
    model_profiles: dict[str, dict[str, np.ndarray]] = {model: {} for model in MODELS}
    model_uniformity: dict[str, dict[str, float]] = {model: {} for model in MODELS}
    radial_centers: np.ndarray | None = None
    for case_name in CASES:
        centers, profile, _, uniformity = frozen_eval._bohm_profile(
            truth[case_name]["ni"], truth[case_name]["Te"], mask, r
        )
        if radial_centers is None:
            radial_centers = centers
        elif not np.array_equal(radial_centers, centers):
            raise ValueError("truth Bohm-profile radial bins are inconsistent")
        truth_profiles[case_name] = profile
        truth_uniformity[case_name] = uniformity
        for model_name in MODELS:
            centers_model, profile_model, _, uniformity_model = frozen_eval._bohm_profile(
                predictions[model_name][case_name]["ni"],
                predictions[model_name][case_name]["Te"],
                mask,
                r,
            )
            if not np.array_equal(centers, centers_model):
                raise ValueError(f"radial bins differ for {model_name} {case_name}")
            model_profiles[model_name][case_name] = profile_model
            model_uniformity[model_name][case_name] = uniformity_model
    assert radial_centers is not None

    case_rows: list[dict[str, Any]] = []
    for case_name in CASES:
        for model_name in MODELS:
            row: dict[str, Any] = {
                "case": case_name,
                "case_label": CASE_LABELS[case_name].replace("\n", " "),
                "model": model_name,
                "model_label": MODEL_LABELS[model_name],
                "seed": 1237,
            }
            for field in FIELDS:
                row[f"{field}_rel_l2_pct"] = _relative_l2(
                    truth[case_name][field], predictions[model_name][case_name][field], mask
                )
            row["bohm_profile_rel_l2_pct"] = _relative_l2(
                truth_profiles[case_name], model_profiles[model_name][case_name]
            )
            row["bohm_uniformity_truth_pct"] = truth_uniformity[case_name]
            row["bohm_uniformity_prediction_pct"] = model_uniformity[model_name][case_name]
            row["bohm_uniformity_abs_error_pp"] = abs(
                model_uniformity[model_name][case_name] - truth_uniformity[case_name]
            )
            case_rows.append(row)

    response_rows: list[dict[str, Any]] = []
    for case_name in CASES[1:]:
        for model_name in MODELS:
            for quantity in ("ni", "bohm_profile"):
                if quantity == "ni":
                    truth_anchor = np.asarray(truth["reference"]["ni"])[mask]
                    truth_case = np.asarray(truth[case_name]["ni"])[mask]
                    prediction_anchor = np.asarray(
                        predictions[model_name]["reference"]["ni"]
                    )[mask]
                    prediction_case = np.asarray(predictions[model_name][case_name]["ni"])[
                        mask
                    ]
                else:
                    truth_anchor = truth_profiles["reference"]
                    truth_case = truth_profiles[case_name]
                    prediction_anchor = model_profiles[model_name]["reference"]
                    prediction_case = model_profiles[model_name][case_name]
                truth_delta = truth_case - truth_anchor
                prediction_delta = prediction_case - prediction_anchor
                response_rows.append(
                    {
                        "case": case_name,
                        "case_label": CASE_LABELS[case_name].replace("\n", " "),
                        "model": model_name,
                        "model_label": MODEL_LABELS[model_name],
                        "quantity": quantity,
                        "truth_change_rel_anchor_pct": _relative_l2(
                            truth_anchor, truth_case
                        ),
                        "prediction_change_rel_anchor_pct": _relative_l2(
                            prediction_anchor, prediction_case
                        ),
                        "delta_rel_l2_pct": _relative_l2(truth_delta, prediction_delta),
                        "delta_cosine": _cosine(truth_delta, prediction_delta),
                        "delta_gain": _gain(truth_delta, prediction_delta),
                        "delta_projection_gain": _projection_gain(
                            truth_delta, prediction_delta
                        ),
                    }
                )

    profiles = {
        "radial_centers": {"value": radial_centers},
        "truth": truth_profiles,
        **model_profiles,
    }
    return case_rows, response_rows, profiles


def _extent(r: np.ndarray, z: np.ndarray) -> list[float]:
    return [float(r.min()), float(r.max()), float(z.min()), float(z.max())]


def _draw_geometry(
    axis: plt.Axes,
    layout: list[dict[str, float]],
    reference: list[dict[str, float]],
    plasma: np.ndarray,
    r: np.ndarray,
    z: np.ndarray,
) -> None:
    axis.imshow(
        plasma,
        origin="lower",
        extent=_extent(r, z),
        cmap="Greys",
        vmin=0.0,
        vmax=1.0,
        alpha=0.17,
        interpolation="nearest",
        aspect="auto",
    )
    middle = len(layout) // 2
    for index, coil in enumerate(layout):
        axis.add_patch(
            Rectangle(
                (
                    coil["r_center"] - 0.5 * coil["width"],
                    coil["z_center"] - 0.5 * coil["height"],
                ),
                coil["width"],
                coil["height"],
                facecolor=ORANGE if index == middle else "#CBD5E1",
                edgecolor=INK,
                linewidth=0.8,
            )
        )
    original = reference[middle]
    axis.add_patch(
        Rectangle(
            (
                original["r_center"] - 0.5 * original["width"],
                original["z_center"] - 0.5 * original["height"],
            ),
            original["width"],
            original["height"],
            fill=False,
            edgecolor=MODEL_COLORS["formal_sdf"],
            linewidth=1.1,
            linestyle="--",
        )
    )
    axis.set_xlim(float(r.min()), float(r.max()))
    axis.set_ylim(float(z.min()), float(z.max()))


def _plot_00(
    *,
    out_dir: Path,
    truth: dict[str, dict[str, np.ndarray]],
    predictions: dict[str, dict[str, dict[str, np.ndarray]]],
    case_rows: list[dict[str, Any]],
    layouts: dict[str, list[dict[str, float]]],
    plasma: np.ndarray,
    r: np.ndarray,
    z: np.ndarray,
) -> list[str]:
    truth_values = np.concatenate(
        [np.asarray(truth[name]["ni"])[plasma].reshape(-1) for name in CASES]
    )
    field_vmax = float(np.quantile(truth_values, 0.995))
    errors = np.concatenate(
        [
            np.abs(predictions[model][name]["ni"] - truth[name]["ni"])[plasma]
            for model in MODELS
            for name in CASES
        ]
    )
    error_vmax_pct = float(100.0 * np.quantile(errors, 0.995) / field_vmax)
    field_norm = Normalize(vmin=0.0, vmax=field_vmax)
    error_norm = Normalize(vmin=0.0, vmax=max(error_vmax_pct, 1.0e-8))
    lookup = {(row["model"], row["case"]): row for row in case_rows}

    fig, axes = plt.subplots(
        6,
        4,
        figsize=(13.8, 15.7),
        sharex="col",
        sharey="col",
        gridspec_kw={"height_ratios": (0.62, 1.0, 1.0, 1.0, 1.0, 1.0)},
    )
    field_image = None
    error_image = None
    for column, case_name in enumerate(CASES):
        _draw_geometry(
            axes[0, column], layouts[case_name], layouts["reference"], plasma, r, z
        )
        axes[0, column].set_title(CASE_LABELS[case_name], weight="bold")
        values = [
            np.asarray(truth[case_name]["ni"]),
            np.asarray(predictions["formal_sdf"][case_name]["ni"]),
            np.asarray(predictions["e1_causal_em"][case_name]["ni"]),
        ]
        for row_index, field in zip((1, 2, 4), values, strict=True):
            field_image = axes[row_index, column].imshow(
                np.where(plasma, field, np.nan),
                origin="lower",
                extent=_extent(r, z),
                cmap="viridis",
                norm=field_norm,
                interpolation="nearest",
                aspect="auto",
            )
        for row_index, model_name in ((3, "formal_sdf"), (5, "e1_causal_em")):
            error_pct = np.where(
                plasma,
                100.0
                * np.abs(predictions[model_name][case_name]["ni"] - truth[case_name]["ni"])
                / field_vmax,
                np.nan,
            )
            error_image = axes[row_index, column].imshow(
                error_pct,
                origin="lower",
                extent=_extent(r, z),
                cmap="magma",
                norm=error_norm,
                interpolation="nearest",
                aspect="auto",
            )
            metric = lookup[(model_name, case_name)]
            axes[row_index - 1, column].text(
                0.98,
                0.04,
                f"$n_i$ {metric['ni_rel_l2_pct']:.2f}%  |  Bohm {metric['bohm_profile_rel_l2_pct']:.2f}%",
                transform=axes[row_index - 1, column].transAxes,
                ha="right",
                va="bottom",
                fontsize=7.2,
                color="white",
                bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.62, "pad": 2.5},
            )
    row_labels = (
        "Coil geometry",
        "COMSOL $n_i$",
        "Formal SDF",
        "$|$Formal - COMSOL$|$",
        "E1",
        "$|$E1 - COMSOL$|$",
    )
    for row_index, label in enumerate(row_labels):
        axes[row_index, 0].set_ylabel(f"{label}\nz [cm]", weight="bold" if row_index < 3 else "normal")
    for axis in axes[-1]:
        axis.set_xlabel("r [cm]")
    for axis in axes.flat:
        axis.tick_params(labelsize=7.2)
    fig.subplots_adjust(left=0.085, right=0.90, bottom=0.055, top=0.91, hspace=0.18, wspace=0.16)
    if field_image is not None:
        cbar = fig.colorbar(field_image, cax=fig.add_axes([0.915, 0.525, 0.011, 0.205]))
        cbar.set_label("Ion density $n_i$ [m$^{-3}$]; common scale")
    if error_image is not None:
        cbar = fig.colorbar(error_image, cax=fig.add_axes([0.915, 0.245, 0.011, 0.205]))
        cbar.set_label("Absolute error [% of common COMSOL peak]")
    fig.suptitle(
        "00  Formal SDF and E1 ion-density evaluation on four controlled structures",
        x=0.055,
        y=0.986,
        ha="left",
        fontsize=15.2,
    )
    fig.text(
        0.055,
        0.953,
        "Seed 1237; 200 epochs; identical COMSOL truth and color scales. Dashed blue outline marks the original middle coil.",
        ha="left",
        fontsize=9.0,
        color=MID,
    )
    return _save(fig, out_dir, "00_formal_sdf_e1_four_structure_ni_fields")


def _plot_01(
    *,
    out_dir: Path,
    profiles: dict[str, dict[str, np.ndarray]],
    case_rows: list[dict[str, Any]],
) -> list[str]:
    radius = np.asarray(profiles["radial_centers"]["value"], dtype=np.float64)
    lookup = {(row["model"], row["case"]): row for row in case_rows}
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0), sharex=True, sharey=True)
    for axis, case_name in zip(axes.ravel(), CASES, strict=True):
        axis.plot(
            radius,
            profiles["truth"][case_name],
            color=INK,
            linewidth=2.7,
            label="COMSOL",
            zorder=5,
        )
        for model_name in MODELS:
            axis.plot(
                radius,
                profiles[model_name][case_name],
                color=MODEL_COLORS[model_name],
                linestyle=MODEL_LINESTYLES[model_name],
                linewidth=2.3 if model_name == "e1_causal_em" else 2.0,
                label=MODEL_LABELS[model_name],
            )
        text = "\n".join(
            f"{MODEL_LABELS[model].split(':')[0]}: {lookup[(model, case_name)]['bohm_profile_rel_l2_pct']:.2f}%"
            for model in MODELS
        )
        axis.text(
            0.03,
            0.96,
            text,
            transform=axis.transAxes,
            va="top",
            fontsize=8.0,
            bbox={"facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.92, "pad": 3},
        )
        axis.set_title(CASE_LABELS[case_name].replace("\n", " "), weight="bold")
        axis.grid(axis="y", color=GRID, linewidth=0.7)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("Wafer radius r [cm]")
    for axis in axes[:, 0]:
        axis.set_ylabel("Bohm ion flux $\\Gamma_i$ [m$^{-2}$ s$^{-1}$]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.15, top=0.84, hspace=0.28, wspace=0.16)
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.025), frameon=False)
    fig.suptitle(
        "01  Wafer Bohm-flux profiles for the four controlled structures",
        x=0.055,
        y=0.975,
        ha="left",
        fontsize=15.2,
    )
    fig.text(
        0.055,
        0.928,
        "Profile relative-L2 errors are shown in each panel; lower is better.",
        ha="left",
        fontsize=9.0,
        color=MID,
    )
    return _save(fig, out_dir, "01_formal_sdf_e1_bohm_profiles")


def _plot_02(out_dir: Path, case_rows: list[dict[str, Any]]) -> list[str]:
    lookup = {(row["model"], row["case"]): row for row in case_rows}
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.4))
    specs = (
        ("ni_rel_l2_pct", "Ion-density field error", "$n_i$ relative-L2 error [%]"),
        (
            "bohm_profile_rel_l2_pct",
            "Wafer Bohm-profile error",
            "Bohm-profile relative-L2 error [%]",
        ),
    )
    y = np.arange(len(CASES), dtype=float)
    short_case_labels = {
        "reference": "Reference",
        "unequal_spacing": "Unequal spacing\n(+2.5 cm r)",
        "individual_size": "Middle-coil size\n(x1.6)",
        "individual_height": "Middle-coil height\n(+1.5 cm z)",
    }
    height = 0.34
    for axis, (metric, title, xlabel) in zip(axes, specs, strict=True):
        for offset, model_name in zip((-height / 2, height / 2), MODELS, strict=True):
            values = [float(lookup[(model_name, case)][metric]) for case in CASES]
            bars = axis.barh(
                y + offset,
                values,
                height,
                color=MODEL_COLORS[model_name],
                edgecolor=INK,
                linewidth=0.6,
                label=MODEL_LABELS[model_name],
                hatch="//" if model_name == "formal_sdf" else None,
            )
            axis.bar_label(bars, labels=[f"{value:.2f}%" for value in values], padding=3, fontsize=8.0)
        axis.set_yticks(y, [short_case_labels[case] for case in CASES])
        axis.invert_yaxis()
        axis.set_xlim(left=0.0)
        axis.set_xlabel(xlabel)
        axis.set_title(title, weight="bold")
        axis.grid(axis="x", color=GRID, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.16, right=0.96, bottom=0.18, top=0.77, wspace=0.42)
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.02), frameon=False)
    fig.suptitle(
        "02  Absolute reconstruction error by structure",
        x=0.055,
        y=0.965,
        ha="left",
        fontsize=15.2,
    )
    fig.text(
        0.055,
        0.905,
        "All values use the same plasma mask and the same 20-bin wafer-profile definition.",
        ha="left",
        fontsize=9.0,
        color=MID,
    )
    return _save(fig, out_dir, "02_formal_sdf_e1_case_errors")


def _plot_03(out_dir: Path, response_rows: list[dict[str, Any]]) -> list[str]:
    lookup = {
        (row["model"], row["case"], row["quantity"]): row for row in response_rows
    }
    deformed = CASES[1:]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), sharex="col")
    x = np.arange(len(deformed), dtype=float)
    offsets = (-0.10, 0.10)
    quantity_labels = {"ni": "Ion-density response", "bohm_profile": "Bohm-profile response"}
    for row_index, quantity in enumerate(("ni", "bohm_profile")):
        cosine_axis = axes[row_index, 0]
        gain_axis = axes[row_index, 1]
        for offset, model_name in zip(offsets, MODELS, strict=True):
            cosine = [lookup[(model_name, case, quantity)]["delta_cosine"] for case in deformed]
            gain = [lookup[(model_name, case, quantity)]["delta_gain"] for case in deformed]
            cosine_axis.plot(
                x + offset,
                cosine,
                color=MODEL_COLORS[model_name],
                marker="o" if model_name == "e1_causal_em" else "s",
                linestyle="none",
                markersize=7.2,
                markeredgecolor=INK,
                markeredgewidth=0.55,
                label=MODEL_LABELS[model_name],
            )
            gain_axis.plot(
                x + offset,
                gain,
                color=MODEL_COLORS[model_name],
                marker="o" if model_name == "e1_causal_em" else "s",
                linestyle="none",
                markersize=7.2,
                markeredgecolor=INK,
                markeredgewidth=0.55,
            )
            for axis, values in ((cosine_axis, cosine), (gain_axis, gain)):
                for xpos, value in zip(x + offset, values, strict=True):
                    axis.annotate(
                        f"{value:.2f}",
                        (xpos, value),
                        xytext=(0, 6),
                        textcoords="offset points",
                        ha="center",
                        fontsize=7.3,
                    )
        cosine_axis.axhline(1.0, color=INK, linewidth=1.0, linestyle="--")
        cosine_axis.axhline(0.0, color="#9CA3AF", linewidth=0.8)
        cosine_axis.set_ylim(-1.05, 1.16)
        cosine_axis.set_ylabel(f"{quantity_labels[quantity]}\ncosine similarity")
        gain_axis.axhline(1.0, color=INK, linewidth=1.0, linestyle="--")
        gain_values = [
            float(lookup[(model, case, quantity)]["delta_gain"])
            for model in MODELS
            for case in deformed
        ]
        positive = [value for value in gain_values if value > 0.0]
        if positive and max(positive) / min(positive) > 20.0:
            gain_axis.set_yscale("log")
        gain_axis.set_ylabel(f"{quantity_labels[quantity]}\npredicted / COMSOL change norm")
        for axis in (cosine_axis, gain_axis):
            axis.grid(axis="y", color=GRID, linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)
    for axis in axes[-1]:
        axis.set_xticks(x, [CASE_LABELS[case].split("\n")[0] for case in deformed])
    axes[0, 0].set_title("Response direction (1 = aligned)", weight="bold")
    axes[0, 1].set_title("Response magnitude (1 = calibrated)", weight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.13, right=0.975, bottom=0.16, top=0.82, hspace=0.32, wspace=0.28)
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.025), frameon=False)
    fig.suptitle(
        "03  Structural-response fidelity relative to the reference layout",
        x=0.055,
        y=0.975,
        ha="left",
        fontsize=15.2,
    )
    fig.text(
        0.055,
        0.928,
        "Direction and gain are computed from paired prediction changes; dashed lines mark the ideal value.",
        ha="left",
        fontsize=9.0,
        color=MID,
    )
    return _save(fig, out_dir, "03_formal_sdf_e1_response_fidelity")


def _plot_04(out_dir: Path, model_audits: dict[str, dict[str, Any]]) -> list[str]:
    histories = {
        "formal_sdf": pd.read_csv(
            FORMAL_RUN
            / "models/u_no/eval_protocol/interp/train/scalars/metrics_partial.csv"
        ),
        "e1_causal_em": pd.read_csv(
            E1_RUN / "models/u_no/eval_protocol/interp/train/scalars/metrics_partial.csv"
        ),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    for model_name in MODELS:
        history = histories[model_name]
        epoch = history["epoch"].to_numpy(float)
        color = MODEL_COLORS[model_name]
        axes[0].plot(
            epoch,
            history["train_data_loss"],
            color=color,
            linestyle="--",
            linewidth=1.35,
            alpha=0.78,
            label=f"{MODEL_LABELS[model_name]} train",
        )
        axes[0].plot(
            epoch,
            history["val_data_loss"],
            color=color,
            linewidth=2.0,
            label=f"{MODEL_LABELS[model_name]} validation",
        )
        valid = history["selection_valid_flag"].to_numpy(float) > 0.5
        axes[1].plot(
            epoch[valid],
            history.loc[valid, "selection_score_group_default"],
            color=color,
            linewidth=1.8,
            label=MODEL_LABELS[model_name],
        )
        selected = int(model_audits[model_name]["validation_selected_epoch"])
        selected_rows = history.loc[history["epoch"].round().astype(int) == selected]
        if len(selected_rows) != 1:
            raise ValueError(f"selected epoch {selected} missing for {model_name}")
        score = float(selected_rows.iloc[0]["selection_score_group_default"])
        axes[1].scatter([selected], [score], color=color, edgecolor=INK, zorder=4)
        axes[1].axvline(selected, color=color, linewidth=1.0, linestyle=":", alpha=0.8)
        axes[1].annotate(
            f"epoch {selected}",
            (selected, score),
            xytext=(4, 6),
            textcoords="offset points",
            fontsize=7.8,
            color=color,
        )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch index")
    axes[0].set_ylabel("Supervised data loss [normalized]")
    axes[0].set_title("Training and validation data loss", weight="bold")
    axes[0].legend(frameon=False, fontsize=7.6)
    axes[1].set_xlabel("Epoch index")
    axes[1].set_ylabel("Validation selection score [normalized]")
    axes[1].set_title("Validation-only checkpoint selection", weight="bold")
    axes[1].legend(frameon=False, fontsize=8.0)
    for axis in axes:
        axis.grid(color=GRID, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.15, top=0.80, wspace=0.25)
    fig.suptitle(
        "04  Latest completed Formal-SDF and E1 learning histories",
        x=0.055,
        y=0.975,
        ha="left",
        fontsize=15.2,
    )
    fig.text(
        0.055,
        0.918,
        "Both runs use the fixed 957-case split and a 200-epoch budget; test cases do not select checkpoints.",
        ha="left",
        fontsize=9.0,
        color=MID,
    )
    return _save(fig, out_dir, "04_formal_sdf_e1_learning_history")


def _standard_anchor_error(run: Path, field: str) -> float:
    frame = pd.read_csv(
        run
        / "models/u_no/eval_protocol/interp/eval/spatial_distribution_by_case.csv"
    )
    selected = frame.loc[
        (frame["case_id"] == ANCHOR_CASE_ID) & (frame["var"] == field)
    ]
    if len(selected) != 1:
        raise ValueError(f"standard evaluation row missing: {run} {field}")
    return 100.0 * float(selected.iloc[0]["physical_rel_l2"])


def _validation_summary(
    *,
    out_dir: Path,
    structure_checks: dict[str, Any],
    model_audits: dict[str, dict[str, Any]],
    case_rows: list[dict[str, Any]],
    profiles: dict[str, dict[str, np.ndarray]],
    truth: dict[str, dict[str, np.ndarray]],
    predictions: dict[str, dict[str, dict[str, np.ndarray]]],
    mask: np.ndarray,
) -> dict[str, Any]:
    lookup = {(row["model"], row["case"]): row for row in case_rows}
    standard_checks: dict[str, Any] = {}
    for model_name, run in (("formal_sdf", FORMAL_RUN), ("e1_causal_em", E1_RUN)):
        for field in FIELDS:
            custom = float(lookup[(model_name, "reference")][f"{field}_rel_l2_pct"])
            standard = _standard_anchor_error(run, field)
            standard_checks[f"{model_name}__{field}"] = {
                "custom_comsol_error_pct": custom,
                "saved_dataset_error_pct": standard,
                "absolute_difference_pp": abs(custom - standard),
            }
    max_standard_difference = max(
        float(value["absolute_difference_pp"]) for value in standard_checks.values()
    )

    saved_profiles = np.load(
        ROOT
        / "reports/icp_conference_materials/uno_three_geometry_comsol_validation_v1"
        / "comparison_arrays.npz",
        allow_pickle=False,
    )
    saved_truth = np.asarray(saved_profiles["comsol_wafer_profiles"], dtype=np.float64)
    computed_truth = np.stack(
        [
            np.asarray(profiles["truth"][case], dtype=np.float64)
            for case in CASES
        ]
    )
    truth_profile_error = float(
        np.max(np.abs(saved_truth - computed_truth))
        / max(float(np.max(np.abs(saved_truth))), 1.0e-30)
    )
    all_arrays = [
        np.asarray(truth[case][field]) for case in CASES for field in FIELDS
    ] + [
        np.asarray(predictions[model][case][field])
        for model in MODELS
        for case in CASES
        for field in FIELDS
    ]
    all_finite = all(bool(np.isfinite(value).all()) for value in all_arrays)
    ready = bool(
        all_finite
        and max_standard_difference < 1.0e-3
        and truth_profile_error < 1.0e-6
        and structure_checks["anchor_part_sdf_reconstruction_max_abs"] == 0.0
        and structure_checks["anchor_vacuum_reconstruction_max_abs"] == 0.0
        and all(
            float(audit["reference_dynamic_feature_max_abs_difference"]) <= 1.0e-6
            for audit in model_audits.values()
        )
    )
    summary = {
        "schema": "icp-formal-sdf-e1-four-structure-evaluation-v1",
        "status": "share_with_caveats" if ready else "needs_revision",
        "ready_for_single_seed_comparison": ready,
        "evaluation_scope": {
            "models": list(MODELS),
            "seed": 1237,
            "cases": list(CASES),
            "comsol_version": "6.4",
            "comsol_study": "std2 / Study 2: Optimization",
            "field_metric": "physical-space plasma-masked relative L2",
            "bohm_metric": "10 wafer-near layers; 20 equal-area radial bins; profile relative L2",
        },
        "structure_checks": structure_checks,
        "model_audits": model_audits,
        "standard_reference_case_reconciliation": standard_checks,
        "max_standard_reference_error_difference_pp": max_standard_difference,
        "comsol_bohm_profile_reproduction_max_relative": truth_profile_error,
        "all_truth_and_prediction_arrays_finite": all_finite,
        "plasma_cell_count": int(np.count_nonzero(mask)),
        "required_caveats": [
            "Only seed 1237 is complete for E1; this is not a three-seed superiority result.",
            "The three deformations are out-of-training-support point checks, not coverage guarantees for the surrounding geometry space.",
            "E1 differs from Formal SDF in both inputs and auxiliary EM supervision, so the contrast is a model-design comparison rather than a representation-only causal estimate.",
            "COMSOL truth is fixed and reused; no new COMSOL solve was run by this evaluation.",
        ],
        "output_dir": out_dir.relative_to(ROOT).as_posix(),
    }
    return summary


def main() -> int:
    args = _args()
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _style()

    manifest = json.loads((COMSOL / "run_manifest.json").read_text(encoding="utf-8"))
    if not bool(manifest.get("complete")):
        raise RuntimeError(f"COMSOL validation is incomplete: {COMSOL}")
    comsol_raw, comsol_r, comsol_z, valid = comsol_eval._load_comsol(COMSOL)
    truth = {
        case: {
            field: np.asarray(comsol_raw[COMSOL_CASE_NAMES[case]][field], dtype=np.float64)
            for field in FIELDS
        }
        for case in CASES
    }
    features, stacks, layouts, r, z, structure_checks = _load_structural_features()
    plasma = np.asarray(structure_checks.pop("plasma"), dtype=bool)
    anchor_row = dict(structure_checks.pop("anchor_row"))
    if not np.array_equal(valid, plasma):
        raise ValueError("COMSOL valid mask and model plasma mask differ")
    if not np.allclose(comsol_r, r, rtol=0.0, atol=1.0e-6):
        raise ValueError("COMSOL and model radial grids differ")
    if not np.allclose(comsol_z, z, rtol=0.0, atol=1.0e-6):
        raise ValueError("COMSOL and model axial grids differ")

    predictions: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    model_audits: dict[str, dict[str, Any]] = {}
    predictions["formal_sdf"], model_audits["formal_sdf"] = _predict_model(
        model_name="formal_sdf",
        run=FORMAL_RUN,
        features=features,
        anchor_row=anchor_row,
        causal=False,
    )
    predictions["e1_causal_em"], model_audits["e1_causal_em"] = _predict_model(
        model_name="e1_causal_em",
        run=E1_RUN,
        features=features,
        anchor_row=anchor_row,
        causal=True,
    )
    case_rows, response_rows, profiles = _metrics(
        truth=truth,
        predictions=predictions,
        mask=plasma,
        r=r,
    )
    _write_csv(out_dir / "case_metrics.csv", case_rows)
    _write_csv(out_dir / "response_metrics.csv", response_rows)

    npz_payload: dict[str, np.ndarray] = {
        "r_coords": r,
        "z_coords": z,
        "plasma_mask": plasma.astype(np.uint8),
        "radial_centers": np.asarray(profiles["radial_centers"]["value"], dtype=np.float32),
    }
    for case in CASES:
        npz_payload[f"{case}__coil_stack"] = np.asarray(stacks[case], dtype=np.uint8)
        for field in FIELDS:
            npz_payload[f"{case}__{field}__comsol"] = np.asarray(
                truth[case][field], dtype=np.float32
            )
            for model_name in MODELS:
                npz_payload[f"{case}__{field}__{model_name}"] = np.asarray(
                    predictions[model_name][case][field], dtype=np.float32
                )
        npz_payload[f"{case}__bohm_profile__comsol"] = np.asarray(
            profiles["truth"][case], dtype=np.float32
        )
        for model_name in MODELS:
            npz_payload[f"{case}__bohm_profile__{model_name}"] = np.asarray(
                profiles[model_name][case], dtype=np.float32
            )
    np.savez_compressed(out_dir / "evaluation_arrays.npz", **npz_payload)

    figures = {
        "00": _plot_00(
            out_dir=out_dir,
            truth=truth,
            predictions=predictions,
            case_rows=case_rows,
            layouts=layouts,
            plasma=plasma,
            r=r,
            z=z,
        ),
        "01": _plot_01(out_dir=out_dir, profiles=profiles, case_rows=case_rows),
        "02": _plot_02(out_dir, case_rows),
        "03": _plot_03(out_dir, response_rows),
        "04": _plot_04(out_dir, model_audits),
    }
    summary = _validation_summary(
        out_dir=out_dir,
        structure_checks=structure_checks,
        model_audits=model_audits,
        case_rows=case_rows,
        profiles=profiles,
        truth=truth,
        predictions=predictions,
        mask=plasma,
    )
    summary["figures"] = figures
    (out_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "figure_manifest.json").write_text(
        json.dumps(figures, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "out_dir": out_dir.relative_to(ROOT).as_posix(),
                "figures": figures,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
