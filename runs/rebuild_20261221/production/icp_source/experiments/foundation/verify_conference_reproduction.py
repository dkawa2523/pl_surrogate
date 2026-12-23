"""Independently compare fresh physical predictions with adopted conference values.

This experiment reads raw teacher/geometry NPZ files and computes its reference
metrics in NumPy. It does not call the product's metric implementations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "experiments/foundation/conference_reproduction/input_reference.json"
COMMON_CASE = "case_td003_pp0_3_gamma_004__steady"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def relative_gradient(truth: np.ndarray, prediction: np.ndarray, mask: np.ndarray, r: np.ndarray, z: np.ndarray) -> float:
    true_z, true_r = np.gradient(truth, z, r, edge_order=1)
    pred_z, pred_r = np.gradient(prediction, z, r, edge_order=1)
    valid_r, valid_z = np.zeros_like(mask), np.zeros_like(mask)
    valid_r[:, 1:-1] = mask[:, 1:-1] & mask[:, :-2] & mask[:, 2:]
    valid_z[1:-1, :] = mask[1:-1, :] & mask[:-2, :] & mask[2:, :]
    numerator = np.sum((pred_r[valid_r] - true_r[valid_r]) ** 2) + np.sum((pred_z[valid_z] - true_z[valid_z]) ** 2)
    denominator = np.sum(true_r[valid_r] ** 2) + np.sum(true_z[valid_z] ** 2)
    return float(np.sqrt(numerator / denominator)) if denominator > 0.0 else float("nan")


def compare_fitted_channels(current: Path, original: Path) -> None:
    name = "preprocessing/scalers/by_split/interp/coord_feature_scaler.json"
    actual = json.loads((current / name).read_text())["channels"]
    expected = json.loads((original / name).read_text())["channels"]
    assert set(actual) == set(expected), "Fitted spatial channel set changed"
    for channel, reference in expected.items():
        assert actual[channel]["type"] == reference["type"], channel
        for statistic in ("mean", "std", "min", "max"):
            if statistic in reference:
                np.testing.assert_allclose(actual[channel][statistic], reference[statistic], rtol=1e-10, atol=1e-12, err_msg=channel)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--run-root", type=Path, default=ROOT / "runs/rebuild_20261221/production/foundation/conference_fixed")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    for name, expected in reference["reference_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, f"Reference changed: {name}"
    recipes = {row["model"]: row for row in reference["models"]}
    selected = args.models or list(recipes)
    if len(selected) != len(set(selected)) or set(selected) - recipes.keys():
        parser.error("Select distinct models from the frozen reference")
    adopted = {row["model_id"]: row for row in read_csv(ROOT / reference["macro_reference"])}
    original_cases = {(row["model"], row["case_id"]): row for row in read_csv(ROOT / reference["case_reference"])}
    membership = reference["membership"]
    cfg = yaml.safe_load((args.run_root / selected[0] / "resolved_config.yaml").read_text(encoding="utf-8"))
    dataset = Path(cfg["dataset"]["root"])
    index = {row["case_id"]: row for row in read_csv(dataset / cfg["dataset"]["index_csv"])}
    targets = [target["id"] for target in cfg["dataset"]["targets"]]
    source_keys = {target["id"]: target.get("source_key", target["id"]) for target in cfg["dataset"]["targets"]}
    units = {target["id"]: target.get("units", "unspecified") for target in cfg["dataset"]["targets"]}
    truth = {name: [] for name in targets}
    training = {name: [] for name in targets}
    masks, training_masks = [], []
    for partition, fields, geometry_masks in (("train", training, training_masks), ("test", truth, masks)):
        for case_id in membership[partition]:
            case = index[case_id]
            with np.load(dataset / case["fields_npz"]) as fields_npz:
                for name in targets:
                    fields[name].append(np.asarray(fields_npz[source_keys[name]], dtype=np.float64).squeeze())
            with np.load(dataset / case["structure_npz"]) as structure:
                geometry_masks.append(np.asarray(structure["mask_plasma"]) > 0.5)
    masks, training_masks = np.asarray(masks), np.asarray(training_masks)
    truth = {name: np.asarray(values) for name, values in truth.items()}
    training = {name: np.asarray(values) for name, values in training.items()}
    r = np.load(dataset / "geometry/r_coords.npy").astype(np.float64)
    z = np.load(dataset / "geometry/z_coords.npy").astype(np.float64)
    train_reference = {}
    for name in targets:
        mean = np.mean(training[name], axis=0)
        train_reference[name] = float(100.0 * np.mean([
            np.linalg.norm((mean - field)[mask]) / np.linalg.norm(field[mask]) for field, mask in zip(truth[name], masks)
        ]))
    macro_rows, case_rows, plotted, source_changes, replay_errors = [], [], {}, {}, {}
    for model in selected:
        recipe = recipes[model]
        run = args.run_root / model
        split = json.loads((run / "preprocessing/split/split_interp_v1.json").read_text())
        assert {key: split[key] for key in membership} == membership
        compare_fitted_channels(run, ROOT / recipe["source_run"])
        scalers = json.loads((run / "preprocessing/scalers/by_split/interp/y_scalers.json").read_text())
        for name in targets:
            raw_values = training[name][training_masks]
            np.testing.assert_allclose(scalers[name]["mean"], [np.mean(raw_values)], rtol=1e-12)
            np.testing.assert_allclose(scalers[name]["std"], [np.std(raw_values)], rtol=1e-12)
        leaderboard = {row["model_id"]: row for row in read_csv(run / "leaderboard.csv")}[model]
        assert leaderboard["target_metrics_valid"] == "True"
        lane = run / "models" / model / "eval_protocol/interp"
        replay_root = lane / "predictions"
        replay_cases = json.loads((replay_root / "cases_summary.json").read_text())["cases"]
        assert [item["case_id"] for item in replay_cases] == membership["test"]
        reevaluation = json.loads((lane / "eval/summary.json").read_text())
        assert reevaluation["status"] == "succeeded"
        assert reevaluation["metric_region"] == "plasma_only"
        replay_errors[model] = 0.0
        with np.load(lane / "eval/test_predictions.npz") as pairs:
            assert pairs["case_ids"].tolist() == membership["test"]
            assert pairs["targets"].tolist() == targets
            assert str(pairs["metric_region"].item()) == "plasma_only"
            active = np.broadcast_to(pairs["mask_plasma"] > 0.5, masks.shape)
            np.testing.assert_array_equal(active, masks)
            for position, name in enumerate(targets):
                np.testing.assert_array_equal(pairs[f"true_{position}"][:, 0], truth[name])
                prediction = pairs[f"pred_{position}"][:, 0].astype(np.float64)
                assert np.all(np.isfinite(prediction[masks]))
                pooled_rmse = float(np.sqrt(np.mean((prediction - truth[name])[masks] ** 2)))
                np.testing.assert_allclose(pooled_rmse, float(leaderboard[f"test_rmse_{name}_plasma"]), rtol=1e-12)
                np.testing.assert_allclose(pooled_rmse, reevaluation["rmse_plasma"][name], rtol=1e-12)
                relative_errors = []
                for position_case, case_id in enumerate(membership["test"]):
                    field, pred, mask = truth[name][position_case], prediction[position_case], masks[position_case]
                    replay = replay_cases[position_case]
                    assert replay["metadata"]["targets"] == [{"id": target, "units": units[target]} for target in targets]
                    assert replay["metadata"]["grid"]["coord_units"] == {"r": "m", "z": "m"}
                    with np.load(replay_root / replay["artifacts"]["fields_phys"]) as restored:
                        restored_field = restored[name][0].astype(np.float64)
                    difference = float(np.linalg.norm((restored_field - pred)[mask]))
                    scale = float(np.linalg.norm(pred[mask]))
                    replay_error = difference / scale if scale > 0.0 else difference
                    assert replay_error < 2e-6, (model, name, case_id, replay_error)
                    replay_errors[model] = max(replay_errors[model], replay_error)
                    with np.load(replay_root / replay["artifacts"]["geometry"]) as restored_geometry:
                        np.testing.assert_array_equal(restored_geometry["mask_plasma"] > 0.5, mask)
                        np.testing.assert_array_equal(restored_geometry["coord_grid"][0], np.broadcast_to(r, mask.shape))
                        np.testing.assert_array_equal(restored_geometry["coord_grid"][1], np.broadcast_to(z[:, None], mask.shape))
                    residual = (pred - field)[mask]
                    relative = float(np.linalg.norm(residual) / np.linalg.norm(field[mask]))
                    relative_errors.append(relative)
                    peak_error = 100.0 * residual / np.max(np.abs(field[mask]))
                    historical = original_cases[(model, case_id)]
                    case_rows.append({
                        "model": model, "case_id": case_id, "target": name,
                        "rmse": float(np.sqrt(np.mean(residual ** 2))),
                        "relative_rmse_pct": 100.0 * relative,
                        "adopted_relative_rmse_pct": 100.0 * float(historical[f"rel_rmse_{name}"]),
                        "relative_gradient_error": relative_gradient(field, pred, mask, r, z),
                        "adopted_relative_gradient_error": float(historical[f"rel_gradient_error_{name}"]),
                        "mean_abs_peak_percent_error": float(np.mean(np.abs(peak_error))),
                        "adopted_mean_abs_peak_percent_error": float(historical[f"mean_abs_peak_percent_error_{name}"]),
                        "signed_error_map_saturation_fraction": float(np.mean(np.abs(peak_error) > 10.0)),
                    })
                measured = float(100.0 * np.mean(relative_errors))
                old_value = float(adopted[model][f"case_macro_relative_rmse_{name}_pct"])
                np.testing.assert_allclose(old_value, np.mean([
                    float(original_cases[(model, case_id)][f"rel_rmse_{name}"]) * 100.0 for case_id in membership["test"]
                ]), rtol=1e-12)
                macro_rows.append({
                    "model": model, "target": name, "units": units[name],
                    "case_macro_relative_rmse_pct": measured, "adopted_pct": old_value,
                    "limit_pct": reference["relative_error_limit"] * old_value,
                    "passed": measured <= reference["relative_error_limit"] * old_value,
                    "case_p90_relative_rmse_pct": float(100.0 * np.percentile(relative_errors, 90)),
                    "case_worst_relative_rmse_pct": float(100.0 * np.max(relative_errors)),
                    "training_mean_reference_pct": train_reference[name], "pooled_rmse": pooled_rmse,
                })
                plotted.setdefault(model, {})[name] = prediction[membership["test"].index(COMMON_CASE)]
        record = json.loads((run / "execution.json").read_text())
        assert record["exit_code"] == 0 and record["status"] == "succeeded"
        source_changes[model] = record["source_files_changed_during_execution"]
        assert not source_changes[model], f"Changed training source for {model}"
    output = (args.output_dir or args.run_root / "verification").resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "macro_metrics.csv", macro_rows)
    write_csv(output / "case_metrics.csv", case_rows)
    all_selected_pass = all(row["passed"] for row in macro_rows)
    full = len(selected) == len(recipes)
    summary = {
        "status": ("passed" if all_selected_pass else "failed") if full else "partial",
        "all_selected_models_pass": all_selected_pass,
        "verified_models": selected, "required_models": list(recipes),
        "metric": "100 * mean over13cases(RMSE over plasma / RMS raw truth over plasma)",
        "gradient_metric": "central differences in physical r/z; only in-plasma central stencils",
        "peak_error_metric": "signed physical error / each raw truth's in-plasma absolute peak * 100",
        "reference_sha256": reference["reference_sha256"],
        "limit": "each adopted model/target macro error * 1.05",
        "membership": membership, "units": units,
        "source_files_changed_during_execution": source_changes,
        "restored_max_relative_l2": replay_errors,
        "raw_truth_masks_case_order_target_order_fitted_channels_and_pooled_metrics": "verified",
        "macro_metrics": macro_rows,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for target, ax in zip(targets, axes.flat):
        rows = [row for row in macro_rows if row["target"] == target]
        positions = np.arange(len(rows))
        ax.bar(positions, [row["case_macro_relative_rmse_pct"] for row in rows], label="Fresh run")
        ax.scatter(positions, [row["adopted_pct"] for row in rows], c="black", marker="x", label="Adopted")
        ax.set_xticks(positions, [row["model"] for row in rows], rotation=30, ha="right")
        ax.set_title(target)
        ax.set_ylabel("Case-macro relative RMSE [%]")
        ax.legend()
    fig.savefig(output / "macro_relative_rmse.png", dpi=160)
    plt.close(fig)
    case_position = membership["test"].index(COMMON_CASE)
    for target in targets:
        field, mask = truth[target][case_position], masks[case_position]
        minimum, maximum = float(np.min(field[mask])), float(np.max(field[mask]))
        fig, axes = plt.subplots(len(selected), 3, figsize=(12, 3 * len(selected)), squeeze=False, constrained_layout=True)
        for model, row_axes in zip(selected, axes):
            prediction = plotted[model][target]
            signed = 100.0 * (prediction - field) / np.max(np.abs(field[mask]))
            saturation = float(np.mean(np.abs(signed[mask]) > 10.0))
            for ax, values, title in zip(row_axes, [field, prediction, signed], ["Raw truth", model, f"Signed error: {saturation:.2%} outside ±10%"]):
                error_map = ax is row_axes[2]
                plotted_map = ax.imshow(np.ma.array(values, mask=~mask), origin="lower", extent=[r[0], r[-1], z[0], z[-1]],
                    vmin=-10.0 if error_map else minimum, vmax=10.0 if error_map else maximum,
                    cmap="coolwarm" if error_map else "viridis", aspect="auto")
                ax.set_title(title)
                ax.set_xlabel("r [m]")
                ax.set_ylabel("z [m]")
                fig.colorbar(plotted_map, ax=ax, label="peak-normalized error [%]" if error_map else f"{target} [{units[target]}]")
        fig.suptitle(f"{COMMON_CASE}: {target}")
        fig.savefig(output / f"common_case_{target}.png", dpi=130)
        plt.close(fig)
    print(json.dumps({"status": summary["status"], "all_selected_models_pass": all_selected_pass, "verified_models": selected, "output": str(output)}, indent=2))
    if not all_selected_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
