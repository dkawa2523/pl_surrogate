"""Check current GEC benchmarks against raw fields and a training-mean reference."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plasma_surrogate.core.config import read_config


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    output = None
    config_dir = ROOT / "configs/foundation"
    rows = []
    plotted = []
    reference = {}
    restored_errors = {}
    common_split = None
    common_score_definition = None
    for run_name in ("table", "structure"):
        cfg = read_config(config_dir / f"benchmark_gec_{run_name}.yaml")
        data_root = Path(cfg["dataset"]["root"])
        with (data_root / cfg["dataset"]["index_csv"]).open(newline="") as stream:
            cases = {row["case_id"]: row for row in csv.DictReader(stream)}
        run_root = Path(cfg["run_dir"])
        if output is None:
            output = run_root.parent
        assert run_root.parent == output
        split = json.loads((run_root / "preprocessing/split/split_interp_v1.json").read_text())
        if common_split is None:
            common_split = split
        assert split == common_split
        targets = [target["id"] for target in cfg["dataset"]["targets"]]
        truth = {name: [] for name in targets}
        train = {name: [] for name in targets}
        masks = []
        for partition, fields in (("train", train), ("test", truth)):
            for case_id in split[partition]:
                case = cases[case_id]
                with np.load(data_root / case["fields_npz"]) as archive:
                    for target in cfg["dataset"]["targets"]:
                        fields[target["id"]].append(archive[target["source_key"]].astype(np.float64))
                if partition == "test":
                    with np.load(data_root / case["structure_npz"]) as geometry:
                        masks.append(geometry["mask_plasma"] > 0.5)
        masks = np.asarray(masks)
        for name in targets:
            truth[name] = np.asarray(truth[name])
            mean_field = np.mean(train[name], axis=0)
            scale = np.sqrt(np.mean(truth[name][masks] ** 2))
            reference[name] = float(np.sqrt(np.mean((truth[name] - mean_field)[masks] ** 2)) / scale)

        with (run_root / "leaderboard.csv").open(newline="") as stream:
            leaderboard = {row["model_id"]: row for row in csv.DictReader(stream)}
        for model in cfg["models"]:
            row = leaderboard[model]
            definition = row["quality_score_definition_hash"]
            if common_score_definition is None:
                common_score_definition = definition
            assert definition == common_score_definition
            assert row["target_metrics_valid"] == "True"
            assert row["evaluation_region"] == "plasma_only"
            lane = run_root / "models" / model / "eval_protocol/interp"
            restored = json.loads((lane / "predictions/cases_summary.json").read_text())["cases"]
            assert [item["case_id"] for item in restored] == [split["test"][0]]
            result = json.loads((lane / "eval/summary.json").read_text())
            assert result["status"] == "succeeded"
            restored_errors[model] = 0.0
            with np.load(lane / "eval/test_predictions.npz") as archive:
                assert archive["case_ids"].tolist() == split["test"]
                assert archive["targets"].tolist() == targets
                np.testing.assert_array_equal(archive["mask_plasma"] > 0.5, masks)
                for i, name in enumerate(targets):
                    saved_truth = archive[f"true_{i}"][:, 0].astype(np.float64)
                    np.testing.assert_array_equal(saved_truth, truth[name])
                    prediction = archive[f"pred_{i}"][:, 0].astype(np.float64)
                    rmse = float(np.sqrt(np.mean((prediction - truth[name])[masks] ** 2)))
                    published = float(row[f"test_rmse_{name}_plasma"])
                    np.testing.assert_allclose(rmse, published, rtol=1e-12, atol=0)
                    np.testing.assert_allclose(rmse, result["rmse_plasma"][name], rtol=1e-12, atol=0)
                    fields_file = lane / "predictions" / restored[0]["artifacts"]["fields_phys"]
                    with np.load(fields_file) as fields:
                        replay = fields[name][0].astype(np.float64)
                    error = float(np.linalg.norm(replay - prediction[0]) / max(np.linalg.norm(prediction[0]), 1e-30))
                    assert error < 2e-6
                    restored_errors[model] = max(restored_errors[model], error)
                    scale = np.sqrt(np.mean(truth[name][masks] ** 2))
                    rows.append({
                        "model": model, "target": name, "rmse_plasma": rmse,
                        "relative_rmse_plasma": rmse / scale,
                        "training_mean_relative_rmse": reference[name],
                    })
                plotted.append((model, archive["pred_0"][0, 0].copy()))
    summary = {
        "dataset": "GEC-CCP index_27.csv", "epochs_per_model": 4,
        "cases": common_split, "independent_reference": "per-cell training-set arithmetic mean",
        "metric": "sqrt(mean((prediction - raw truth)^2)) over test plasma cells",
        "score_definition": common_score_definition, "models": rows,
        "restored_max_relative_l2": restored_errors,
        "verification": "raw truth, mask, case order, target order and independently recomputed RMSE matched",
    }
    (output / "independent_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "independent_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, target in zip(axes.flat, targets):
        selected = [row for row in rows if row["target"] == target]
        ax.bar([row["model"] for row in selected], [row["relative_rmse_plasma"] for row in selected])
        ax.axhline(reference[target], color="black", linestyle="--", label="Training mean")
        ax.set_title(target)
        ax.set_ylabel("Test plasma relative RMSE")
        ax.tick_params(axis="x", rotation=15)
        ax.legend()
    fig.savefig(output / "relative_rmse.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(15, 4), constrained_layout=True)
    sample = truth["ne"][0]
    low, high = float(np.min(sample[masks[0]])), float(np.max(sample[masks[0]]))
    for ax, (name, values) in zip(axes, [("Raw truth", sample), *plotted]):
        image = ax.imshow(np.where(masks[0], values, np.nan), origin="lower", vmin=low, vmax=high)
        ax.set_title(name)
        ax.set_xlabel("Radial grid index")
    axes[0].set_ylabel("Axial grid index")
    fig.colorbar(image, ax=list(axes), label="ne [m^-3]", shrink=0.7)
    fig.suptitle(f"ne [m^-3] | {common_split['test'][0]} | shared raw-truth colour scale")
    fig.savefig(output / "held_out_ne.png", dpi=150)
    plt.close(fig)
    print(f"Verified four models against raw fields and one training-only reference in {output}")


if __name__ == "__main__":
    main()
