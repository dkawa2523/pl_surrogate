"""Check the short ICP public-entry run against its original fields and grids."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from plasma_surrogate.core.config import read_config


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    source_config = ROOT / "experiments/foundation/icp_public/config.yaml"
    request_config = ROOT / "experiments/foundation/icp_public/request.yaml"
    cfg = read_config(source_config)
    run = Path(cfg["run_dir"])
    source = Path(cfg["dataset"]["root"])
    lane = run / "models/ffno/eval_protocol/structure_holdout"
    split = json.loads((run / "preprocessing/split/split_structure_holdout_v1.json").read_text())
    assert all(not set(split[a]) & set(split[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test")))
    with (source / cfg["dataset"]["index_csv"]).open(newline="") as stream:
        cases = {row["case_id"]: row for row in csv.DictReader(stream)}
    groups = {part: {cases[key]["base_case_id"] for key in ids} for part, ids in split.items()}
    assert all(not groups[a] & groups[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test")))
    # This short fixture has six independently grouped shapes, two held out.
    assert len(groups["test"]) == 2 and len(split["test"]) == 12
    with (run / "leaderboard.csv").open(newline="") as stream:
        published, = csv.DictReader(stream)
    evaluated = json.loads((lane / "eval/summary.json").read_text())
    assert evaluated["status"] == "succeeded" and evaluated["validity_flags"]["target_metrics_valid"]
    prediction_root = lane / "predictions"
    requests = json.loads((prediction_root / "cases_summary.json").read_text())["cases"]
    assert [(row["role"], row["case_id"]) for row in requests] == [("single", split["test"][0]), ("batch", split["test"][1])]
    metrics = {}
    replay_errors = {}
    with np.load(lane / "eval/test_predictions.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["case_ids"], split["test"])
        np.testing.assert_array_equal(archive["targets"], [target["id"] for target in cfg["dataset"]["targets"]])
        masks = []
        for case_id in split["test"]:
            with np.load(source / cases[case_id]["structure_npz"], allow_pickle=False) as geometry:
                masks.append(geometry["mask_plasma"] > 0.5)
        masks = np.stack(masks)
        np.testing.assert_array_equal(archive["mask_plasma"] > 0.5, masks)
        for column, target in enumerate(cfg["dataset"]["targets"]):
            name = target["id"]
            truth = []
            for case_id in split["test"]:
                with np.load(source / cases[case_id]["fields_npz"], allow_pickle=False) as raw:
                    truth.append(raw[target["source_key"]])
            truth = np.stack(truth).astype(np.float64)
            np.testing.assert_array_equal(archive[f"true_{column}"][:, 0], truth)
            prediction = archive[f"pred_{column}"][:, 0].astype(np.float64)
            rmse = float(np.sqrt(np.mean((prediction - truth)[masks] ** 2)))
            np.testing.assert_allclose(rmse, float(published[f"test_rmse_{name}_plasma"]), rtol=1e-12)
            np.testing.assert_allclose(rmse, evaluated["rmse_plasma"][name], rtol=1e-12)
            metrics[name] = {"rmse_plasma": rmse, "units": target["units"]}
            for row in requests:
                index = split["test"].index(row["case_id"])
                with np.load(prediction_root / row["artifacts"]["fields_phys"], allow_pickle=False) as fields:
                    replay = fields[name][0].astype(np.float64)
                error = float(np.linalg.norm(replay - prediction[index]) / np.linalg.norm(prediction[index]))
                assert error < 2e-6
                replay_errors[name] = max(replay_errors.get(name, 0.0), error)
        for row in requests:
            with np.load(source / cases[row["case_id"]]["structure_npz"], allow_pickle=False) as raw:
                expected_coordinates = np.stack(np.meshgrid(raw["r_coords"], raw["z_coords"], indexing="xy")).astype(np.float32)
                expected_mask = raw["mask_plasma"] > 0.5
            with np.load(prediction_root / row["artifacts"]["geometry"], allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["coord_grid"], expected_coordinates)
                np.testing.assert_array_equal(saved["mask_plasma"] > 0.5, expected_mask)
    report = {
        "purpose": "one-epoch functional consistency on a second real dataset; no production accuracy claim",
        "source_config": str(source_config.relative_to(ROOT)),
        "request_config": str(request_config.relative_to(ROOT)),
        "execution": {
            "model": "ffno", "epochs": cfg["models"]["ffno"]["epochs"],
            "checkpoint_dir": str((lane / "checkpoints").relative_to(ROOT)),
            "metric_region": cfg["eval"]["mask_metrics"],
        },
        "dataset": str(source), "cases": split, "structure_groups": {key: sorted(value) for key, value in groups.items()},
        "metrics": metrics, "replay_max_relative_l2": replay_errors,
        "coordinate_source": "rz_linear; saved arrays matched original structure r/z arrays",
        "grid": requests[0]["metadata"]["grid"],
        "coordinate_units": "not declared by this source configuration; no physical-length claim",
        "verification": "raw teachers, case order, target order, domains, grids, independent RMSE and inference replay matched",
    }
    (run / "independent_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Verified {len(split['test'])} held-out ICP cases, four targets and two inference requests in {run}")


if __name__ == "__main__":
    main()
