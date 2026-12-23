from __future__ import annotations

import csv
import json
from argparse import Namespace
from pathlib import Path

import pytest

from experiments.icp_stage4.scripts import collect_operator_case_spatial_plots as plots
from experiments.icp_stage4.scripts.run_icp_axisymmetric_operator_case_v1 import (
    MODELS, REPRESENTATIONS, _best_run, _score, generate,
)
from plasma_surrogate.core.config import read_config


def test_generates_eight_families_and_three_candidates(tmp_path) -> None:
    args = Namespace(config_root=tmp_path / "configs", run_root=tmp_path / "runs", smoke=True, unet_root=tmp_path / "controls")
    manifest = generate(args)
    assert len(manifest) == 24
    assert {(row["representation"], row["model"]) for row in manifest} == {
        (representation, model)
        for representation in ("dimension", "union_sdf")
        for model in ("u_no", "cno", "ffno", "fno")
    }
    cfg = read_config(tmp_path / "configs/screen/dimension/fno/candidate_1.yaml")
    train = cfg["models"]
    assert "unet" not in train
    assert train["fno"]["epochs"] == 2
    assert train["fno"]["model_cfg"]["operator_response_cfg"]["enabled"] is True
    assert train["fno"]["selection"]["mode"] == "best_val_spatial_objective"
    assert cfg["eval_protocol"]["primary_split"] == "structure_holdout"
    spatial = cfg["train"]["loss"]["supervised"]["spatial"]
    assert spatial["gradient_weight"] == 0.0
    assert spatial["multiscale_weight"] == 0.0


@pytest.fixture
def final_runs(tmp_path):
    configs, runs = tmp_path / "configs", tmp_path / "runs"
    configs.mkdir()
    final = []
    for representation in REPRESENTATIONS:
        for model in MODELS:
            for seed, score, test in [(1237, 0.20, 0.1), (823, 0.20, 0.8), (411, 0.25, 0.01)]:
                key = Path("final") / representation / model / f"seed_{seed}"
                run = runs / key
                run.mkdir(parents=True)
                table = run / "leaderboard.csv"
                table.write_text(
                    "validation_selection_metric,validation_selection_mode,validation_selection_reliable,"
                    "validation_selection_value,surrogate_quality_score\n"
                    f"selected_epoch_score,min,True,{score},{test}\n"
                )
                final.append(dict(stage="final", model=model, representation=representation, seed=seed,
                                  run=str(run), config=str(configs / key.with_suffix(".yaml"))))
    (configs / "final_manifest.json").write_text(json.dumps(final))
    return final


def test_score_uses_validation_selection_value_without_test_leakage(final_runs) -> None:
    item = final_runs[-1]
    run = Path(item["run"])
    assert _score(run) == 0.25
    assert Path(_best_run(final_runs, item["model"], item["representation"])) == run.parent / "seed_823"
    with pytest.raises(ValueError, match="Missing final runs"):
        _best_run(final_runs[:-1], item["model"], item["representation"])
    table = run / "leaderboard.csv"
    table.write_text(table.read_text().replace("True", "False"), encoding="utf-8")
    with pytest.raises(ValueError, match="reliable validation"):
        _score(run)


def test_spatial_report_collects_all_held_out_plots_from_validation_winners(final_runs, tmp_path, monkeypatch):
    configs, runs, out = tmp_path / "configs", tmp_path / "runs", tmp_path / "report"
    winners = [item for item in final_runs if item["seed"] == 823]
    cases = ["case_g031_op06", "case_g003_op02", "case_g005_op01"]
    for row in winners:
        winner = Path(row["run"])
        model = row["model"]
        split = winner / "preprocessing/split/split_structure_holdout_v1.json"
        split.parent.mkdir(parents=True)
        split.write_text(json.dumps({"test": cases}))
        (winner / "resolved_config.yaml").write_text(
            "eval:\n  spatial_distribution_audit:\n    enabled: true\n"
            "    plot_representative_cases: true\n    plot_worst_cases: 2\n"
        )
        folder = winner / "models" / model / "eval_protocol/structure_holdout/eval/plots"
        folder.mkdir(parents=True)
        metrics = ["var,case_index,case_id,distribution_error_score"]
        for target in ("ne", "ni", "Te", "phi"):
            scores = [9, 8, 1] if target == "ne" else [3, 2, 1]
            metrics.extend(f"{target},{i},{key},{scores[i]}" for i, key in enumerate(cases))
            for rank, key in (("median", cases[1]), ("p90", cases[0]), ("worst", cases[0])):
                (folder / f"spatial_distribution_{rank}_{target}_{key}.png").write_bytes(b"plot")
        (folder.parent / "spatial_distribution_by_case.csv").write_text("\n".join(metrics))
        extra = folder / "spatial_distribution_worst_ne_case_g003_op02.png"
        extra.write_bytes(b"extra")
    checked = []
    monkeypatch.setattr(plots, "execution_seconds", lambda run, config: checked.append((run, config)))
    plots.collect(configs, runs, out)
    assert checked == [(Path(item["run"]), Path(item["config"])) for item in final_runs]
    with (out / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8 * 9
    assert {row["seed"] for row in rows} == {"823"}
    assert {row["case_id"] for row in rows} == {"case_g031_op06", "case_g003_op02"}
    assert all((out / row["output"]).read_bytes() == Path(row["source"]).read_bytes() for row in rows)
    with pytest.raises(FileExistsError):
        plots.collect(configs, runs, out)
    other = tmp_path / "other"
    with pytest.raises(ValueError, match="requested roots"):
        plots.collect(configs, other, other)
    extra.unlink()
    with pytest.raises(ValueError, match="missing=.*g003_op02"):
        plots.collect(configs, runs, other)
    (folder / "spatial_distribution_worst_ne_case_g005_op01.png").write_bytes(b"wrong case")
    with pytest.raises(ValueError, match="unexpected=.*g005_op01"):
        plots.collect(configs, runs, other)
    split.write_text(json.dumps({"test": cases[:1]}))
    with pytest.raises(ValueError, match="held-out"):
        plots.collect(configs, runs, other)
    assert not other.exists()
