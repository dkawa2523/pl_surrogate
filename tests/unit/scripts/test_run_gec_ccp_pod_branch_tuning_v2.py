from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys
import subprocess

import pytest
import yaml

from plasma_surrogate.core.config import read_config
from tests._config_presets import record_comparison


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "run_gec_ccp_pod_branch_tuning_v2.py"
BASE_CONFIG_ROOT = (
    ROOT / "configs" / "experimental" / "gec_ccp_nn_operator_comparison_v1"
)


def _load_script():
    name = "run_gec_ccp_pod_branch_tuning_v2"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _read_yaml(path: Path) -> dict:
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def test_spatial_tuning_prepares_current_inputs_without_rewriting_original_records(tmp_path: Path) -> None:
    source = ROOT / "scripts/run_gec_ccp_pod_spatial_tuning.py"
    output = tmp_path / "spatial_tuning"
    original = ROOT / "runs/gec_ccp_spatial_v3/configs/seed_412/n78/benchmark_ext0520_deeponet_pod_n78.yaml"
    recorded = original.read_bytes()
    subprocess.run([sys.executable, str(source), "--stage", "prepare", "--root", str(output)],
                   check=True, capture_output=True, text=True, cwd=ROOT)
    rows = json.loads((output / "tuning/candidate_manifest.json").read_text())
    assert len(rows) == 4
    for row in rows:
        cfg = read_config(row["config"])
        assert Path(cfg["dataset"]["root"]).is_absolute()
        assert Path(cfg["run_dir"]).is_relative_to(output)
        assert cfg["preprocessing"]["coord_grid_source"] == "rz_linear"
        assert cfg["preprocessing"]["coord_features"]["scaling"]["channel_modes"]["solid_proximity"] == "zscore"
        assert cfg["models"]["deeponet_pod"]["model_cfg"]["branch"]["activate_last_hidden"] is False
        assert cfg["eval_protocol"]["mode"] == "primary_axis"
        assert cfg["eval_protocol"]["primary_split"] == "interp"
    assert original.read_bytes() == recorded


def _write_csv(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def _leaderboard_row(
    *,
    validation: float,
    quality: float = 0.01,
    test_r2: float = 0.98,
) -> dict[str, object]:
    return {
        "model_id": "deeponet_pod",
        "validation_selection_reliable": "True",
        "validation_selection_mode": "min",
        "validation_selection_value": validation,
        "validation_selected_epoch": 42,
        "validation_selection_metric": "selected_epoch_score",
        "validation_selection_objective_version": "case_macro_spatial_rmse_v2",
        "selection_split": "interp",
        "surrogate_quality_score": quality,
        "test_r2_ne_plasma": test_r2,
        "test_r2_ni_plasma": test_r2 - 0.001,
        "test_r2_Te_plasma": test_r2 - 0.002,
        "test_r2_phi_plasma": test_r2 - 0.003,
        "protocol_variant": "pod_branch_tuned_v2_final_three_seed_n78_seed412",
        "scaler_fit_split": "interp",
        "loss_protocol_definition_hash": "loss-hash",
        "quality_score_definition_hash": "quality-hash",
        "target_schema_hash": "target-hash",
    }


def test_defaults_define_the_requested_validation_only_screen(monkeypatch) -> None:
    module = _load_script()
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])

    args = module._parse_args()

    assert args.root == Path("runs/gec_ccp_pod_branch_tuning_current")
    assert args.base_config_root == Path(
        "configs/experimental/gec_ccp_nn_operator_comparison_v1"
    )
    assert [candidate.candidate_id for candidate in module.CANDIDATES] == [
        "raw_act_h192x2",
        "zscore_act_h128x2",
        "zscore_act_h64x3",
    ]
    assert [candidate.hidden for candidate in module.CANDIDATES] == [
        (192, 192),
        (128, 128),
        (64, 64, 64),
    ]
    assert [candidate.descriptor_normalization for candidate in module.CANDIDATES] == [
        "none",
        "train_zscore",
        "train_zscore",
    ]


def test_prepare_changes_only_branch_fields_and_keeps_primary_interp(tmp_path: Path) -> None:
    module = _load_script()
    run_root = tmp_path / "pod_branch_v2"
    module.prepare_tuning(run_root, base_config_root=BASE_CONFIG_ROOT)

    base_path = (
        BASE_CONFIG_ROOT
        / "seed_412"
        / "n78"
        / "deeponet_pod.yaml"
    )
    base = _read_yaml(base_path)
    base_section = base["models"]["deeponet_pod"]
    manifest = json.loads(
        (run_root / "tuning" / "candidate_manifest.json").read_text(encoding="utf-8")
    )
    assert len(manifest) == 3
    assert {row["selection_data"] for row in manifest} == {
        "interpolation_validation_only"
    }
    assert {row["test_metrics_used_for_selection"] for row in manifest} == {False}

    by_id = {candidate.candidate_id: candidate for candidate in module.CANDIDATES}
    for candidate_id, candidate in by_id.items():
        path = (
            run_root
            / "tuning"
            / candidate_id
            / "configs"
            / "seed_412"
            / "n78"
            / "deeponet_pod.yaml"
        )
        benchmark = _read_yaml(path)
        protocol = benchmark["eval_protocol"]
        section = benchmark["models"]["deeponet_pod"]
        assert protocol == {
            **base["eval_protocol"],
            "mode": "primary_axis",
            "primary_split": "interp",
        }
        assert benchmark["preprocessing"]["split"]["interp_mode"] == "marginal"
        assert section["model_cfg"]["hidden"] == list(candidate.hidden)
        assert section["model_cfg"]["branch"] == {
            "activation": "gelu",
            "activate_last_hidden": True,
            "descriptor": {
                "mode": "raw",
                "dim": 114,
                "condition_dim": 4,
                "normalization": candidate.descriptor_normalization,
            },
        }
        assert section["model_cfg"]["basis"] == base_section["model_cfg"]["basis"]
        assert (
            section["model_cfg"]["coeff_loss_weight"]
            == base_section["model_cfg"]["coeff_loss_weight"]
        )
        assert section["optimizer"] == base_section["optimizer"]
        assert benchmark["train"]["loss"] == base["train"]["loss"]
        assert benchmark["runtime"] == base["runtime"]


def test_candidate_selection_uses_validation_only_even_when_test_order_conflicts(
    tmp_path: Path,
) -> None:
    module = _load_script()
    root = tmp_path / "run"
    values = {
        "raw_act_h192x2": (0.30, 0.999),
        "zscore_act_h128x2": (0.20, 0.990),
        "zscore_act_h64x3": (0.10, 0.100),
    }
    for candidate in module.CANDIDATES:
        validation, contradictory_test = values[candidate.candidate_id]
        _write_csv(
            module._leaderboard_path(root, candidate),
            _leaderboard_row(
                validation=validation,
                test_r2=contradictory_test,
            ),
        )

    selected = module.select_candidate(root)

    assert selected.candidate_id == "zscore_act_h64x3"
    selection = json.loads(
        (root / "tuning" / "selection.json").read_text(encoding="utf-8")
    )
    assert selection["selected_validation_value"] == pytest.approx(0.10)
    assert selection["test_metrics_consulted"] is False
    rows = list(
        csv.DictReader(
            (root / "tuning" / "validation_results.csv").open(encoding="utf-8")
        )
    )
    assert [row["candidate_id"] for row in rows if row["selected"] == "True"] == [
        "zscore_act_h64x3"
    ]

    mixed = _leaderboard_row(validation=0.05)
    mixed["validation_selection_objective_version"] = "different_definition"
    _write_csv(module._leaderboard_path(root, selected), mixed)
    with pytest.raises(ValueError, match="validation_selection_objective_version"):
        module.select_candidate(root)


def test_prepare_final_retains_primary_interp_for_all_three_seeds(tmp_path: Path) -> None:
    module = _load_script()
    root = tmp_path / "run"
    selected = next(
        item for item in module.CANDIDATES if item.candidate_id == "zscore_act_h128x2"
    )

    module.prepare_final(root, selected, base_config_root=BASE_CONFIG_ROOT)

    for seed in module.FINAL_SEEDS:
        path = (
            root
            / "final"
            / "configs"
            / f"seed_{seed}"
            / "n78"
            / "deeponet_pod.yaml"
        )
        benchmark = _read_yaml(path)
        assert benchmark["seed"] == seed
        assert benchmark["eval_protocol"]["mode"] == "primary_axis"
        assert benchmark["eval_protocol"]["primary_split"] == "interp"
        assert "interp_weight" not in benchmark["eval_protocol"]
        assert "extrap_weight" not in benchmark["eval_protocol"]
        assert (
            benchmark["models"]["deeponet_pod"]["model_cfg"]["branch"][
                "descriptor"
            ]["normalization"]
            == "train_zscore"
        )


def test_summarize_writes_validation_selected_manifest_comparison_and_report(
    tmp_path: Path,
) -> None:
    module = _load_script()
    root = tmp_path / "tuned"
    baseline = tmp_path / "baseline"

    # Lock the candidate before any final/test leaderboard is read.
    _write_csv(
        root / "tuning" / "raw_act_h192x2" / "run" / "placeholder.csv",
        {"unused": 1},
    )
    for index, candidate in enumerate(module.CANDIDATES):
        _write_csv(
            module._leaderboard_path(root, candidate),
            _leaderboard_row(validation=0.3 - 0.1 * index),
        )
        record_comparison(module._leaderboard_path(root, candidate).parent, 11.0 + index)
    selected = module.select_candidate(root)
    assert selected.candidate_id == "zscore_act_h64x3"

    final_values = {411: 0.12, 412: 0.10, 413: 0.11}
    for seed, validation in final_values.items():
        _write_csv(
            root
            / "final"
            / f"seed_{seed}"
            / "n78"
            / "deeponet_pod"
            / "leaderboard.csv",
            _leaderboard_row(validation=validation, quality=0.004, test_r2=0.997),
        )
        record_comparison(root / "final" / f"seed_{seed}/n78/deeponet_pod", 20.0 + seed - 411)

    for model_index, model in enumerate(("global_mlp", "fno", "deeponet_pod")):
        for seed in module.FINAL_SEEDS:
            row = _leaderboard_row(
                validation=0.4 - 0.1 * model_index,
                quality=0.05 - 0.02 * model_index,
                test_r2=0.90 + 0.04 * model_index,
            )
            row["model_id"] = model
            _write_csv(
                baseline
                / f"seed_{seed}"
                / "n78"
                / model
                / "leaderboard.csv",
                row,
            )
            record_comparison(baseline / f"seed_{seed}/n78" / model, 30.0 + model_index)

    module.summarize_final(root, baseline_root=baseline)

    manifest = list(
        csv.DictReader(
            (root / "validation_selected" / "best_by_model.csv").open(
                encoding="utf-8"
            )
        )
    )
    assert len(manifest) == 1
    assert manifest[0]["seed"] == "412"
    assert manifest[0]["candidate_id"] == "zscore_act_h64x3"
    assert manifest[0]["test_metrics_used_for_selection"] == "False"
    comparison = list(
        csv.DictReader(
            (root / "final" / "model_comparison.csv").open(encoding="utf-8")
        )
    )
    assert len(comparison) == 4
    assert comparison[-1]["model"] == "POD-DeepONet branch tuned v2"
    report = (root / "index.md").read_text(encoding="utf-8")
    assert "interpolation validation only" in report
    assert "Test metrics were not used" in report
