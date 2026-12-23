from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/build_icp_axisymmetric_bohm_formal_multiseed_conference_v1.py"


def _module():
    spec = importlib.util.spec_from_file_location("build_formal_multiseed_conference_v1", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def build_module():
    pytest.importorskip("torch")
    return _module()


def _write_trials(path: Path, deviations: list[tuple[float, bool, int]]) -> None:
    path.parent.mkdir(parents=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("bohm_max_deviation", "density_feasible", "nncoil"),
        )
        writer.writeheader()
        for deviation, feasible, count in deviations:
            writer.writerow(
                {
                    "bohm_max_deviation": deviation,
                    "density_feasible": feasible,
                    "nncoil": count,
                }
            )


def test_row_sizes_uses_per_coil_values_with_common_fallback(build_module) -> None:
    row = {
        "llcoil": "1.25",
        "coil_size_01": "0.50",
        "coil_size_02": "",
        "coil_size_03": 0.75,
    }

    assert build_module._row_sizes(row, 4) == [0.5, 1.25, 0.75, 1.25]


def test_spread_indices_keeps_mandatory_points_and_endpoints(build_module) -> None:
    selected = build_module._spread_indices(total=11, mandatory={3, 7}, count=6)

    assert len(selected) == 6
    assert selected == sorted(set(selected))
    assert {0, 3, 7, 10}.issubset(selected)


def test_spread_indices_rejects_insufficient_capacity(build_module) -> None:
    with pytest.raises(ValueError, match="mandatory CMA frames exceed requested capacity"):
        build_module._spread_indices(total=8, mandatory={1, 2, 3}, count=4)


def test_stream_select_preserves_multisource_provenance_and_transitions(
    build_module, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    aggregate_root = tmp_path / "aggregate"
    first_root = tmp_path / "seed_11" / "dimension"
    second_root = tmp_path / "seed_22" / "dimension"
    _write_trials(
        first_root / "cma_trials.csv",
        [(0.90, True, 2), (0.85, False, 2), (0.70, True, 2), (0.80, True, 3), (0.75, True, 3)],
    )
    _write_trials(
        second_root / "cma_trials.csv",
        [(0.60, True, 2), (0.62, True, 2), (0.65, True, 3), (0.40, True, 2), (0.50, True, 2)],
    )

    source_kwargs = {
        "representation": "dimension",
        "model_run": tmp_path / "model",
        "density_threshold": 1.0e17,
        "wafer_layers": 10,
        "radial_bins": 200,
        "radial_binning": "uniform_radius",
        "objective_radial_range": (0.0, 20.0),
    }
    first = build_module.SourceRun(seed=11, directory=first_root, cma_evaluations=5, **source_kwargs)
    second = build_module.SourceRun(seed=22, directory=second_root, cma_evaluations=5, **source_kwargs)
    bundle = build_module.AggregateBundle(
        representation="dimension",
        root=aggregate_root,
        summary={
            "best": {
                "source_seed": 22,
                "source_dir": str(second_root),
                "nncoil": 3,
                "cma_deviation_before_polish": 0.65,
            }
        },
        sources=(first, second),
    )

    def fail_if_materialized(*args, **kwargs):
        raise AssertionError("_stream_select must stream cma_trials.csv instead of materializing it")

    monkeypatch.setattr(build_module, "_read_csv", fail_if_materialized)
    selection = build_module._stream_select(bundle, cma_frames=8)

    assert selection.total_evaluations == 10
    assert len(selection.rows) == 8
    assert len(selection.display_x) == 8
    assert len(set(selection.display_x.tolist())) == 8
    assert selection.transition_indices == (1, 3, 6, 9)
    assert [
        (boundary["seed"], boundary["global_start"], boundary["global_stop"])
        for boundary in selection.source_boundaries
    ] == [(11, 1, 5), (22, 6, 10)]
    assert selection.polish_seed_index == 8
    assert selection.polish_seed_error == pytest.approx(0.0)

    rows_by_evaluation = {int(row["formal_global_evaluation"]): row for row in selection.rows}
    polish = rows_by_evaluation[8]
    assert polish["formal_source_seed"] == 22
    assert polish["formal_source_evaluation"] == 3
    assert "aggregate_polish_seed" in polish["formal_selection_reasons"]
    for evaluation in selection.transition_indices:
        assert "running_best_transition" in rows_by_evaluation[evaluation]["formal_selection_reasons"]

    running_by_evaluation = dict(zip(selection.display_x.tolist(), selection.running_best.tolist(), strict=True))
    assert running_by_evaluation[1] == pytest.approx(0.90)
    assert running_by_evaluation[3] == pytest.approx(0.70)
    assert running_by_evaluation[6] == pytest.approx(0.60)
    assert running_by_evaluation[9] == pytest.approx(0.40)
    assert np.all(np.diff(selection.display_x) > 0)
