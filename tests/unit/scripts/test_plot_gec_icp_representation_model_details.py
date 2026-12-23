from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "experiments" / "conference" / "scripts" / "plot_gec_icp_representation_model_details.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("plot_gec_icp_representation_model_details", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PLOT = _load_script()


def _run(tmp_path: Path, key: str, values: list[tuple[str, float]]):
    root = tmp_path / key
    metrics = root / "models" / "unet" / "eval_protocol" / "structure_holdout" / "eval"
    metrics.mkdir(parents=True)
    lines = ["case_id,var,physical_rel_l2"]
    lines.extend(f"{case_id},ne,{value}" for case_id, value in values)
    (metrics / "spatial_distribution_by_case.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return PLOT.RepresentationRun(
        key=key,
        display_name=key,
        run_root=root,
        color="#000000",
        structure_input=key,
    )


def test_common_case_is_median_of_pooled_physical_relative_l2(tmp_path: Path) -> None:
    dimension = _run(tmp_path, "dimension", [("a", 0.10), ("b", 0.20), ("c", 0.40)])
    sdf = _run(tmp_path, "sdf", [("a", 0.20), ("b", 0.30), ("c", 0.50), ("sdf_only", 0.01)])

    case_id, selection = PLOT._select_common_case((dimension, sdf))

    assert case_id == "b"
    assert selection["common_case_count"] == 3
    assert selection["rank_zero_based"] == 1
    assert selection["mean_physical_rel_l2"] == pytest.approx(0.25)
    assert selection["per_representation_physical_rel_l2"] == {"dimension": 0.20, "sdf": 0.30}


def test_signed_error_is_peak_normalized_and_plasma_metrics_are_masked() -> None:
    truth = np.asarray([[2.0, 4.0], [100.0, 100.0]])
    prediction = np.asarray([[3.0, 2.0], [-999.0, 999.0]])
    mask = np.asarray([[True, True], [False, False]])

    error = PLOT._signed_percent_error(truth, prediction, mask)

    np.testing.assert_allclose(error[mask], [25.0, -50.0])
    expected_relative_rmse = np.sqrt((1.0**2 + (-2.0) ** 2) / 2.0) / np.sqrt((2.0**2 + 4.0**2) / 2.0)
    assert PLOT._relative_rmse(truth, prediction, mask) == pytest.approx(expected_relative_rmse)
    assert PLOT._r2(truth, prediction, mask) == pytest.approx(-1.5)


def test_axis_edges_expand_cell_centers_by_half_a_spacing() -> None:
    assert PLOT._axis_edges(np.asarray([0.025, 0.075, 0.125])) == pytest.approx((0.0, 0.15))
