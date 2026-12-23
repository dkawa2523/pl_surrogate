from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.icp_stage4.independent_coil_layout import (
    DIMENSION_CHANNELS,
    IndependentCoilLayout,
    regular_layout,
)
from plasma_surrogate.features.structure_feature_registry import (
    resolve_spatial_channels_for_feature_profile,
)


@pytest.fixture
def comsol_geometry_modules(monkeypatch):
    from experiments.icp_stage4.comsol_v43 import geometry_adapter

    # The runner is an executable experiment script with a local adapter import.
    monkeypatch.setitem(sys.modules, "geometry_adapter", geometry_adapter)
    path = Path(geometry_adapter.__file__).with_name("warmstart_runner.py")
    spec = importlib.util.spec_from_file_location("_test_v43_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return geometry_adapter, module


@pytest.fixture
def comsol_collection_module(monkeypatch, comsol_geometry_modules):
    geometry, runner = comsol_geometry_modules
    monkeypatch.setitem(sys.modules, "warmstart_runner", runner)
    path = Path(geometry.__file__).with_name("collect_and_validate.py")
    spec = importlib.util.spec_from_file_location("_test_v43_collect", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _close_coil_csv(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["active", "coil_index", "r_center", "z_center", "width", "height"])
        writer.writerows([(1, 1, 5.0, 17.0, 1.0, 1.0), (1, 2, 6.25, 17.0, 1.0, 1.0)])


def test_comsol_gap_setting_preserves_declared_geometry_and_old_default(tmp_path):
    from experiments.icp_stage4.comsol_v43.geometry_adapter import read_layout, validate_layout

    path = tmp_path / "close_coils.csv"
    _close_coil_csv(path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="adjacent coil gap"):
        read_layout(path)
    coils = read_layout(path, minimum_gap_fraction=0.2)
    assert [(c.r_center_cm, c.z_center_cm, c.width_cm, c.height_cm) for c in coils] == [
        (5.0, 17.0, 1.0, 1.0), (6.25, 17.0, 1.0, 1.0),
    ]
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="adjacent coil gap"):
        validate_layout(coils)
    # The same exact layout is accepted at its declared 0.2 policy, never moved.
    validate_layout(coils, minimum_gap_fraction=0.2)


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), True])
def test_comsol_gap_setting_rejects_invalid_values_before_model_access(tmp_path, comsol_geometry_modules, value):
    geometry, runner_module = comsol_geometry_modules
    with pytest.raises(ValueError, match="minimum_gap_fraction.*finite non-negative"):
        geometry.validate_layout((), minimum_gap_fraction=value)
    with pytest.raises(ValueError, match="minimum_gap_fraction.*finite non-negative"):
        runner_module.V43Runner(
            model_path=tmp_path / "missing.mph", design_root=tmp_path, output_root=tmp_path,
            cores=1, overwrite=False, branch_audit=False, allow_experimental_warm=False,
            minimum_gap_fraction=value,
        )


def test_comsol_layout_rejects_nonfinite_dimensions():
    from experiments.icp_stage4.comsol_v43.geometry_adapter import CoilRectangle, validate_layout

    coils = (CoilRectangle(1, 5.0, 17.0, float("nan"), 1.0), CoilRectangle(2, 10.0, 17.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="must be finite"):
        validate_layout(coils)


@pytest.mark.parametrize("failed_solves", [1, 2], ids=["fresh-retry", "failed-case-recovery"])
def test_comsol_runner_keeps_gap_policy_through_retry_and_recovery(
    tmp_path, monkeypatch, comsol_geometry_modules, failed_solves,
):
    _, module = comsol_geometry_modules
    model_path = tmp_path / "base.mph"
    model_path.write_bytes(b"test model identity only; no COMSOL server")
    _close_coil_csv(tmp_path / "design/layouts/layout__coil_layout.csv")
    output = tmp_path / "output"
    output.mkdir()
    runner = module.V43Runner(
        model_path=model_path, design_root=tmp_path / "design", output_root=output,
        cores=1, overwrite=False, branch_audit=False, allow_experimental_warm=False,
        minimum_gap_fraction=0.2,
        record_solver_status=True,
    )
    class Model:
        def save(self, path):
            Path(path).write_bytes(b"observed state")
    monkeypatch.setattr(runner, "_load", lambda path: Model())
    monkeypatch.setattr(runner, "_remove", lambda model: None)
    policies = []
    def configure(model, coils, *, minimum_gap_fraction):
        policies.append(minimum_gap_fraction)
        assert coils[1].r_center_cm == 6.25
        return {"geometry_domains": [1, 2], "physics_domains": [1, 2]}
    monkeypatch.setattr(module, "configure_geometry", configure)
    solves = []
    def solve(model, **kwargs):
        solves.append(kwargs)
        if len(solves) <= failed_solves:
            raise RuntimeError("controlled solver failure")
        return 0.0
    monkeypatch.setattr(runner, "_solve", solve)
    events = []
    monkeypatch.setattr(runner, "_record_solver_status", lambda *args: events.append("status"))
    def export(*args):
        events.append("export")
        return {"passed": True}
    monkeypatch.setattr(module, "_export_case", export)
    runner._run_layout([{
        "case_id": "case", "layout_id": "layout", "anchor_layout_id": "layout",
        "operation_id": "center", "operation_order": "0", "pp": "1000", "pp0": ".02",
    }])
    assert policies == [0.2] * (2 if failed_solves == 1 else 3)
    assert runner.conditions["case"]["status"] == ("success" if failed_solves == 1 else "failed")
    assert events == (["status", "export"] if failed_solves == 1 else [])


def test_comsol_continuation_uses_declared_gap_policy(tmp_path, monkeypatch, comsol_geometry_modules):
    geometry, module = comsol_geometry_modules
    model_path = tmp_path / "base.mph"
    model_path.write_bytes(b"test model identity only")
    runner = module.V43Runner(
        model_path=model_path, design_root=tmp_path, output_root=tmp_path / "output",
        cores=1, overwrite=False, branch_audit=False, allow_experimental_warm=True,
        minimum_gap_fraction=0.2,
    )
    class Model:
        def save(self, path):
            Path(path).write_bytes(b"continuation state")
    monkeypatch.setattr(runner, "_load", lambda path: Model())
    monkeypatch.setattr(runner, "_solve", lambda *args, **kwargs: 1.0)
    policies = []
    def configure(model, coils, *, minimum_gap_fraction):
        geometry.validate_layout(coils, minimum_gap_fraction=minimum_gap_fraction)
        policies.append(minimum_gap_fraction)
    monkeypatch.setattr(module, "configure_geometry", configure)
    coils = (geometry.CoilRectangle(1, 5.0, 17.0, 1.0, 1.0), geometry.CoilRectangle(2, 6.25, 17.0, 1.0, 1.0))
    _, fractions, seconds = runner._continuation(
        anchor_model_path=model_path, source_coils=coils, target_coils=coils, pp=1000.0, pp0=.02,
    )
    assert fractions == [.25, .5, .75, 1.0] and seconds == 4.0
    assert policies == [0.2] * 4


@pytest.mark.parametrize("args,expected,record", [
    ([], 0.5, False), (["--minimum-gap-fraction", "0.2"], 0.2, False),
    (["--record-solver-status"], 0.5, True),
])
def test_comsol_cli_passes_gap_setting(monkeypatch, comsol_geometry_modules, args, expected, record):
    _, module = comsol_geometry_modules
    received = {}
    class Runner:
        def __init__(self, **kwargs):
            received.update(kwargs)
        def run(self, *args, **kwargs):
            pass
    monkeypatch.setattr(module, "V43Runner", Runner)
    monkeypatch.setattr(module, "_read_csv", lambda path: [])
    monkeypatch.setattr(sys, "argv", [module.__file__, *args])
    assert module.main() == 0
    assert received["minimum_gap_fraction"] == expected
    assert received["record_solver_status"] is record


@pytest.mark.parametrize("second_status,max_cases,expected", [
    ("success", 0, 0), ("failed", 0, 2), ("failed", 1, 0),
])
def test_comsol_cli_reports_requested_case_failures(
    monkeypatch, comsol_geometry_modules, second_status, max_cases, expected,
):
    _, module = comsol_geometry_modules
    class Runner:
        def __init__(self, **kwargs):
            self.conditions = {"first": {"status": "success"}, "second": {"status": second_status}}
        def run(self, *args, **kwargs):
            pass
    monkeypatch.setattr(module, "V43Runner", Runner)
    monkeypatch.setattr(module, "_read_csv", lambda path: [{"case_id": "first"}, {"case_id": "second"}])
    monkeypatch.setattr(sys, "argv", [module.__file__, "--max-cases", str(max_cases)])
    assert module.main() == expected


def test_comsol_recording_logs_runtime_version_and_absolute_progress_path(tmp_path, monkeypatch, comsol_geometry_modules):
    _, module = comsol_geometry_modules
    model_path = tmp_path / "base.mph"
    model_path.write_bytes(b"test model")
    for name in ("cases.csv", "design_manifest.csv"):
        (tmp_path / name).write_text("case_id\n", encoding="utf-8")
    progress = []
    client = SimpleNamespace(
        java=SimpleNamespace(getComsolVersion=lambda: "COMSOL runtime test", showProgress=progress.append),
        load=lambda path: SimpleNamespace(version=lambda: "saved model test"),
        remove=lambda model: None, clear=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "mph", SimpleNamespace(start=lambda **kwargs: client))
    runner = module.V43Runner(
        model_path=model_path, design_root=tmp_path, output_root=tmp_path / "out",
        cores=1, overwrite=False, branch_audit=False, allow_experimental_warm=False,
        record_solver_status=True,
    )
    runner.run([])
    saved = json.loads((tmp_path / "out/model_contract.json").read_text())
    assert saved["record_solver_status"] is True
    assert saved["comsol_runtime_version"] == "COMSOL runtime test"
    assert saved["comsol_version"] == "saved model test"
    assert progress == [str((tmp_path / "out/logs/progress.log").resolve())]
    assert saved["progress_log"] == progress[0]


@pytest.mark.parametrize("error,empty,warning", [
    (None, False, None), (None, False, "Retain this solver warning"),
    ("Solver error", False, None), (None, True, None),
])
def test_comsol_solver_status_preserves_messages_and_rejects_empty_or_error(
    tmp_path, comsol_geometry_modules, error, empty, warning,
):
    _, module = comsol_geometry_modules
    model_path = tmp_path / "base.mph"
    model_path.write_bytes(b"test model")
    runner = module.V43Runner(
        model_path=model_path, design_root=tmp_path, output_root=tmp_path,
        cores=1, overwrite=False, branch_audit=False, allow_experimental_warm=False,
        record_solver_status=True,
    )
    fully = SimpleNamespace(getString=lambda key: {"maxiter": "500", "initstep": "1e-4"}[key])
    stationary = SimpleNamespace(getString=lambda key: "1e-4", feature=lambda tag: fully)
    step = SimpleNamespace(getString=lambda key: {
        "freq": "13.56[MHz]", "stol": "1e-4", "useinitsol": "off",
        "initmethod": "init", "initsol": "current",
    }[key])
    study = SimpleNamespace(feature=lambda tag: step if tag == "fstat" else SimpleNamespace(isActive=lambda: False))
    solver = SimpleNamespace(
        hasProblems=lambda: bool(error or warning), isEmpty=lambda: empty,
        getErrorMessage=lambda: error, getWarningMessage=lambda: warning, getInformationMessage=lambda: None,
        study=lambda: "std2", feature=lambda tag: stationary,
    )
    model = SimpleNamespace(
        java=SimpleNamespace(sol=lambda tag: solver, study=lambda tag: study),
        parameters=lambda: {"pp": "1000", "Psp": "pp[W]"},
        parameter=lambda name, evaluate: 1000.0 if name in {"pp", "Psp"} else 1.0,
    )
    if error or empty:
        with pytest.raises(RuntimeError, match="solution is empty or reports an error"):
            runner._record_solver_status(model, "case")
    else:
        runner._record_solver_status(model, "case")
    saved = json.loads((tmp_path / "logs/solver_status/case.json").read_text())
    assert saved["error_message"] == error
    assert saved["warning_message"] == warning
    assert saved["information_message"] is None
    assert saved["is_empty"] == empty
    assert saved["has_problems"] == bool(error or warning)
    assert saved["parameter_values_si"]["Psp"] == 1000.0
    assert saved["study"]["optimization_active"] is False
    assert saved["stationary_solver"]["fully_coupled_max_iterations"] == "500"
    def unavailable():
        raise RuntimeError("status retrieval failed")
    solver.getErrorMessage = unavailable
    with pytest.raises(RuntimeError, match="status retrieval failed"):
        runner._record_solver_status(model, "unavailable")
    assert not (tmp_path / "logs/solver_status/unavailable.json").exists()


def test_comsol_collection_uses_gap_policy_in_geometry_and_mask(tmp_path, monkeypatch, comsol_collection_module):
    module = comsol_collection_module
    design, output = tmp_path / "design", tmp_path / "output"
    layout = design / "layouts/layout__coil_layout.csv"
    _close_coil_csv(layout)
    case = {"case_id": "case", "layout_id": "layout", "design_family_id": "family", "split": "train",
            "stage": "G1", "operation_id": "center", "coil_layout_csv": "layouts/layout__coil_layout.csv"}
    for name in ("cases.csv", "design_manifest.csv"):
        with (design / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(case))
            writer.writeheader()
            writer.writerow(case)
    output.mkdir()
    with (output / "conditions.csv").open("w", newline="", encoding="utf-8") as handle:
        row = {"case_id": "case", "status": "success", "geometry_domains": "[1,2]",
               "initial_mode": "cold", "solve_elapsed_s": "1.0"}
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    for key, relative in module._paths(output, "case").items():
        if "domain_masks" in key or "coil_layout" in key:
            continue
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"unit fixture; not a COMSOL teacher")
    monkeypatch.setattr(module, "EXPECTED_ROWS", 4)
    monkeypatch.setattr(module, "_row_count", lambda path: 4)
    monkeypatch.setattr(module, "verify_exported_corners", lambda *args: {"passed": True})
    r, z = np.asarray([5, 6.25, 5, 6.25]), np.asarray([17, 17, 18, 18])
    monkeypatch.setattr(module, "_load_density", lambda path: (r, z, np.asarray([1., 2., 3., 4.])))
    monkeypatch.setattr(module, "_load_coordinates", lambda path: (r, z))
    monkeypatch.setattr(module, "_valid_magnetic", lambda path: np.ones(4, dtype=bool))
    read_layout, policies = module.read_layout, []
    def read(path, *, minimum_gap_fraction):
        policies.append(minimum_gap_fraction)
        return read_layout(path, minimum_gap_fraction=minimum_gap_fraction)
    monkeypatch.setattr(module, "read_layout", read)
    with pytest.raises(ValueError, match="adjacent coil gap"):
        module.collect(design_root=design, output_root=output, cases_file=design / "cases.csv")
    assert policies == [0.5]
    policies.clear()
    summary = module.collect(
        design_root=design, output_root=output, cases_file=design / "cases.csv", minimum_gap_fraction=0.2,
    )
    assert summary["accepted_case_count"] == 1 and summary["minimum_gap_fraction"] == 0.2
    assert policies == [0.2, 0.2]
    mask = np.loadtxt(output / "masks/case__domain_masks.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(mask[:, 4], [1, 1, 0, 0])


@pytest.mark.parametrize("args,expected", [([], 0.5), (["--minimum-gap-fraction", "0.2"], 0.2)])
def test_comsol_collection_cli_passes_gap_setting(monkeypatch, comsol_collection_module, args, expected):
    module = comsol_collection_module
    received = {}
    def collect(**kwargs):
        received.update(kwargs)
        return {"critical_failure_count": 0}
    monkeypatch.setattr(module, "collect", collect)
    monkeypatch.setattr(sys, "argv", [module.__file__, *args])
    assert module.main() == 0
    assert received["minimum_gap_fraction"] == expected


def test_layout_emits_fixed_six_slot_contract_and_complete_vector() -> None:
    layout = IndependentCoilLayout((5.0, 10.0, 18.0), width=1.0, z_center=18.0)

    rows = layout.rows(case_id="layout_1")
    vector = layout.dimension_vector()

    assert len(rows) == 6
    assert [row["active"] for row in rows] == [1, 1, 1, 0, 0, 0]
    assert rows[0]["r_min"] == pytest.approx(4.5)
    assert vector.shape == (len(DIMENSION_CHANNELS),)
    np.testing.assert_array_equal(vector[:6], [1, 1, 1, 0, 0, 0])
    np.testing.assert_allclose(vector[6:12], [5, 10, 18, 0, 0, 0])


def test_union_sdf_is_negative_inside_and_permutation_invariant() -> None:
    r = np.linspace(0.0, 20.0, 81)
    z = np.linspace(14.0, 22.0, 33)
    layout = IndependentCoilLayout((5.0, 12.0), width=1.0, z_center=18.0)

    sdf = layout.union_sdf(r, z)
    reverse_minimum = np.minimum(
        IndependentCoilLayout((5.0, 12.0), width=1.0, z_center=18.0).union_sdf(r, z),
        IndependentCoilLayout((5.0, 12.0), width=1.0, z_center=18.0).union_sdf(r, z),
    )

    assert sdf[np.argmin(abs(z - 18.0)), np.argmin(abs(r - 5.0))] < 0.0
    assert sdf[np.argmin(abs(z - 14.0)), np.argmin(abs(r - 9.0))] > 0.0
    np.testing.assert_allclose(sdf, reverse_minimum)


def test_regular_anchor_centres_match_legacy_endpoints() -> None:
    layout = regular_layout(
        coil_count=3,
        r_min=9.77495,
        r_max=24.84645,
        width=1.0145,
        z_center=18.78985,
    )
    np.testing.assert_allclose(layout.r_centers, [9.77495, 17.3107, 24.84645])


@pytest.mark.parametrize(
    "centres, message",
    [
        ((5.0,), "coil count"),
        ((5.0, 5.0), "strictly increasing"),
        ((5.0, 6.0), "minimum edge gap"),
    ],
)
def test_layout_rejects_invalid_independent_positions(
    centres: tuple[float, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        IndependentCoilLayout(centres, width=1.0, z_center=18.0)


def test_union_sdf_profile_adds_only_one_case_varying_shape_channel() -> None:
    assert resolve_spatial_channels_for_feature_profile("icp_coil_union_sdf_v1") == (
        "x",
        "y",
        "mask_plasma",
        "distance_signed",
        "distance_any",
        "part_sdf_union",
    )
