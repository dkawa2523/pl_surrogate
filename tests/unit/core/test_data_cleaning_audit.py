from __future__ import annotations

import json

import numpy as np
import pytest

from plasma_surrogate.core.data_cleaning_audit import run_data_audit


def test_run_data_audit_adds_duplicate_and_cond_ranges():
    cases = [
        {
            "case_id": "c0",
            "cond": {"c0": 0.1, "c1": 0.8},
            "axis": 0.0,
            "y": {"ne": [[0.0]], "Te": [[0.0]], "phi": [[0.0]]},
        },
        {
            "case_id": "c1",
            "cond": {"c0": 0.1, "c1": 0.8},
            "axis": 0.0,
            "y": {"ne": [[0.0]], "Te": [[0.0]], "phi": [[0.0]]},
        },
        {
            "case_id": "c2",
            "cond": {"c0": 1200.0, "c1": 0.2},
            "axis": 0.0,
            "y": {"ne": [[0.0]], "Te": [[0.0]], "phi": [[0.0]]},
        },
    ]
    audit = run_data_audit(cases=cases, cond_order=["c0", "c1"], axis_mode="steady")
    assert audit["n_cases"] == 3
    assert audit["status"] == "succeeded"
    assert "missing_counts" in audit
    assert "range_violations" in audit
    assert "axis_hist" in audit
    assert "duplicate_case_keys" in audit
    assert "cond_range_summary" in audit

    assert len(audit["duplicate_case_keys"]) == 1
    duplicate_payload = json.loads(audit["duplicate_case_keys"][0])
    assert duplicate_payload["axis"] == 0.0
    assert duplicate_payload["cond"]["c0"] == 0.1
    assert duplicate_payload["cond"]["c1"] == 0.8

    summary = audit["cond_range_summary"]
    assert summary["c0"]["min"] == 0.1
    assert summary["c0"]["max"] == 1200.0
    assert summary["c1"]["min"] == 0.2
    assert summary["c1"]["max"] == 0.8


def test_raw_teacher_audit_reports_nonfinite_without_assuming_domain():
    values = np.asarray([[np.nan, np.inf, -np.inf, 2.0]], dtype=np.float32)
    case = {"case_id": "c", "cond": {"power": 100}, "axis": 0.0, "y": {"T": values}}
    audit = run_data_audit([case], ["power"], "steady")
    assert audit["status"] == "needs_review"
    coverage = audit["target_coverage"]
    assert coverage["active_domain_validity"] == "unverified"
    row = coverage["fields"][0]
    assert row["shape"] == [1, 4] and row["dtype"] == "float32"
    assert (row["total_count"], row["finite_count"], row["nonfinite_count"]) == (4, 1, 3)
    assert row["nan_count"] == row["positive_infinity_count"] == row["negative_infinity_count"] == 1
    np.testing.assert_equal(values, case["y"]["T"])


@pytest.mark.parametrize("values", [np.asarray([1.0]), np.asarray([["x"]]), np.empty((0, 2))])
def test_raw_teacher_audit_rejects_unusable_representation(values):
    audit = run_data_audit([
        {"case_id": "c", "cond": {"power": 100}, "axis": 0.0, "y": {"T": values}},
    ], ["power"], "steady")
    assert audit["status"] == "invalid"
    assert audit["target_coverage"]["fields"][0]["errors"]
