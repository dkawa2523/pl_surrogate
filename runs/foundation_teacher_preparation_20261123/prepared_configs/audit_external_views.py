"""Execute existing public audit for the four prepared reference requests."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from plasma_surrogate.core.config import read_config
from plasma_surrogate.data.case_structure_io import read_case_structure_npz

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "runs/foundation_teacher_preparation_20261123"
OUT = BASE / "prepared_external_views"
AUDITS = OUT / "public_audits"
RECORD = OUT / "public_audit_status.json"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def main():
    if AUDITS.exists() and any(AUDITS.iterdir()):
        raise FileExistsError(AUDITS)
    AUDITS.mkdir(parents=True, exist_ok=True)
    state = {"status": "running", "commands": [], "audit_run_count": 0,
             "environment": {key: os.environ.get(key) for key in
                             ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
             "scope": "public CSV/NPZ target loading and raw-array audit; no feature generation, transform fit or training",
             "active_domain_validity_from_public_audit": "unverified by design; independent teacher/domain audits are separate",
             "preprocess_executed": False, "training_executed": False}
    save_json(RECORD, state)
    preparation = load_json(OUT / "preparation_status.json")
    assert preparation["status"] == "ready"
    try:
        for name, cohort in preparation["cohorts"].items():
            for label, reference in cohort["configs"].items():
                config = Path(reference)
                cfg = read_config(config)
                run = Path(cfg["run_dir"])
                if (run / "preprocessing").exists() or (run / "checkpoints").exists():
                    raise ValueError(f"Expected an audit-only new run directory: {run}")
                log = AUDITS / f"{name}_{label}.txt"
                argv = [sys.executable, "-m", "plasma_surrogate", "audit", "--config", str(config)]
                result = {"cohort": name, "representation": label, "argv": argv,
                          "config": str(config), "log": str(log)}
                start = time.monotonic()
                with log.open("w", encoding="utf-8") as stream:
                    process = subprocess.Popen(argv, cwd=BASE, env=os.environ.copy(),
                                               stdout=stream, stderr=subprocess.STDOUT)
                    state["active"] = {"pid": process.pid, "cohort": name, "representation": label}
                    save_json(RECORD, state)
                    print(f"audit {name}/{label} pid={process.pid}", flush=True)
                    code = process.wait()
                result.update(exit_code=code, elapsed_seconds=time.monotonic() - start)
                state["commands"].append(result)
                state["audit_run_count"] += 1
                state.pop("active", None)
                save_json(RECORD, state)
                if code:
                    raise RuntimeError(f"Public audit failed: {name}/{label}; see {log}")
                report_path = run / "data_cleaning/report.json"
                report = load_json(report_path)
                expected = cohort["case_count"]
                assert report["status"] == "succeeded" and report["n_cases"] == expected
                assert report["required_outputs"] == ["ne", "ni", "Te", "phi"]
                assert report["target_coverage"]["scope"] == "raw_arrays"
                assert report["target_coverage"]["active_domain_validity"] == "unverified"
                fields = report["target_coverage"]["fields"]
                assert len(fields) == expected * 4
                with Path(cfg["dataset"]["index_csv"]).open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                assert {row["case_id"] for row in rows} == {row["case_id"] for row in fields}
                assert all(row["shape"] == [440, 600] and row["dtype"] == "float32"
                           and row["finite_count"] == 264000 and row["nonfinite_count"] == 0
                           and not row["errors"] for row in fields)
                assert not any(report["missing_counts"].values()) and not any(report["range_violations"].values())
                result.update(status="passed", case_count=expected, raw_target_arrays_checked=len(fields),
                              condition_count=len(cfg["dataset"]["cond_columns"]), report=str(report_path),
                              report_scope=report["target_coverage"]["scope"],
                              active_domain_validity=report["target_coverage"]["active_domain_validity"],
                              duplicate_input_keys=len(report["duplicate_case_keys"]))
                if label == "union_sdf_cm":
                    # The public audit inspects targets, not feature arrays.
                    # Use the existing input reader separately so that every
                    # referenced custom spatial NPZ is also actually decoded.
                    paths = {row["structure_npz"] for row in rows}
                    for path in paths:
                        read_case_structure_npz(path, shape=(440, 600), require_mask_plasma=False,
                                                required_grid_fields=("union_sdf",))
                    result["supplemental_spatial_npz_read"] = {
                        "scope": "required raw case input through existing case_structure_io, not preprocessing",
                        "case_references": expected, "unique_files_read": len(paths),
                        "field": "union_sdf", "shape": [440, 600], "units": "cm declared by prepared source view",
                        "all_numeric_finite_and_correct_shape": True,
                    }
                assert not (run / "preprocessing").exists() and not (run / "checkpoints").exists()
                save_json(RECORD, state)
        assert state["audit_run_count"] == 4
        state["status"] = "passed"
    except Exception as error:
        state.update(status="failed", error=repr(error))
        raise
    finally:
        save_json(RECORD, state)
    print(json.dumps({"status": state["status"], "audit_run_count": state["audit_run_count"], "record": str(RECORD)}))


if __name__ == "__main__":
    main()
