#!/usr/bin/env python
"""Recover failed v43 cases from their same-geometry converged center solution."""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any

from geometry_adapter import read_layout
from warmstart_runner import (
    CONDITION_FIELDS,
    DEFAULT_DESIGN_ROOT,
    DEFAULT_OUTPUT_ROOT,
    _export_case,
    _now,
    _read_csv,
    _write_csv_atomic,
)


def _direct_solver_warm(model: Any, *, pp: float, pp0: float) -> float:
    solutions = model.java.sol()
    if "v43seed" in [str(value) for value in solutions.tags()]:
        solutions.remove("v43seed")
    seed = solutions.create("v43seed")
    seed.study("std2")
    model.java.sol("sol2").copySolution("v43seed")
    variables = model.java.sol("sol2").feature("v1")
    variables.set("initmethod", "sol")
    variables.set("initsol", "v43seed")
    variables.set("solnum", "last")
    variables.set("notsolmethod", "sol")
    variables.set("notsol", "v43seed")
    variables.set("notsolnum", "last")
    model.parameter("pp", f"{pp:.12g}")
    model.parameter("pp0", f"{pp0:.12g}")
    started = time.perf_counter()
    model.java.sol("sol2").runAll()
    return time.perf_counter() - started


def recover(*, design_root: Path, output_root: Path, cores: int) -> dict[str, Any]:
    design_root = design_root.resolve()
    output_root = output_root.resolve()
    conditions_path = output_root / "conditions.csv"
    conditions = _read_csv(conditions_path)
    condition_by_id = {row["case_id"]: row for row in conditions}
    cases = {row["case_id"]: row for row in _read_csv(design_root / "cases.csv")}
    failed_ids = [case_id for case_id, row in condition_by_id.items() if row.get("status") == "failed"]
    if not failed_ids:
        return {"failed_input_count": 0, "recovered_count": 0, "still_failed": []}
    import mph

    client = mph.start(cores=int(cores))
    recovered: list[str] = []
    still_failed: list[str] = []
    try:
        for case_id in failed_ids:
            case = cases[case_id]
            layout_id = case["layout_id"]
            center_model = output_root / "models" / "anchors" / f"{layout_id}__center.mph"
            if not center_model.is_file():
                still_failed.append(case_id)
                continue
            coils = read_layout(design_root / case["coil_layout_csv"])
            model = client.load(str(center_model))
            started = time.perf_counter()
            try:
                geometry_domains = [int(value) for value in model.java.selection("geom1_r7_dom").entities()]
                physics_domains = [
                    int(value)
                    for value in model.java.component("comp1").physics("mf").feature("coil1").selection().entities()
                ]
                if len(geometry_domains) != len(coils) or sorted(geometry_domains) != sorted(physics_domains):
                    raise RuntimeError("saved center model selection does not match target layout")
                solve_elapsed = _direct_solver_warm(
                    model, pp=float(case["pp"]), pp0=float(case["pp0"])
                )
                corner_qa = _export_case(model, output_root, case_id, coils)
                recovered_model = output_root / "models" / "recovered" / f"{case_id}.mph"
                recovered_model.parent.mkdir(parents=True, exist_ok=True)
                model.save(str(recovered_model))
                previous = condition_by_id[case_id]
                condition_by_id[case_id] = {
                    **previous,
                    "status": "success",
                    "attempt": int(float(previous.get("attempt", 0) or 0)) + 1,
                    "initial_mode": "direct_sol2_same_geometry_continuation",
                    "seed_case_id": f"{layout_id}__center",
                    "continuation_lambdas": "[]",
                    "started_utc": _now(),
                    "finished_utc": _now(),
                    "solve_elapsed_s": f"{solve_elapsed:.6f}",
                    "elapsed_s": f"{time.perf_counter() - started:.6f}",
                    "coil_count": len(coils),
                    "geometry_domains": json.dumps(geometry_domains),
                    "physics_domains": json.dumps(physics_domains),
                    "geometry_corner_qa": json.dumps(corner_qa, sort_keys=True),
                    "error_type": "",
                    "error_message": "",
                    "traceback_path": "",
                }
                recovered.append(case_id)
                print(f"recovered case={case_id} solve={solve_elapsed:.1f}s", flush=True)
            except Exception as exc:
                still_failed.append(case_id)
                error_path = output_root / "logs" / "errors" / f"{case_id}.recovery.traceback.txt"
                error_path.parent.mkdir(parents=True, exist_ok=True)
                error_path.write_text(traceback.format_exc(), encoding="utf-8")
                previous = condition_by_id[case_id]
                condition_by_id[case_id] = {
                    **previous,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "traceback_path": str(error_path.relative_to(output_root)).replace("\\", "/"),
                }
            finally:
                client.remove(model)
            _write_csv_atomic(conditions_path, list(condition_by_id.values()), CONDITION_FIELDS)
    finally:
        try:
            client.clear()
        except Exception:
            pass
        try:
            import mph.session

            if getattr(client, "port", None):
                client.disconnect()
            server = getattr(mph.session, "server", None)
            if server is not None and server.running():
                server.stop()
        except Exception:
            pass
    lineage_fields = [
        "case_id",
        "initial_mode",
        "seed_case_id",
        "continuation_lambdas",
        "status",
        "finished_utc",
    ]
    _write_csv_atomic(output_root / "solution_lineage.csv", list(condition_by_id.values()), lineage_fields)
    return {
        "failed_input_count": len(failed_ids),
        "recovered_count": len(recovered),
        "recovered_case_ids": recovered,
        "still_failed": still_failed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design-root", type=Path, default=DEFAULT_DESIGN_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--cores", type=int, default=2)
    args = parser.parse_args()
    summary = recover(design_root=args.design_root, output_root=args.output_root, cores=int(args.cores))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not summary["still_failed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

