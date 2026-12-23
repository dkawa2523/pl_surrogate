#!/usr/bin/env python
"""Run ICP v43 COMSOL cases with explicit geometry and recorded solution lineage.

This module is intentionally isolated from the original COMSOL dataset package
and from the surrogate-training source tree.  It is resumable at case grain.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from geometry_adapter import (
    CoilRectangle, configure_geometry, read_layout, validate_minimum_gap_fraction, verify_exported_corners,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = Path(r"C:\Users\user\Desktop\COMSOL\python_code_ICP\comsol_dataset\icp_coil_optimization.mph")
DEFAULT_DESIGN_ROOT = ROOT / "data/designs/icp_v43_structure_600"
DEFAULT_OUTPUT_ROOT = ROOT / "data/outputs_icp_v43_structure_600"

EXPORTS: dict[str, tuple[str, str, int]] = {
    "ar_fraction": ("data1", "ar_fraction", 3),
    "electron_density": ("data2", "electron_density", 3),
    "ion_density": ("data3", "ion_density", 3),
    "electron_temperature": ("data4", "electron_temperature", 3),
    "electric_potential": ("data5", "electric_potential", 3),
    "vector_potential": ("data7", "vector_potential", 5),
    "electric_field": ("data8", "electric_field", 5),
    "magnetic_field": ("data9", "magnetic_field", 5),
    "electron_current": ("data10", "electron_current", 5),
    "ion_current": ("data11", "ion_current", 5),
}

CONDITION_FIELDS = [
    "case_id",
    "layout_id",
    "design_family_id",
    "split",
    "stage",
    "operation_id",
    "pp",
    "pp0",
    "status",
    "attempt",
    "initial_mode",
    "seed_case_id",
    "continuation_lambdas",
    "started_utc",
    "finished_utc",
    "solve_elapsed_s",
    "elapsed_s",
    "coil_count",
    "geometry_domains",
    "physics_domains",
    "geometry_corner_qa",
    "model_sha256",
    "error_type",
    "error_message",
    "traceback_path",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"no rows in {path}")
    return rows


def _write_csv_atomic(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _field_row_count(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip() and not line.startswith("%"):
                count += 1
    return count


def _field_path(output_root: Path, case_id: str, stem: str) -> Path:
    return output_root / "fields" / f"{case_id}__{stem}.csv"


def _case_complete(output_root: Path, case_id: str) -> bool:
    geometry = output_root / "structure" / "geometry" / f"{case_id}.mphtxt"
    if not geometry.is_file() or geometry.stat().st_size < 1000:
        return False
    for _, stem, _ in EXPORTS.values():
        path = _field_path(output_root, case_id, stem)
        if not path.is_file() or path.stat().st_size < 1000:
            return False
    return True


def _set_initial_mode(model: Any, mode: str) -> None:
    step = model.java.study("std2").feature("fstat")
    if mode == "cold":
        step.set("useinitsol", "off")
        step.set("initmethod", "init")
        try:
            model.java.sol("sol2").feature("v1").set("initsol", "zero")
        except Exception:
            pass
        return
    if mode != "warm_current":
        raise ValueError(f"unknown initial mode: {mode}")
    step.set("useinitsol", "on")
    step.set("initmethod", "sol")
    step.set("initsol", "current")
    step.set("initsoluse", "current")
    step.set("initsolusesolnum", "1")


def _run_export(model: Any, node: str, path: Path, *, min_cols: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    export = model.java.result().export(node)
    export.set("filename", str(path))
    export.run()
    if not path.is_file() or path.stat().st_size < 1000:
        raise RuntimeError(f"missing or too-small export: {path}")
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        first = next((line for line in handle if line.strip() and not line.startswith("%")), "")
    if len(first.rstrip("\n").split(",")) < min_cols:
        raise RuntimeError(f"export column count below {min_cols}: {path}")


def _export_case(model: Any, output_root: Path, case_id: str, coils: tuple[CoilRectangle, ...]) -> dict[str, Any]:
    geometry = output_root / "structure" / "geometry" / f"{case_id}.mphtxt"
    geometry.parent.mkdir(parents=True, exist_ok=True)
    model.java.component("comp1").geom("geom1").exportFinal(str(geometry))
    corner_qa = verify_exported_corners(geometry, coils)
    if not corner_qa["passed"]:
        raise RuntimeError(f"exported geometry does not contain expected coil corners: {corner_qa['missing_corners']}")
    for _, (node, stem, min_cols) in EXPORTS.items():
        _run_export(model, node, _field_path(output_root, case_id, stem), min_cols=min_cols)
    return corner_qa


def _export_branch_audit(model: Any, output_root: Path, case_id: str, suffix: str) -> None:
    for key in ("electron_density", "ion_density", "electron_temperature"):
        node, stem, min_cols = EXPORTS[key]
        path = output_root / "audit" / suffix / f"{case_id}__{stem}.csv"
        _run_export(model, node, path, min_cols=min_cols)


def _interpolate_coils(
    source: tuple[CoilRectangle, ...], target: tuple[CoilRectangle, ...], fraction: float
) -> tuple[CoilRectangle, ...]:
    if len(source) != len(target):
        raise ValueError("geometry continuation requires equal coil counts")
    return tuple(
        CoilRectangle(
            index=a.index,
            r_center_cm=(1.0 - fraction) * a.r_center_cm + fraction * b.r_center_cm,
            z_center_cm=(1.0 - fraction) * a.z_center_cm + fraction * b.z_center_cm,
            width_cm=(1.0 - fraction) * a.width_cm + fraction * b.width_cm,
            height_cm=(1.0 - fraction) * a.height_cm + fraction * b.height_cm,
        )
        for a, b in zip(source, target, strict=True)
    )


class V43Runner:
    def __init__(
        self,
        *,
        model_path: Path,
        design_root: Path,
        output_root: Path,
        cores: int,
        overwrite: bool,
        branch_audit: bool,
        allow_experimental_warm: bool,
        minimum_gap_fraction: float = 0.5,
        record_solver_status: bool = False,
    ) -> None:
        self.model_path = model_path.resolve()
        self.design_root = design_root.resolve()
        self.output_root = output_root.resolve()
        self.cores = int(cores)
        self.overwrite = bool(overwrite)
        self.branch_audit = bool(branch_audit)
        self.allow_experimental_warm = bool(allow_experimental_warm)
        self.minimum_gap_fraction = validate_minimum_gap_fraction(minimum_gap_fraction)
        self.record_solver_status = bool(record_solver_status)
        self.model_sha = _sha256(self.model_path)
        self.conditions_path = self.output_root / "conditions.csv"
        self.lineage_path = self.output_root / "solution_lineage.csv"
        self.conditions: dict[str, dict[str, Any]] = {}
        if self.conditions_path.is_file():
            self.conditions = {row["case_id"]: row for row in _read_csv(self.conditions_path)}
        self.client: Any = None

    def _flush(self) -> None:
        ordered = list(self.conditions.values())
        _write_csv_atomic(self.conditions_path, ordered, CONDITION_FIELDS)
        lineage_fields = [
            "case_id",
            "initial_mode",
            "seed_case_id",
            "continuation_lambdas",
            "status",
            "finished_utc",
        ]
        _write_csv_atomic(self.lineage_path, ordered, lineage_fields)

    def _load(self, path: Path) -> Any:
        return self.client.load(str(path))

    def _remove(self, model: Any) -> None:
        try:
            self.client.remove(model)
        except Exception:
            self.client.clear()

    def _anchor_model_path(self, layout_id: str) -> Path:
        return self.output_root / "models" / "anchors" / f"{layout_id}__center.mph"

    def _layout_path(self, layout_id: str) -> Path:
        return self.design_root / "layouts" / f"{layout_id}__coil_layout.csv"

    def _prepare_layout_model(
        self, rows: list[dict[str, str]]
    ) -> tuple[Any, tuple[CoilRectangle, ...], str, str, dict[str, Any]]:
        first = rows[0]
        layout_id = first["layout_id"]
        anchor_id = first["anchor_layout_id"]
        target = read_layout(self._layout_path(layout_id), minimum_gap_fraction=self.minimum_gap_fraction)
        seed_case = ""
        initial = "cold"
        seed_path = self._anchor_model_path(anchor_id)
        if self.allow_experimental_warm and layout_id != anchor_id and seed_path.is_file():
            model = self._load(seed_path)
            seed_case = f"{anchor_id}__center"
            initial = "warm_current"
        else:
            model = self._load(self.model_path)
        selection_qa = configure_geometry(model, target, minimum_gap_fraction=self.minimum_gap_fraction)
        return model, target, initial, seed_case, selection_qa

    def _solve(self, model: Any, *, pp: float, pp0: float, mode: str) -> float:
        model.parameter("pp", f"{pp:.12g}")
        model.parameter("pp0", f"{pp0:.12g}")
        _set_initial_mode(model, mode)
        started = time.perf_counter()
        model.java.study("std2").run()
        return time.perf_counter() - started

    def _record_solver_status(self, model: Any, case_id: str) -> None:
        solver = model.java.sol("sol2")
        step = model.java.study("std2").feature("fstat")
        stationary = solver.feature("s1")
        fully_coupled = stationary.feature("fc1")
        parameters = ("pp", "pp0", "nncoil", "llcoil", "rrc", "rrce", "zzc", "Psp", "p0", "T0")
        messages = {
            "error_message": solver.getErrorMessage(),
            "warning_message": solver.getWarningMessage(),
            "information_message": solver.getInformationMessage(),
        }
        status = {
            "case_id": case_id, "recorded_utc": _now(), "solver_tag": "sol2",
            "has_problems": bool(solver.hasProblems()), "is_empty": bool(solver.isEmpty()),
            **{key: None if value is None else str(value) for key, value in messages.items()},
            "parameter_expressions": dict(model.parameters()),
            "parameter_values_si": {name: float(model.parameter(name, evaluate=True)) for name in parameters},
            "study": {
                "tag": str(solver.study()),
                "optimization_active": bool(model.java.study("std2").feature("opt").isActive()),
                "frequency": str(step.getString("freq")), "tolerance": str(step.getString("stol")),
                "use_initial_solution": str(step.getString("useinitsol")),
                "initial_method": str(step.getString("initmethod")),
                "initial_solution": str(step.getString("initsol")),
            },
            "stationary_solver": {
                "tolerance": str(stationary.getString("stol")),
                "fully_coupled_max_iterations": str(fully_coupled.getString("maxiter")),
                "fully_coupled_initial_step": str(fully_coupled.getString("initstep")),
            },
        }
        path = self.output_root / "logs" / "solver_status" / f"{case_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(status, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if status["is_empty"] or status["error_message"]:
            raise RuntimeError(f"COMSOL solution is empty or reports an error; see {path}")

    def _continuation(
        self,
        *,
        anchor_model_path: Path,
        source_coils: tuple[CoilRectangle, ...],
        target_coils: tuple[CoilRectangle, ...],
        pp: float,
        pp0: float,
    ) -> tuple[Any, list[float], float]:
        lambdas = [0.25, 0.50, 0.75, 1.0]
        completed: list[float] = []
        total_solve = 0.0
        model = self._load(anchor_model_path)
        state_dir = self.output_root / "models" / "continuation_state"
        state_dir.mkdir(parents=True, exist_ok=True)
        state_path = state_dir / "current.mph"
        last_lambda = 0.0
        try:
            while lambdas:
                target_lambda = float(lambdas.pop(0))
                try:
                    configure_geometry(
                        model, _interpolate_coils(source_coils, target_coils, target_lambda),
                        minimum_gap_fraction=self.minimum_gap_fraction,
                    )
                    total_solve += self._solve(model, pp=pp, pp0=pp0, mode="warm_current")
                    completed.append(target_lambda)
                    last_lambda = target_lambda
                    model.save(str(state_path))
                except Exception:
                    self._remove(model)
                    if len(completed) >= 10 or target_lambda - last_lambda < 1.0 / 1024.0:
                        raise
                    midpoint = 0.5 * (last_lambda + target_lambda)
                    lambdas.insert(0, target_lambda)
                    lambdas.insert(0, midpoint)
                    model = self._load(state_path if state_path.is_file() else anchor_model_path)
            return model, completed, total_solve
        except Exception:
            try:
                self._remove(model)
            except Exception:
                pass
            raise

    def _run_layout(self, rows: list[dict[str, str]]) -> None:
        first = rows[0]
        layout_id = first["layout_id"]
        pending = [
            row
            for row in rows
            if self.overwrite
            or self.conditions.get(row["case_id"], {}).get("status") != "success"
            or not _case_complete(self.output_root, row["case_id"])
        ]
        if not pending:
            print(f"layout={layout_id} all complete", flush=True)
            return
        model, target_coils, center_mode, seed_case, selection_qa = self._prepare_layout_model(rows)
        try:
            for row in rows:
                case_id = row["case_id"]
                if row not in pending:
                    continue
                started_utc = _now()
                elapsed_start = time.perf_counter()
                if self.allow_experimental_warm:
                    mode = center_mode if row["operation_id"] == "center" else "warm_current"
                    seed = seed_case if row["operation_id"] == "center" else rows[0]["case_id"]
                else:
                    mode = "cold"
                    seed = ""
                continuation: list[float] = []
                attempt = 1
                solve_elapsed = 0.0
                print(f"case={case_id} mode={mode} seed={seed or 'physics_initial'}", flush=True)
                try:
                    try:
                        solve_elapsed += self._solve(
                            model, pp=float(row["pp"]), pp0=float(row["pp0"]), mode=mode
                        )
                    except Exception as first_solve_exc:
                        if row["operation_id"] == "center" and mode == "warm_current" and seed:
                            attempt += 1
                            self._remove(model)
                            anchor_id = row["anchor_layout_id"]
                            anchor_model = self._anchor_model_path(anchor_id)
                            source_coils = read_layout(
                                self._layout_path(anchor_id), minimum_gap_fraction=self.minimum_gap_fraction,
                            )
                            model, continuation, continuation_solve = self._continuation(
                                anchor_model_path=anchor_model,
                                source_coils=source_coils,
                                target_coils=target_coils,
                                pp=float(row["pp"]),
                                pp0=float(row["pp0"]),
                            )
                            solve_elapsed += continuation_solve
                            mode = "geometry_continuation"
                        else:
                            # A fresh-model repeat is the only retry allowed for
                            # the verified cold policy.  Physics, tolerances,
                            # boundary conditions and target parameters remain
                            # unchanged.
                            attempt += 1
                            self._remove(model)
                            model = self._load(self.model_path)
                            selection_qa = configure_geometry(
                                model, target_coils, minimum_gap_fraction=self.minimum_gap_fraction,
                            )
                            print(
                                f"  first solve failed ({type(first_solve_exc).__name__}); retry=fresh_cold",
                                flush=True,
                            )
                            solve_elapsed += self._solve(
                                model,
                                pp=float(row["pp"]),
                                pp0=float(row["pp0"]),
                                mode="cold",
                            )
                            mode = "fresh_cold_retry"
                    if self.record_solver_status:
                        self._record_solver_status(model, case_id)
                    corner_qa = _export_case(model, self.output_root, case_id, target_coils)
                    if row["operation_id"] == "center":
                        anchor_path = self._anchor_model_path(layout_id)
                        anchor_path.parent.mkdir(parents=True, exist_ok=True)
                        model.save(str(anchor_path))
                        if self.branch_audit and center_mode == "cold":
                            try:
                                self._solve(model, pp=float(row["pp"]), pp0=float(row["pp0"]), mode="cold")
                                if self.record_solver_status:
                                    self._record_solver_status(model, f"{case_id}__cold_repeat")
                                _export_branch_audit(model, self.output_root, case_id, "cold_repeat")
                            except Exception as audit_exc:
                                audit_error = self.output_root / "logs" / "errors" / f"{case_id}.branch_audit.txt"
                                audit_error.parent.mkdir(parents=True, exist_ok=True)
                                audit_error.write_text(
                                    f"{type(audit_exc).__name__}: {audit_exc}\n\n{traceback.format_exc()}",
                                    encoding="utf-8",
                                )
                                print(f"  branch audit failed but primary solution retained: {audit_exc}", flush=True)
                    condition = {
                        **{key: row.get(key, "") for key in CONDITION_FIELDS},
                        "status": "success",
                        "attempt": attempt,
                        "initial_mode": mode,
                        "seed_case_id": seed,
                        "continuation_lambdas": json.dumps(continuation),
                        "started_utc": started_utc,
                        "finished_utc": _now(),
                        "solve_elapsed_s": f"{solve_elapsed:.6f}",
                        "elapsed_s": f"{time.perf_counter() - elapsed_start:.6f}",
                        "coil_count": len(target_coils),
                        "geometry_domains": json.dumps(selection_qa["geometry_domains"]),
                        "physics_domains": json.dumps(selection_qa["physics_domains"]),
                        "geometry_corner_qa": json.dumps(corner_qa, sort_keys=True),
                        "model_sha256": self.model_sha,
                    }
                    self.conditions[case_id] = condition
                    self._flush()
                    print(
                        f"  success solve={solve_elapsed:.1f}s elapsed={time.perf_counter() - elapsed_start:.1f}s",
                        flush=True,
                    )
                except Exception as exc:
                    error_dir = self.output_root / "logs" / "errors"
                    error_dir.mkdir(parents=True, exist_ok=True)
                    error_path = error_dir / f"{case_id}.traceback.txt"
                    error_path.write_text(traceback.format_exc(), encoding="utf-8")
                    self.conditions[case_id] = {
                        **{key: row.get(key, "") for key in CONDITION_FIELDS},
                        "status": "failed",
                        "attempt": attempt,
                        "initial_mode": mode,
                        "seed_case_id": seed,
                        "continuation_lambdas": json.dumps(continuation),
                        "started_utc": started_utc,
                        "finished_utc": _now(),
                        "solve_elapsed_s": f"{solve_elapsed:.6f}",
                        "elapsed_s": f"{time.perf_counter() - elapsed_start:.6f}",
                        "coil_count": len(target_coils),
                        "model_sha256": self.model_sha,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                        "traceback_path": str(error_path.relative_to(self.output_root)).replace("\\", "/"),
                    }
                    self._flush()
                    print(f"  failed {type(exc).__name__}: {exc}", flush=True)
                    # Keep the failed row visible and continue with a fresh
                    # model so one case cannot poison later cases in the same
                    # batch.
                    try:
                        self._remove(model)
                    except Exception:
                        pass
                    model = self._load(self.model_path)
                    selection_qa = configure_geometry(
                        model, target_coils, minimum_gap_fraction=self.minimum_gap_fraction,
                    )
                    continue
        finally:
            try:
                self._remove(model)
            except Exception:
                pass

    def run(self, cases: list[dict[str, str]], *, max_cases: int = 0) -> None:
        selected = cases[: int(max_cases)] if max_cases > 0 else cases
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in selected:
            grouped[row["layout_id"]].append(row)
        for rows in grouped.values():
            rows.sort(key=lambda item: int(item["operation_order"]))
        self.output_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.design_root / "design_manifest.csv", self.output_root / "design_manifest.csv")
        shutil.copy2(self.design_root / "cases.csv", self.output_root / "cases.csv")
        metadata = {
            "schema": "icp_v43_comsol_run_v1",
            "created_utc": _now(),
            "host": platform.node(),
            "platform": platform.platform(),
            "model_path": str(self.model_path),
            "model_sha256": self.model_sha,
            "cases_source": str(self.design_root),
            "selected_case_count": len(selected),
            "cores": self.cores,
            "minimum_gap_fraction": self.minimum_gap_fraction,
            "record_solver_status": self.record_solver_status,
            "initialization_policy": (
                "experimental_warm_enabled" if self.allow_experimental_warm else "verified_physics_cold_start"
            ),
            "study": "std2",
            "exports": EXPORTS,
        }
        (self.output_root / "model_contract.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        import mph

        self.client = mph.start(cores=self.cores)
        try:
            metadata["comsol_runtime_version"] = str(self.client.java.getComsolVersion())
            if self.record_solver_status:
                progress = self.output_root / "logs" / "progress.log"
                progress.parent.mkdir(parents=True, exist_ok=True)
                self.client.java.showProgress(str(progress))
                metadata["progress_log"] = str(progress)
            probe = self._load(self.model_path)
            try:
                metadata["comsol_version"] = str(probe.version())
            finally:
                self._remove(probe)
            (self.output_root / "model_contract.json").write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            for index, (layout_id, rows) in enumerate(grouped.items(), start=1):
                print(f"[{index}/{len(grouped)}] layout={layout_id}", flush=True)
                self._run_layout(rows)
        finally:
            try:
                self.client.clear()
            except Exception:
                pass
            try:
                import mph.session

                if getattr(self.client, "port", None):
                    self.client.disconnect()
                server = getattr(mph.session, "server", None)
                if server is not None and server.running():
                    server.stop()
            except Exception:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--design-root", type=Path, default=DEFAULT_DESIGN_ROOT)
    parser.add_argument("--cases-file", type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--cores", type=int, default=2)
    parser.add_argument(
        "--minimum-gap-fraction", type=float, default=0.5,
        help="Minimum edge gap as a fraction of the larger adjacent coil width (default: 0.5)",
    )
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--branch-audit", action="store_true")
    parser.add_argument("--allow-experimental-warm", action="store_true")
    parser.add_argument("--record-solver-status", action="store_true")
    args = parser.parse_args()
    cases_file = args.cases_file or (args.design_root / "cases_gate0.csv")
    runner = V43Runner(
        model_path=args.model,
        design_root=args.design_root,
        output_root=args.output_root,
        cores=int(args.cores),
        overwrite=bool(args.overwrite),
        branch_audit=bool(args.branch_audit),
        allow_experimental_warm=bool(args.allow_experimental_warm),
        minimum_gap_fraction=args.minimum_gap_fraction,
        record_solver_status=args.record_solver_status,
    )
    cases = _read_csv(cases_file.resolve())
    runner.run(cases, max_cases=int(args.max_cases))
    selected = cases[: args.max_cases] if args.max_cases > 0 else cases
    return 0 if all(
        runner.conditions.get(row["case_id"], {}).get("status") == "success" for row in selected
    ) else 2


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    raise SystemExit(main())
