#!/usr/bin/env python
"""Audit fairness and completion of the isolated v48 comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def audit(kind: str) -> dict[str, Any]:
    manifest_path = HERE / "configs" / f"manifest_{kind}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shared_rows: list[dict[str, Any]] = []
    statuses: list[dict[str, Any]] = []
    for item in manifest:
        payload = yaml.safe_load((ROOT / item["config"]).read_text(encoding="utf-8"))
        cfg = payload["benchmark"]
        train = cfg["train"]["u_no"]
        dataset_contract = dict(cfg["dataset"])
        # Geometry/response coordinates are the representation itself: D0
        # legitimately has seven scalar condition columns while SDF variants
        # have pp/pp0 plus spatial geometry.  Audit the data sources and
        # targets here, and report condition columns separately.
        condition_columns = list(dataset_contract.pop("cond_columns"))
        contract = {
            "dataset_except_representation_inputs": dataset_contract,
            "fixed_interp": cfg["split"]["fixed_interp"],
            "structure_holdout": cfg["split"]["structure_holdout"],
            "epochs": train["epochs"],
            "batch_size_cases": train["batch_size_cases"],
            "lr": train["lr"],
            "optimizer": train["optimizer"],
            "selection": train["selection"],
            "main_loss": cfg["train"]["loss"],
            "targets": cfg["dataset"]["targets"],
        }
        shared_rows.append(
            {
                "variant": item["variant"],
                "seed": item["seed"],
                "hash": _hash(contract),
                "contract": contract,
                "condition_columns": condition_columns,
            }
        )
        run_dir = ROOT / item["run"]
        leaderboard = run_dir / "leaderboard.csv"
        completed = leaderboard.is_file()
        statuses.append(
            {
                "variant": item["variant"],
                "seed": item["seed"],
                "run": item["run"],
                "completed": completed,
                "leaderboard_rows": len(list(csv.DictReader(leaderboard.open("r", encoding="utf-8"))))
                if completed
                else 0,
            }
        )
    hashes = sorted({row["hash"] for row in shared_rows})
    dataset = ROOT / "data/outputs_icp_stage4_plus_v43_vacuum_q3_v45"
    index_rows = list(csv.DictReader((dataset / "index.csv").open("r", encoding="utf-8-sig")))
    split = json.loads((dataset / "split_membership.json").read_text(encoding="utf-8"))
    assigned = [case_id for key in ("train", "val", "test") for case_id in split[key]]
    report = {
        "schema": "icp-v48-contract-validation-v1",
        "manifest": manifest_path.relative_to(ROOT).as_posix(),
        "manifest_rows": len(manifest),
        "case_count": len(index_rows),
        "split_counts": {key: len(split[key]) for key in ("train", "val", "test")},
        "split_unique_count": len(set(assigned)),
        "shared_contract_hash_count": len(hashes),
        "shared_contract_hashes": hashes,
        "shared_contract_identical": len(hashes) == 1,
        "completed_runs": sum(int(row["completed"]) for row in statuses),
        "expected_runs": len(statuses),
        "runs": statuses,
        "valid": (
            len(manifest) == 15
            and len(index_rows) == 957
            and len(assigned) == 957
            and len(set(assigned)) == 957
            and len(hashes) == 1
        ),
    }
    output = HERE / "configs" / f"contract_validation_{kind}.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("smoke", "final"), default="final")
    args = parser.parse_args()
    report = audit(args.kind)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if bool(report["valid"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
