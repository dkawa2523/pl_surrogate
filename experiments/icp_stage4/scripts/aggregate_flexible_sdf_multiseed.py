"""Aggregate coil-count-specific best candidates across optimization seeds."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def _public_numeric(row: dict[str, str]) -> dict[str, object]:
    output: dict[str, object] = {}
    for key, value in row.items():
        if value == "":
            output[key] = ""
            continue
        if key in {"representation"}:
            output[key] = value
            continue
        if key in {"density_feasible"}:
            output[key] = value.strip().lower() == "true"
            continue
        try:
            output[key] = int(value) if key in {"nncoil", "candidate_id"} else float(value)
        except ValueError:
            output[key] = value
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed-run",
        action="append",
        required=True,
        help="SEED=path/to/union_sdf/output; repeat once per seed.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs: dict[int, Path] = {}
    for spec in args.seed_run:
        seed_text, path_text = spec.split("=", 1)
        runs[int(seed_text)] = Path(path_text).resolve()

    candidates: list[dict[str, object]] = []
    total_evaluations = 0
    objective_ranges: set[tuple[float, float]] = set()
    radial_bins: set[int] = set()
    radial_binning: set[str] = set()
    representations: set[str] = set()
    for seed, run_dir in runs.items():
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        total_evaluations += int(summary["cma_evaluations"])
        objective_ranges.add(tuple(float(value) for value in summary["objective_radial_range"]))
        radial_bins.add(int(summary["radial_bins"]))
        radial_binning.add(str(summary["radial_binning"]))
        representations.add(str(summary["representation"]))
        for row in _rows(run_dir / "best_by_coil_count.csv"):
            candidates.append(
                {
                    **row,
                    "source_seed": seed,
                    "source_dir": str(run_dir),
                }
            )
    _write(args.out_dir / "seed_candidates.csv", candidates)

    if (
        len(objective_ranges) != 1
        or len(radial_bins) != 1
        or len(radial_binning) != 1
        or len(representations) != 1
    ):
        raise ValueError("Seed runs do not share one radial objective contract.")

    counts = sorted({int(float(row["nncoil"])) for row in candidates})
    selected = [
        min(
            (row for row in candidates if int(float(row["nncoil"])) == count),
            key=lambda row: float(row["rank"]),
        )
        for count in counts
    ]
    _write(args.out_dir / "best_by_coil_count.csv", selected)

    validation_rows: list[dict[str, object]] = []
    for surrogate_rank, row in enumerate(
        sorted(selected, key=lambda item: float(item["rank"])), start=1
    ):
        source_dir = Path(str(row["source_dir"]))
        source_manifest = _rows(source_dir / "icp_validation_manifest.csv")
        matches = [
            item
            for item in source_manifest
            if int(float(item["nncoil"])) == int(float(row["nncoil"]))
            and int(float(item["candidate_id"])) == int(float(row["candidate_id"]))
        ]
        if len(matches) != 1:
            raise RuntimeError(
                "Expected one source validation row for "
                f"seed={row['source_seed']}, coils={row['nncoil']}, "
                f"candidate={row['candidate_id']}; found {len(matches)}."
            )
        validation_rows.append(
            {
                **matches[0],
                "surrogate_rank": surrogate_rank,
                "source_seed": row["source_seed"],
                "source_dir": row["source_dir"],
            }
        )
    _write(args.out_dir / "icp_validation_manifest.csv", validation_rows)

    best = min(selected, key=lambda row: float(row["rank"]))
    best_source = Path(str(best["source_dir"]))
    shutil.copy2(
        best_source / "best_wafer_bohm_profile.csv",
        args.out_dir / "best_wafer_bohm_profile.csv",
    )
    if (best_source / "best_solution.png").exists():
        shutil.copy2(
            best_source / "best_solution.png", args.out_dir / "best_solution.png"
        )

    summary = {
        "representation": next(iter(representations)),
        "aggregation": "best_feasible_candidate_per_exact_coil_count_across_seeds",
        "seeds": sorted(runs),
        "total_cma_evaluations": total_evaluations,
        "objective_radial_range": list(next(iter(objective_ranges))),
        "radial_bins": next(iter(radial_bins)),
        "radial_binning": next(iter(radial_binning)),
        "best": _public_numeric({key: str(value) for key, value in best.items()}),
        "best_by_coil_count": [
            _public_numeric({key: str(value) for key, value in row.items()})
            for row in selected
        ],
        "icp_validation_status": "pending_external_solver",
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
