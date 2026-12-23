#!/usr/bin/env python3
"""Audit ICP cases for a distinct low-density/off-state solution branch."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"index has no rows: {path}")
    return rows


def _write_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def audit_ignition_regimes(
    dataset_root: Path,
    *,
    output_dir: Path,
    minimum_gap_decades: float = 2.0,
    write_filtered_index: bool = True,
) -> dict[str, Any]:
    """Report, but do not silently discard, a separated low-density regime."""

    dataset_root = dataset_root.resolve()
    rows = _read_rows(dataset_root / "index.csv")
    metrics: list[dict[str, Any]] = []
    for row in rows:
        field_path = dataset_root / str(row["fields_npz"])
        structure_path = dataset_root / str(row["structure_npz"])
        with np.load(field_path, allow_pickle=False) as fields, np.load(
            structure_path, allow_pickle=False
        ) as structure:
            ne = np.asarray(fields["ne"], dtype=np.float64)
            valid = np.asarray(fields.get("valid_ne", np.ones_like(ne)), dtype=np.float64) > 0.5
            if "mask_plasma" in structure:
                valid &= np.asarray(structure["mask_plasma"], dtype=np.float64) > 0.5
            values = ne[valid & np.isfinite(ne)]
            if values.size == 0:
                raise ValueError(f"case has no valid ne pixels: {row['case_id']}")
            item: dict[str, Any] = {
                "case_id": str(row["case_id"]),
                "base_case_id": str(row.get("base_case_id", row.get("split_group", ""))),
                "operation_id": str(row.get("operation_id", "")),
                "ne_mean": float(np.mean(values)),
                "ne_rms": float(np.sqrt(np.mean(values * values))),
                "ne_max": float(np.max(values)),
            }
            if "P_abs" in fields:
                p_abs = np.asarray(fields["P_abs"], dtype=np.float64)
                p_valid = np.asarray(fields.get("valid_P_abs", np.ones_like(p_abs)), dtype=np.float64) > 0.5
                p_values = p_abs[valid & p_valid & np.isfinite(p_abs)]
                item["p_abs_integral_pixel"] = float(np.sum(p_values)) if p_values.size else float("nan")
            metrics.append(item)

    order = np.argsort([max(float(item["ne_rms"]), np.finfo(np.float64).tiny) for item in metrics])
    sorted_logs = np.log10(
        np.asarray([max(float(metrics[idx]["ne_rms"]), np.finfo(np.float64).tiny) for idx in order])
    )
    gaps = np.diff(sorted_logs)
    gap_index = int(np.argmax(gaps)) if gaps.size else -1
    largest_gap = float(gaps[gap_index]) if gap_index >= 0 else 0.0
    separated = largest_gap >= float(minimum_gap_decades)
    off_ids: set[str] = set()
    threshold = None
    if separated:
        low_indices = order[: gap_index + 1]
        off_ids = {str(metrics[int(idx)]["case_id"]) for idx in low_indices}
        threshold = float(10.0 ** (0.5 * (sorted_logs[gap_index] + sorted_logs[gap_index + 1])))
    for item in metrics:
        item["regime"] = "off_state_candidate" if item["case_id"] in off_ids else "ignited"

    output_dir.mkdir(parents=True, exist_ok=True)
    metric_fields = list(metrics[0])
    _write_rows(output_dir / "case_regime_metrics.csv", metrics, metric_fields)
    filtered_path = dataset_root / "index_ignited.csv"
    if write_filtered_index:
        _write_rows(filtered_path, [row for row in rows if row["case_id"] not in off_ids], list(rows[0]))
    summary = {
        "dataset_root": str(dataset_root),
        "case_count": len(rows),
        "off_state_candidate_count": len(off_ids),
        "off_state_candidate_case_ids": sorted(off_ids),
        "largest_ne_rms_gap_decades": largest_gap,
        "minimum_gap_decades": float(minimum_gap_decades),
        "separate_regime_detected": bool(separated),
        "ne_rms_separation_threshold": threshold,
        "filtered_index": str(filtered_path) if write_filtered_index else None,
        "policy": "report_separately; never mix a separated off-state into the ignited-regime score",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        default="data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1",
    )
    parser.add_argument("--output-dir", default="runs/icp_stage4_vacuum_density_v1/data_audit")
    parser.add_argument("--minimum-gap-decades", type=float, default=2.0)
    parser.add_argument("--no-write-filtered-index", action="store_true")
    args = parser.parse_args()
    summary = audit_ignition_regimes(
        Path(args.dataset_root),
        output_dir=Path(args.output_dir),
        minimum_gap_decades=float(args.minimum_gap_decades),
        write_filtered_index=not bool(args.no_write_filtered_index),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
