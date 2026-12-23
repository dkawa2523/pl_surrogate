"""Build a zero-copy combined learning dataset from legacy and v43 NPZ datasets.

Only cases referenced by the selected indexes are included.  NPZ payloads are
hard-linked, so the combined dataset has an ordinary directory layout without
duplicating the large field arrays on disk.  Source split assignments are
preserved while equivalent validation labels are normalized to ``val``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_split(value: str) -> str:
    normalized = str(value).strip().lower()
    aliases = {"training": "train", "validation": "val", "testing": "test"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"train", "val", "test"}:
        raise ValueError(f"unknown source_split: {value!r}")
    return normalized


def link_payload(src_root: Path, dst_root: Path, relative: str) -> str:
    source = (src_root / relative).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"missing payload: {source}")
    target = dst_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if os.path.samefile(source, target):
            return "existing-hardlink"
        raise FileExistsError(f"payload collision: {target}")
    os.link(source, target)
    return "hardlink"


def family_leakage(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    assignments: dict[str, set[str]] = {}
    for row in rows:
        family = row.get("split_group") or row.get("base_case_id") or row["case_id"]
        assignments.setdefault(family, set()).add(row["source_split"])
    return [
        {"split_group": key, "splits": sorted(values)}
        for key, values in sorted(assignments.items())
        if len(values) > 1
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--legacy-index", default="index_ignited.csv")
    parser.add_argument("--v43-root", type=Path, required=True)
    parser.add_argument("--v43-index", default="index_ignited.csv")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    sources = [
        ("legacy_stage4", args.legacy_root.resolve(), args.legacy_index),
        ("v43_structure", args.v43_root.resolve(), args.v43_index),
    ]
    destination = args.output_root.resolve()
    if destination.exists():
        if not args.overwrite:
            raise FileExistsError(f"output exists: {destination}")
        shutil.rmtree(destination)
    destination.mkdir(parents=True)

    combined: list[dict[str, str]] = []
    source_inventory: list[dict[str, object]] = []
    feature_inventory: dict[str, dict[str, list[str]]] = {}
    link_counts: Counter[str] = Counter()
    field_order: list[str] = []
    seen_ids: set[str] = set()

    for source_name, source_root, index_name in sources:
        index_path = source_root / index_name
        rows = read_rows(index_path)
        if not rows:
            raise ValueError(f"empty source index: {index_path}")
        with np.load(source_root / rows[0]["fields_npz"], allow_pickle=False) as pack:
            field_keys = list(pack.files)
        with np.load(source_root / rows[0]["structure_npz"], allow_pickle=False) as pack:
            structure_keys = list(pack.files)
        feature_inventory[source_name] = {
            "field_keys": field_keys,
            "structure_keys": structure_keys,
        }
        for name in rows[0].keys():
            if name not in field_order:
                field_order.append(name)
        for row in rows:
            case_id = row["case_id"]
            if case_id in seen_ids:
                raise ValueError(f"duplicate case_id across sources: {case_id}")
            seen_ids.add(case_id)
            for key in ("fields_npz", "structure_npz"):
                link_counts[link_payload(source_root, destination, row[key])] += 1
            copied = dict(row)
            copied["source_split"] = normalize_split(copied["source_split"])
            copied["source_dataset"] = source_name
            combined.append(copied)
        source_inventory.append(
            {
                "source_dataset": source_name,
                "root": str(source_root),
                "index": index_name,
                "index_sha256": sha256(index_path),
                "case_count": len(rows),
                "split_counts": dict(Counter(normalize_split(row["source_split"]) for row in rows)),
            }
        )

    fields = ["source_dataset", *field_order]
    write_rows(destination / "index.csv", combined, fields)
    write_rows(destination / "index_ignited.csv", combined, fields)

    leakage = family_leakage(combined)
    case_counts = dict(Counter(row["source_dataset"] for row in combined))
    split_counts = dict(Counter(row["source_split"] for row in combined))
    operation_counts = dict(Counter(row.get("operation_id", "") for row in combined))
    inventory_values = list(feature_inventory.values())
    common_field_set = set.intersection(*(set(item["field_keys"]) for item in inventory_values))
    common_structure_set = set.intersection(*(set(item["structure_keys"]) for item in inventory_values))
    common_fields = [key for key in inventory_values[0]["field_keys"] if key in common_field_set]
    common_structure = [key for key in inventory_values[0]["structure_keys"] if key in common_structure_set]
    feature_contract = {
        "schema": "icp-combined-feature-contract-v1",
        "homogeneous_for_all_keys": all(item == inventory_values[0] for item in inventory_values[1:]),
        "source_features": feature_inventory,
        "profiles": {
            "common_causal_sdf_v1": {
                "eligible_source_datasets": [name for name, _, _ in sources],
                "case_count": len(combined),
                "field_keys": common_fields,
                "structure_keys": common_structure,
            },
            "v43_explicit_geometry_em_v1": {
                "eligible_source_datasets": ["v43_structure"],
                "case_count": case_counts.get("v43_structure", 0),
                "field_keys": feature_inventory["v43_structure"]["field_keys"],
                "structure_keys": feature_inventory["v43_structure"]["structure_keys"],
            },
        },
        "policy": (
            "Use common_causal_sdf_v1 for the 957-case combined comparison. "
            "Use v43_explicit_geometry_em_v1 only after filtering source_dataset=v43_structure; "
            "do not silently fill source-specific channels."
        ),
    }
    (destination / "feature_contract.json").write_text(
        json.dumps(feature_contract, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "schema_version": "icp-combined-index-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "payload_mode": "NTFS hard links (no array duplication)",
        "case_count": len(combined),
        "source_case_counts": case_counts,
        "split_counts": split_counts,
        "operation_counts": operation_counts,
        "duplicate_case_ids": len(combined) - len(seen_ids),
        "split_group_leakage_count": len(leakage),
        "split_group_leakage": leakage,
        "link_counts": dict(link_counts),
        "sources": source_inventory,
        "feature_contract": "feature_contract.json",
    }
    (destination / "combined_dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (destination / "README.md").write_text(
        "# ICP Stage-4 + v43 structure dataset\n\n"
        "This directory combines the ignited legacy Stage-4 cases and the v43 "
        "explicit-structure cases. Field and structure NPZ files are NTFS hard "
        "links to the source datasets, while `index.csv` is the canonical learning "
        "index. Existing train/validation/test assignments are preserved.\n\n"
        "`feature_contract.json` defines the all-source common profile and the "
        "v43-only explicit-geometry/EM profile. Source-specific channels are never "
        "silently filled.\n\n"
        "Do not move individual NPZ files independently of this directory. Removing "
        "a hard link does not remove the source payload while another link exists.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
