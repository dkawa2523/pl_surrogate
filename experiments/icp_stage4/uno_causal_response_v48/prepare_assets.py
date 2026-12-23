#!/usr/bin/env python
"""Prepare train-only-scaled EM targets and matched structural pairs for v48."""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "data/outputs_icp_stage4_plus_v43_vacuum_q3_v45"
V43_ROOT = ROOT / "data/outputs_icp_v43_structure_600"
OUT = ROOT / "runs/icp_uno_causal_response_v48/assets"
TARGET_KEYS = ("Aphi_real", "Aphi_imag", "P_abs")
NATIVE_SHAPE = (110, 150)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _downsample4(value: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(
        np.asarray(value, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if arr.shape != (440, 600):
        raise ValueError(f"expected 440x600 field, got {arr.shape}")
    return arr.reshape(110, 4, 150, 4).mean(axis=(1, 3), dtype=np.float64).astype(np.float32)


def build_auxiliary(force: bool = False) -> tuple[Path, dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "aux_targets_native.npy"
    metadata_path = OUT / "aux_targets_native.json"
    if output.is_file() and metadata_path.is_file() and not force:
        # A previous Windows process may have finished the durable files but
        # failed to unlink its now-unmapped scratch array during interpreter
        # teardown.  It is safe to clean that experiment-local scratch file.
        (OUT / "aux_targets_native_raw.npy").unlink(missing_ok=True)
        return output, json.loads(metadata_path.read_text(encoding="utf-8"))
    rows = _rows(DATASET / "index.csv")
    split = json.loads((DATASET / "split_membership.json").read_text(encoding="utf-8"))
    train_ids = set(split["train"])
    raw_path = OUT / "aux_targets_native_raw.npy"
    raw = np.lib.format.open_memmap(raw_path, mode="w+", dtype=np.float32, shape=(len(rows), 3, *NATIVE_SHAPE))
    for index, row in enumerate(rows):
        with np.load(DATASET / row["fields_npz"], allow_pickle=False) as pack:
            for channel, key in enumerate(TARGET_KEYS):
                raw[index, channel] = _downsample4(pack[key])
        if (index + 1) % 100 == 0:
            print(f"[aux] {index + 1}/{len(rows)}", flush=True)
    raw.flush()
    train_indices = np.asarray([i for i, row in enumerate(rows) if row["case_id"] in train_ids], dtype=np.int64)
    scales = []
    for channel in range(3):
        values = np.abs(np.asarray(raw[train_indices, channel], dtype=np.float32)).reshape(-1)
        scale = float(np.quantile(values, 0.90))
        scales.append(max(scale, 1.0e-30))
    transformed = np.lib.format.open_memmap(output, mode="w+", dtype=np.float32, shape=raw.shape)
    for start in range(0, len(rows), 32):
        stop = min(start + 32, len(rows))
        block = np.asarray(raw[start:stop], dtype=np.float32)
        transformed[start:stop] = np.arcsinh(block / np.asarray(scales, dtype=np.float32)[None, :, None, None])
    transformed.flush()
    metadata = {
        "schema": "icp-v48-auxiliary-targets-v1",
        "case_count": len(rows),
        "case_ids": [row["case_id"] for row in rows],
        "channels": list(TARGET_KEYS),
        "native_shape": list(NATIVE_SHAPE),
        "transform": "asinh(value/train_abs_q90)",
        "scales": dict(zip(TARGET_KEYS, scales, strict=True)),
        "fit_case_count": int(len(train_indices)),
        "fit_split": "fixed train only",
        "inference_input": False,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    del values, block, raw, transformed
    gc.collect()
    raw_path.unlink(missing_ok=True)
    return output, metadata


def _layout_vector(path: Path) -> np.ndarray:
    rows = [row for row in _rows(path) if int(float(row["active"])) == 1]
    rows.sort(key=lambda row: float(row["r_center"]))
    values = []
    for row in rows:
        values.extend(
            (
                float(row["r_center"]) / 30.0,
                float(row["z_center"]) / 22.0,
                float(row["width"]),
                float(row["height"]),
            )
        )
    return np.asarray(values, dtype=np.float64)


def build_pairs() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    index_rows = _rows(DATASET / "index.csv")
    index_by_id = {row["case_id"]: idx for idx, row in enumerate(index_rows)}
    metadata = _rows(DATASET / "design_metadata_v43.csv")
    split = json.loads((DATASET / "split_membership.json").read_text(encoding="utf-8"))
    split_by_id = {case_id: name for name, ids in split.items() for case_id in ids}
    by_split_n_op: dict[tuple[str, int, str], list[dict[str, str]]] = {}
    for row in metadata:
        split_name = split_by_id.get(row["case_id"])
        if split_name not in {"train", "val"}:
            continue
        match = re.search(r"_n(\d+)_", row["case_id"])
        if not match:
            continue
        key = (split_name, int(match.group(1)), row["operation_id"])
        if row["layout_kind"] == "regular_anchor":
            by_split_n_op.setdefault(key, []).append(row)
    vector_cache: dict[str, np.ndarray] = {}

    def vector(row: dict[str, str]) -> np.ndarray:
        case_id = row["case_id"]
        if case_id not in vector_cache:
            candidate = V43_ROOT / row["coil_layout_csv"]
            if not candidate.is_file():
                candidate = ROOT / "data/designs/icp_v43_structure_600" / row["coil_layout_csv"]
            vector_cache[case_id] = _layout_vector(candidate)
        return vector_cache[case_id]

    pairs: dict[str, list[dict[str, object]]] = {"train": [], "val": []}
    for row in metadata:
        split_name = split_by_id.get(row["case_id"])
        if split_name not in pairs or row["layout_kind"] == "regular_anchor":
            continue
        match = re.search(r"_n(\d+)_", row["case_id"])
        if not match:
            continue
        candidates = by_split_n_op.get((split_name, int(match.group(1)), row["operation_id"]), [])
        if not candidates:
            continue
        current = vector(row)
        compatible = [candidate for candidate in candidates if vector(candidate).shape == current.shape]
        if not compatible:
            continue
        anchor = min(compatible, key=lambda candidate: float(np.linalg.norm(current - vector(candidate))))
        pairs[split_name].append(
            {
                "case_id": row["case_id"],
                "anchor_case_id": anchor["case_id"],
                "case_index": int(index_by_id[row["case_id"]]),
                "anchor_index": int(index_by_id[anchor["case_id"]]),
                "layout_kind": row["layout_kind"],
                "operation_id": row["operation_id"],
            }
        )
    payload = {
        "schema": "icp-v48-matched-structure-pairs-v1",
        "method": "nearest regular anchor in normalized per-coil r,z,width,height; same split/count/operation",
        "test_excluded": True,
        "pairs": pairs,
    }
    path = OUT / "matched_pairs.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    aux, metadata = build_auxiliary(force=bool(args.force))
    pairs = build_pairs()
    print(json.dumps({"aux": str(aux.relative_to(ROOT)), "pair_map": str(pairs.relative_to(ROOT)), "aux_metadata": metadata}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
