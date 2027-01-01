"""Expand a CSV index into ordinary cases without opening any array files."""

import csv
from math import isfinite
from pathlib import Path

from .data import LABELS, FilePath, initialization_files, load


def check_training_override(source: FilePath, replacement: FilePath) -> None:
    """Keep the physical problem and data bindings fixed when varying a training recipe.

    Both JSON documents are interpreted beside the original data. A CSV reference
    must retain its path, so neither the table nor teacher files need opening here.
    """
    editable = {
        "models",
        "seed",
        "selection",
        "physics",
        "physical_scales",
        "features",
        "differences",
        "reciprocals",
        "save_inputs",
    }
    original, proposed = load(source), load(replacement)
    if set(initialization_files(proposed)) - set(initialization_files(original)):
        raise ValueError("training override requires unregistered initialization files")
    for key in (original.keys() | proposed.keys()) - editable:
        # Target insertion order binds output channels, even with identical units.
        if (
            key not in original
            or key not in proposed
            or original[key] != proposed[key]
            or (key == "targets" and list(original[key]) != list(proposed[key]))
        ):
            raise ValueError(f"training override changed {key}, use a separate dataset")


def _case(header, values):
    if len(values) != len(header):
        raise ValueError(f"expected {len(header)} columns, got {len(values)}")
    case = {}
    conditions = {}
    for column, raw in zip(header, values, strict=True):
        value = raw.strip()
        if not value:
            if column == "truth":
                continue
            raise ValueError(f"empty {column}")
        if column in LABELS or column in {"id", "maps"}:
            case[column] = value
            continue
        try:
            number = float(value)
        except ValueError as exc:
            raise ValueError(f"{column} must be numeric") from exc
        if not isfinite(number):
            raise ValueError(f"{column} must be finite")
        if column == "time_s":
            case["times"] = [number]
        else:
            conditions[column] = number
    if conditions:
        case["conditions"] = conditions
    return case


def read_task(path: FilePath) -> dict:
    """Read a JSON task. CSV and NPZ paths are relative to the JSON document."""
    task = load(path)
    if not isinstance(task.get("cases"), str):
        return task
    source = Path(path).parent / task["cases"]
    cases = []
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = [name.strip() for name in next(reader, [])]
            if "id" not in header or "" in header or len(header) != len(set(header)):
                raise ValueError("CSV needs unique nonempty columns including id")
            for values in reader:
                if values:
                    cases.append(_case(header, values))
        except (ValueError, csv.Error) as exc:
            raise ValueError(f"{source}:{reader.line_num}: {exc}") from exc
    task["cases"] = cases
    return task
