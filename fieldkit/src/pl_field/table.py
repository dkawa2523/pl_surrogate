"""Read case lists and resolve split membership and file bindings without loading teachers."""

import csv
import json
import os
from hashlib import sha256
from math import isfinite
from pathlib import Path

from .data import (
    CASE, SPEC, FilePath, check_input_headers, check_keys, file_digest, file_identities, load, require_names,
)
from .signals import declared_signals

LABELS = {"truth", "split", "group", "structure_family", "wave_family"}


def initialization_sources(config):
    """Resolve explicit candidate names without opening a run or guessing its winner."""
    models = config.get("models", {})
    if not isinstance(models, dict):
        raise TypeError("models must map labels to model options")
    for name, options in models.items():
        if not isinstance(options, dict) or "initialize_from" not in options:
            continue
        ref = options["initialize_from"]
        check_keys(ref, {"run", "model", "preserve_mapping"}, "initialize_from")
        if type(ref.get("preserve_mapping", False)) is not bool:
            raise ValueError("initialize_from.preserve_mapping must be boolean")
        if not isinstance(ref.get("run"), str) or not ref["run"].strip():
            raise ValueError("initialize_from requires a run directory")
        require_names([ref.get("model")], "initialize_from.model")
        yield name, Path(ref["run"]), ref["model"]


def initialization_files(config):
    """List only the source predictor files required to fit this task, without opening them."""
    files = set()
    for _, run, label in initialization_sources(config):
        files.add((run / "model.json").as_posix())
        files.add((run / label / "weights.npz").as_posix())
    return sorted(files)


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


def rows(config, *, training=False):
    seen = set()
    for row in config["cases"]:
        check_keys(row, CASE | LABELS if training else CASE, "case")
        key = row["id"]
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError(f"empty or duplicate case id: {key}")
        seen.add(key)
        yield row
    if not seen:
        raise ValueError("cases cannot be empty")


def case_rows(config, root, *, inputs_only=False, fitting=False):
    """Check all references before opening a map that may be another row's label."""
    check_keys(
        config, SPEC | {"cases", "models", "holdout", "seed", "selection", "train_only"},
        "features" if inputs_only else "training",
    )
    train_only = config.get("train_only", False)
    if type(train_only) is not bool:
        raise ValueError("train_only must be boolean")
    if train_only and "selection" in config:
        raise ValueError("train_only does not select candidates, omit selection")
    owners = {}
    if fitting:
        for path in initialization_files(config):
            for key in file_identities(Path(root) / path):
                owners[key] = ("initialize_from", None)
    cases = []
    for r in rows(config, training=True):
        if train_only and r.get("split") != "train":
            raise ValueError("train_only requires only cases with split=train")
        for key in ("maps", "truth"):
            if not isinstance(r.get(key), str):
                continue
            path = Path(root) / r[key]
            owner = (key, r.get("split") if key == "truth" and not inputs_only else None)
            if any(owners.setdefault(k, owner) != owner for k in file_identities(path)):
                raise ValueError(f"{r['id']}: shared label across splits or inputs: {r[key]}")
        if inputs_only:
            r = {k: v for k, v in r.items() if k in CASE}
        cases.append(r)
    return cases


def task_cases(config, root, *, inputs_only=False):
    """Validate names and file ownership before sharing inputs, without opening labels."""
    cases = case_rows(config, root, inputs_only=inputs_only, fitting=not inputs_only)
    check_input_headers(config, root, cases)
    return cases


def training_groups(config, split, inherited):
    """Check explicit group names shared across runs. Case IDs are local to a task."""
    groups = {}
    for key in ("group", "structure_family", "wave_family"):
        values = inherited.get(key, set())
        if values and (key == "group" or key in config.get("holdout", ())):
            for part in ("val", "test"):
                for row in split[part]:
                    if row.get(key) in values:
                        raise ValueError(f"{row['id']}: {key} {row[key]} used by initialize_from")
        for part in ("train", "val"):
            values.update(row[key] for row in split[part] if isinstance(row.get(key), str))
        if values:
            groups[key] = sorted(values)
    return groups


def partitions(config, root, *, development=False, fitting=False):
    groups = ["group", *config.get("holdout", [])]
    if not set(groups) <= {"group", "structure_family", "wave_family"}:
        raise ValueError("holdout must list structure_family and/or wave_family")
    assignment = {}
    result = {"train": [], "val": [], "test": []}
    for r in case_rows(config, root, fitting=fitting or development):
        part = r.get("split")
        if part not in result:
            raise ValueError("split must be train/val/test")
        if development and part == "val":
            part = "train"  # CV reassigns all development rows, never the reserved test set.
        for name in groups:
            value = r.get(name, r["id"] if name == "group" else None)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{r['id']}: invalid {name}")
            if assignment.setdefault((name, value), part) != part:
                raise ValueError(f"{name} {value}: split leakage")
        result[part].append(r)
    if not result["train"] or (not development and not result["val"] and not config.get("train_only")):
        raise ValueError("need independent train and val cases")
    if result["test"]:
        check_input_headers(config, root, result["test"])
    return result


def split_identity(config, root):
    """Bind names, holdout policy and available inputs without reading any label."""
    index = {}
    for row in config["cases"]:
        value = {k: v for k, v in row.items() if k != "truth"}
        if "signals" in value:
            value["signals"] = declared_signals(value["signals"], config.get("signal_options", {}))
        if isinstance(row.get("maps"), str):
            value["maps"] = file_digest(Path(root) / row["maps"])
        index[row["id"]] = sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return {"holdout": sorted(config.get("holdout", [])), "inputs": index}


def label_paths(config):
    """Bind declared NPZ references without reading any teacher values."""
    return {
        row["id"]: sha256(os.path.normpath(row["truth"]).replace("\\", "/").encode()).hexdigest()
        for row in config["cases"] if isinstance(row.get("truth"), str)
    }
