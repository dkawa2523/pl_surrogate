"""Transport pl-field folders without fitting, interpreting weights or ranking models."""

import json
import shutil
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import numpy as np
import pl_field
from clearml import Dataset, InputModel, OutputModel, Task


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


def _digest(path):
    """Digest content and relative names, independent of archive timestamps."""
    if path.is_file():
        digest = sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    files = {}
    for p in sorted(path.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"unexpected symlink: {p}")
        if p.is_file():
            files[p.relative_to(path).as_posix()] = _digest(p)
    if not files:
        raise ValueError(f"empty or missing asset: {path}")
    return sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _inside(root, rel):
    """Require portable relative files. No generated task may escape its data root."""
    if not rel or PureWindowsPath(rel).anchor or ".." in PureWindowsPath(rel).parts:
        raise ValueError(f"expected a relative path inside the dataset: {rel}")
    path = root / rel
    if path.resolve() != root.resolve() / rel or path == root:
        raise ValueError(f"invalid asset path: {rel}")
    return path


def input_file(root, source_rel, *, training=False, inputs_only=False):
    """Validate paths before the public loader opens any referenced file."""
    source = _inside(Path(root), source_rel)
    _, task = _checked_input(source, training=training, inputs_only=inputs_only)
    if training:
        _check_initialization(source, task)
    return source


def _check_initialization(source, task):
    files = pl_field.initialization_files(task)
    for rel in files:
        path = _inside(source.parent, rel)
        if not path.is_file():
            raise FileNotFoundError(path)
    return files


def _checked_input(source, *, training=False, inputs_only=False):
    original = _read(source)
    cases = original.get("cases")
    if isinstance(cases, str):
        _inside(source.parent, cases)

    def check(value, *, held=False, required=True):
        path = _inside(source.parent, value) if isinstance(value, str) else None
        if held:
            if (path and path.exists()) or (path is None and value is not None):
                raise ValueError(
                    "test truth in development dataset; register training separately"
                )
        elif required and path and not path.is_file():
            raise FileNotFoundError(path)

    cfg = pl_field.read_task(source)
    for row in cfg.get("cases", []):
        check(row.get("maps"))
        check(row.get("fields"))
        check(row.get("truth"), held=training and row.get("split") == "test", required=not inputs_only)
    for assembly in cfg.get("assemblies", {}).values():
        for value in assembly.get("maps", {}).values():
            check(value)
    return original, cfg


def _check_aliases(paths):
    """Copying or archiving two names separately would erase their shared identity."""
    owners = {}
    for path in paths:
        if path.is_symlink():
            raise ValueError(f"unexpected symlink: {path}")
        stat = path.stat()
        if stat.st_ino and stat.st_nlink > 1 and path.is_file():
            identity = stat.st_dev, stat.st_ino
            if identity in owners:
                raise ValueError(f"hard links {owners[identity]} and {path}: use one relative path per file")
            owners[identity] = path


def register_dataset(root, project, name, *, output_uri=None):
    """Publish a dedicated input directory with no inherited files."""
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("use a dataset directory without symlinks")
    _check_aliases(root.rglob("*"))
    ds = Dataset.create(
        dataset_name=name, dataset_project=project, output_uri=output_uri
    )
    if not ds.add_files(path=str(root)):
        raise ValueError("empty dataset")
    ds.upload(preview=False)
    if not ds.finalize():
        raise RuntimeError(f"dataset {ds.id} not finalized")
    return ds.id


def _completed_task(task_id):
    if not task_id:
        raise ValueError("missing upstream Task ID")
    parent = Task.get_task(task_id=task_id)
    if parent.id != task_id or parent.get_status() not in {"completed", "published"}:
        raise ValueError(f"upstream Task did not complete: {task_id}")
    return parent


def fetch_dataset(dataset_id, role="input"):
    if not dataset_id:
        raise ValueError(f"missing {role} dataset ID")
    # In the SDK a direct ID bypasses status filters used in name-based searches.
    _completed_task(dataset_id)
    ds = Dataset.get(
        dataset_id=dataset_id, only_completed=True, alias=role, overridable=False
    )
    if ds.id != dataset_id or not ds.is_final():
        raise ValueError(f"invalid {role} dataset {dataset_id}")
    # ClearML uses links on POSIX by default. Standalone files keep all references portable.
    return Path(ds.get_local_copy(use_soft_links=False, raise_on_error=True))


def _copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, dest.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def register_training(
    source, project, name, *, output_uri=None, test_project=None, test_output_uri=None
):
    """Stage only referenced files. Keep all inputs and partition IDs in development."""
    source = Path(source)
    cfg, task = _checked_input(_inside(source.parent, source.name))
    initial = _check_initialization(source, task)
    # Check aliases before copying breaks hard links between inputs and labels.
    rows = pl_field.task_cases(task, source.parent)
    with TemporaryDirectory() as tmp:
        dev, held = Path(tmp) / "dev", Path(tmp) / "held"
        dev.mkdir()
        held.mkdir()
        files = dict.fromkeys(initial, dev)
        if isinstance(cfg["cases"], str):
            files[cfg["cases"]] = dev
        else:
            cfg["cases"] = rows
        for i, row in enumerate(rows):
            # A misspelled test split must never default to the development project.
            if row.get("split") not in ("train", "val", "test"):
                raise ValueError(f"case {i}: expected a train, val or test split")
            test = row["split"] == "test"
            for key in ("maps", "truth"):
                value = row.get(key)
                target = held if test and key == "truth" else dev
                if isinstance(value, str):
                    if files.setdefault(value, target) != target:
                        raise ValueError(f"training and holdout share a file: {value}")
                elif key == "truth" and value:
                    # Preserve the numeric missing-label convention when moving JSON to NPZ.
                    row[key] = f"_labels/{i:06}.npz"
                    dest = target / row[key]
                    dest.parent.mkdir(exist_ok=True)
                    with dest.open("xb") as out:
                        pl_field.write_npz(out, {k: np.asarray(a, dtype=float) for k, a in value.items()})
                elif target == held:
                    raise ValueError(f"missing test truth for {row['id']}")
        _write(dev / source.name, cfg)
        # Future CV folds may separate two labels currently in the same split.
        _check_aliases(source.parent / rel for rel in files)
        for rel, target in files.items():
            _copy(source.parent / rel, target / rel)
        # A normalized path or an alias may still collide after staging.
        input_file(dev, source.name, training=True)
        tests = {r["id"]: r["truth"] for r in rows if r["split"] == "test"}
        if (held / "holdout.json").exists():
            raise ValueError("reserve holdout.json for split metadata")
        dev_id = register_dataset(dev, project, name, output_uri=output_uri)
        test_id = None
        if tests:
            binding = {
                "dataset_id": dev_id,
                "source_rel": source.name,
                "dev_digest": _digest(dev),
                "labels": tests,
                "hashes": {rel: _digest(held / rel) for rel in set(tests.values())},
            }
            _write(held / "holdout.json", binding)
            test_id = register_dataset(
                held,
                test_project or project,
                f"{name}-holdout",
                output_uri=test_output_uri or output_uri,
            )
        return {
            "dataset_id": dev_id,
            "source_rel": source.name,
            "test_dataset_id": test_id,
        }


def evaluation_input(dataset_id, source_rel, test_dataset_id, work, *, effective=None, source_digest=None):
    """Join the exact development version and its isolated labels in fresh storage."""
    dev = fetch_dataset(dataset_id, "development")
    source = _inside(dev, source_rel)
    if not source.is_file():
        raise ValueError("training file missing from the development dataset")
    _, task = _checked_input(source, training=True)
    if effective is not None:
        pl_field.check_training_override(source, effective)
    if source_digest is not None and _digest(effective or source) != source_digest:
        raise ValueError("training file changed since fit")
    tests = {r["id"]: r["truth"] for r in task["cases"] if r["split"] == "test"}
    if not tests:
        raise ValueError("no holdout labels requested")
    held = fetch_dataset(test_dataset_id, "holdout")
    binding = _read(_inside(held, "holdout.json"))
    if (
        binding["dataset_id"] != dataset_id
        or binding["source_rel"] != source_rel
        or binding["dev_digest"] != _digest(dev)
    ):
        raise ValueError("holdout does not match the development dataset")
    if tests != binding["labels"]:
        raise ValueError("inconsistent holdout label references")
    target = Path(work) / "evaluation"
    shutil.copytree(dev, target)
    if effective is not None:
        shutil.copyfile(effective, target / source_rel)
    for rel in set(tests.values()):
        dst = _inside(target / Path(source_rel).parent, rel)
        _copy(_inside(held, rel), dst)
        if _digest(dst) != binding["hashes"][rel]:
            raise ValueError(f"changed holdout label: {rel}")
    return target / source_rel


def upload(task, key, path):
    path = Path(path)
    if not task.upload_artifact(
        name=key,
        artifact_object=path,
        auto_pickle=False,
        metadata={"content_digest": _digest(path)},
        wait_on_upload=True,
    ):
        raise RuntimeError(f"upload failed: {key}")


def fetch_result(task_id, key):
    parent = _completed_task(task_id)
    artifacts = parent.artifacts
    if key not in artifacts:
        raise ValueError(f"Task {task_id} has no {key} artifact")
    artifact = artifacts[key]
    path = Path(artifact.get_local_copy(raise_on_error=True))
    if _digest(path) != (artifact.metadata or {}).get("content_digest"):
        raise ValueError(f"missing or changed {key} in Task {task_id}")
    return path


def save_outputs(task, work, info):
    path = Path(work) / "outputs.json"
    _write(path, info)
    upload(task, "outputs", path)


def fit_outputs(task_id):
    info = _read(fetch_result(task_id, "outputs"))
    if info["operation"] != "fit":
        raise ValueError("expected a training Task")
    return info


def copy_fit(run, dest, info, *, validation=False):
    for rel in pl_field.fit_files(info, validation=validation):
        _copy(_inside(run, rel), dest / rel)


def upload_model(task, run):
    """Transport all restorable candidates, never the labels or validation files."""
    if not task.output_uri:
        raise ValueError("set a shared output URI before registering a model")
    run = Path(run)
    info = _read(_inside(run, "model.json"))
    with TemporaryDirectory() as tmp:
        package = Path(tmp)
        copy_fit(run, package, info)
        for label in info["models"]:
            pl_field.Predictor(package, model=label)
        digest = _digest(package)
        model = OutputModel(task=task, name=f"pl-field {task.id}")
        if not model.update_weights_package(
            weights_path=tmp, auto_delete_file=False, async_enable=False
        ):
            raise RuntimeError("model upload failed")
        return {
            "model_id": model.id,
            "package_digest": digest,
            "selected": info["selected"],
            **({"train_only": True} if info.get("train_only") else {}),
        }


def fetch_model(task, model_id, *, digest=None):
    """Resolve via the producer even when a user selected a model directly."""
    if not model_id:
        raise ValueError("missing Model ID")
    model = InputModel(model_id=model_id)
    info = _read(fetch_result(model.original_task, "outputs"))
    if info["operation"] not in {"fit", "import"} or info["model_id"] != model_id:
        raise ValueError("model does not match original Task")
    if task is not None:
        model.connect(task, ignore_remote_overrides=True)
    if model.id != model_id or (
        digest is not None and digest != info["package_digest"]
    ):
        raise ValueError("unexpected input model or version")
    run = Path(model.get_weights_package(return_path=True, raise_on_error=True))
    if _digest(run) != info["package_digest"]:
        raise ValueError("model package differs from original Task")
    return run
