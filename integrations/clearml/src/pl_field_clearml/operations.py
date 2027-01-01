"""Invoke public pl_field operations with local paths. Each task has its own workspace."""

import json
import shutil
from pathlib import Path

import pl_field

from . import assets

VERSIONED_PACKAGES = ("pl-field", "pl-field-clearml", "clearml", "torch")

# Inputs maps to the editable section on a template. Omit labels to use the winner.
KINDS = {
    "features": "data_processing",
    "audit": "data_processing",
    "fit": "training",
    "predict": "inference",
    "evaluate": "testing",
    "score": "testing",
    "search": "optimizer",
    "confirm": "testing",
    "measure": "data_processing",
}
RESULTS = {
    "features": "features",
    "audit": "audit",
    "predict": "predictions",
    "evaluate": "test_results",
    "score": "paired",
    "search": "designs",
    "confirm": "confirmation",
    "measure": "measurements",
}


def defaults(action):
    if action == "evaluate":
        return {"fit_task_id": "", "test_dataset_id": ""}
    refs = {"dataset_id": "", "source_rel": ""}
    if action == "fit":
        refs["training_config"] = "dataset"
    if action in ("predict", "search"):
        refs.update(model_id="", fit_task_id="", label="")
    if action in ("score", "confirm", "measure"):
        refs["result_task_id"] = ""
    if action == "measure":
        refs["result_key"] = "predictions"
    return refs


def task_settings(action, settings):
    if set(settings) - {"Inputs", "Runtime"} or set(settings.get("Runtime", {})) - {"threads"}:
        raise ValueError("settings: use Inputs and Runtime/threads")
    refs = {**defaults(action), **settings.get("Inputs", {})}
    threads = settings.get("Runtime", {}).get("threads", 1)
    if type(threads) is not int or threads < 1:
        raise ValueError("Runtime/threads must be a positive integer")
    return {"Inputs": refs, "Runtime": {"threads": threads}}


def validate(action, refs):
    keys = set(defaults(action))
    unexpected = set(refs) - keys
    if unexpected or any(not isinstance(v, str) or v.strip() != v for v in refs.values()):
        raise ValueError(f"{action}: check Inputs, unknown keys {sorted(unexpected)} or non-string values")
    required = keys - {"label"}
    if action in ("predict", "search"):
        if bool(refs["fit_task_id"]) == bool(refs["model_id"]):
            raise ValueError("specify exactly one of model_id and fit_task_id")
        required -= {"model_id", "fit_task_id"}
    if action == "measure":
        if refs["result_key"] not in (
            "predictions",
            "test_results",
            "designs",
            "external",
        ):
            raise ValueError("measure result_key: predictions, test_results, designs or external")
        if refs["result_key"] == "external":
            if refs["result_task_id"]:
                raise ValueError("external fields must belong to the input dataset")
            required.remove("result_task_id")
    if action == "fit" and refs["training_config"] not in ("dataset", "TrainingJSON"):
        raise ValueError("training_config must be dataset or TrainingJSON")
    missing = sorted(key for key in required if not refs.get(key))
    if missing:
        raise ValueError(f"{action}: missing {missing}")


def _fit(task, refs, work, root, source, override):
    origin = refs["training_config"]
    if origin == "TrainingJSON":
        if override is not None:
            pl_field.check_training_override(source, override)
        elif not task.get_configuration_object(name="TrainingJSON"):
            raise ValueError("TrainingJSON was requested but no configuration was attached")
        # File mode preserves ordered keys. Never point the SDK at the dataset cache.
        replacement = Path(task.connect_configuration(str(override or "TrainingJSON.json"), name="TrainingJSON"))
        pl_field.check_training_override(source, replacement)
        copied = shutil.copytree(root, work / "dev")
        (copied / refs["source_rel"]).write_bytes(replacement.read_bytes())
        source = assets.input_file(copied, refs["source_rel"], training=True)
    elif override is not None:
        raise ValueError("choose training_config=TrainingJSON to replace the training file")
    run = work / "run"
    summary = pl_field.fit(source, run)
    records = work / summary["stage"]
    assets.copy_fit(run, records, summary, validation=True)
    assets.upload(task, summary["stage"], records)
    if origin == "TrainingJSON":
        assets.upload(task, "effective_input", source)
    model = assets.upload_model(task, run)
    info = dict(
        operation="fit",
        dev_dataset_id=refs["dataset_id"],
        source_rel=refs["source_rel"],
        config_origin=origin,
        source_digest=assets._digest(source),
        **model,
    )
    assets.save_outputs(task, work, info)
    return summary, info


def _evaluate(task, refs, work, out):
    fit_id = refs["fit_task_id"]
    info = assets.fit_outputs(fit_id)
    if info.get("train_only"):
        raise ValueError("train_only skipped validation. Use predict with a label and score with references")
    if not info["selected"]:
        raise ValueError("validation did not select a model")
    if not info.get("package_digest") or not info.get("source_digest"):
        raise ValueError("fit receipt missing model or training file digest")
    run = assets.fetch_model(task, info["model_id"], digest=info["package_digest"])
    model = json.loads((run / "model.json").read_bytes())
    if model.get("train_only") or info["selected"] != model["selected"] or info["selected"] not in model["models"]:
        raise ValueError("model selection differs from the fit receipt")
    effective = None
    if info["config_origin"] == "TrainingJSON":
        effective = assets.fetch_result(fit_id, "effective_input")
    elif info["config_origin"] != "dataset":
        raise ValueError("unknown training configuration origin")
    source = assets.evaluation_input(
        info["dev_dataset_id"],
        info["source_rel"],
        refs["test_dataset_id"],
        work,
        effective=effective,
        source_digest=info["source_digest"],
    )
    return pl_field.run_prediction(run, source, out, model=info["selected"], test=True)


def execute(task, action, refs, work, *, override=None):
    """Return core report and a small receipt only after required transfers succeed."""
    validate(action, refs)
    if action != "fit" and override is not None:
        raise ValueError("only fit accepts a training JSON override")
    if action == "evaluate":
        report = _evaluate(task, refs, work, work / RESULTS[action])
    else:
        root = assets.fetch_dataset(refs["dataset_id"])
        source = assets.input_file(
            root,
            refs["source_rel"],
            training=action in ("fit", "audit"),
            inputs_only=action == "features",
        )
        if action == "fit":
            return _fit(task, refs, work, root, source, override)
        out = work / RESULTS[action]
        if action == "features":
            report = pl_field.features(source, out)
        elif action == "audit":
            report = pl_field.audit(source)
            out.mkdir()
            (out / "summary.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
        elif action in ("predict", "search"):
            info = assets.fit_outputs(refs["fit_task_id"]) if refs["fit_task_id"] else {}
            run = assets.fetch_model(
                task,
                refs["model_id"] or info["model_id"],
                digest=info.get("package_digest"),
            )
            operation = pl_field.search if action == "search" else pl_field.run_prediction
            report = operation(run, source, out, model=refs["label"] or None)
        elif action == "score":
            predictions = assets.fetch_result(refs["result_task_id"], "predictions")
            report = pl_field.score(predictions, source, out)
        elif action == "confirm":
            designs = assets.fetch_result(refs["result_task_id"], "designs")
            report = pl_field.confirm(designs, source, out)
        elif action == "measure":
            key = refs["result_key"]
            if key == "external":
                assets.input_file(root, "fields.json")
                results = root
            else:
                results = assets.fetch_result(refs["result_task_id"], key)
            report = pl_field.measure(results, source, out)
    key = RESULTS[action]
    assets.upload(task, key, work / key)
    return report, {"operation": action, "artifact": key}
