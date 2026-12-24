"""One explicit execution per process; a failed transfer never closes as completed."""

import warnings
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from clearml import Task

from . import assets, operations, reporting

VERSIONED_PACKAGES = ("pl-field", "pl-field-clearml", "clearml", "torch")


def _inputs(operation, settings):
    if set(settings) - {"Inputs", "Runtime"} or set(settings.get("Runtime", {})) - {
        "threads"
    }:
        raise ValueError("settings: use Inputs and Runtime/threads")
    refs = {**operations.defaults(operation), **settings.get("Inputs", {})}
    threads = settings.get("Runtime", {}).get("threads", 1)
    if type(threads) is not int or threads < 1:
        raise ValueError("Runtime/threads must be a positive integer")
    return {
        "Inputs": refs,
        "Runtime": {"threads": threads},
    }


def run(
    action,
    settings,
    *,
    project,
    name=None,
    output_uri=None,
    work=None,
    override=None,
    local_model=None,
):
    """Start or attach to a ClearML Task. Model imports do not claim training lineage."""
    importing = action == "import-model"
    Task.set_random_seed(None)
    task = Task.init(
        project_name=project,
        task_name=name or f"pl-field {action}",
        task_type="application" if importing else operations.KINDS[action],
        reuse_last_task_id=False,
        auto_connect_arg_parser=False,
        auto_connect_frameworks=False,
        output_uri=output_uri or True,
    )
    try:
        if not task.output_uri:
            task.output_uri = output_uri or True
        for pkg in VERSIONED_PACKAGES:
            task.set_parameter(f"Versions/{pkg}", version(pkg))
        if work is not None:
            work.mkdir(parents=True, exist_ok=False)
        with TemporaryDirectory(prefix="pl-field-") as tmp:
            folder = work or Path(tmp)
            if importing:
                info = {"operation": "import", **assets.upload_model(task, local_model)}
                assets.save_outputs(task, folder, info)
            else:
                settings = _inputs(action, settings)
                refs = dict(task.connect(settings["Inputs"], name="Inputs"))
                runtime = task.connect(settings["Runtime"], name="Runtime")
                n = runtime["threads"]
                # The SDK can fall back to the default after an invalid UI edit.
                if (
                    type(n) is not int
                    or n < 1
                    or (
                        not Task.running_locally()
                        and str(n) != str(task.get_parameter("Runtime/threads"))
                    )
                ):
                    raise ValueError("Runtime/threads must be a positive integer")
                torch.set_num_threads(n)
                result, info = operations.execute(
                    task, action, refs, folder, override=override
                )
                try:
                    reporting.report(task.get_logger(), action, result, folder)
                except Exception as exc:  # noqa: BLE001 - optional UI, assets already verified
                    warnings.warn(f"Optional UI report failed: {exc}", stacklevel=2)
        receipt = {"task_id": task.id, **info}
    except BaseException:
        task.mark_failed(status_reason=f"pl-field {action} failed")
        raise
    task.close()
    return receipt
