"""Templates for real workers. Controllers pass IDs, never arrays or rankings."""

import json
import re

from clearml import Task
from clearml.automation import PipelineController

from . import assets, operations
from .worker import _inputs

FLOWS = ("fit-evaluate", "predict-score")


def _check_release(repo, commit, requirements):
    if (
        not repo
        or not re.fullmatch("[0-9a-fA-F]{40}", commit or "")
        or not requirements
    ):
        raise ValueError(
            "provide --repo, --commit (full SHA) and --requirements for remote code"
        )
    if not requirements.read_text(encoding="utf-8").strip():
        raise ValueError("empty requirements file")


def template(action, project, name, repo, commit, requirements):
    _check_release(repo, commit, requirements)
    task = Task.create(
        project_name=project,
        task_name=name or f"pl-field {action} {commit[:8]}",
        task_type=operations.KINDS[action],
        repo=repo,
        commit=commit,
        module=f"pl_field_clearml run {action}",
        requirements_file=str(requirements),
        add_task_init_call=False,
    )
    task.set_parameters_as_dict(_inputs(action, {}))
    return {"template_id": task.id, "operation": action}


def _check_template(action, base):
    entry = Task.get_task(task_id=base).get_script()["entry_point"]
    if entry != f"-m pl_field_clearml run {action}":
        raise ValueError(f"expected a {action} base Task")


def submit(action, base, queue, settings, name, override=None):
    config = _inputs(action, settings)
    operations.validate(action, config["Inputs"])
    if bool(override) != (config["Inputs"].get("training_config") == "TrainingJSON"):
        raise ValueError("use --training-json with training_config=TrainingJSON")
    if override:
        refs = config["Inputs"]
        dataset = assets.fetch_dataset(refs["dataset_id"])
        source = assets.input_file(dataset, refs["source_rel"], training=True)
        operations.check_replacement(source, override)
    _check_template(action, base)
    job = Task.clone(source_task=base, name=name or f"pl-field {action}")
    job.set_parameters_as_dict(config)
    if override:
        job.set_configuration_object(
            name="TrainingJSON",
            config_type="json",
            config_text=override.read_text(encoding="utf-8"),
        )
    Task.enqueue(job, queue_name=queue)
    return {"task_id": job.id, "queue": queue}


def pipeline(
    flow,
    plan,
    project,
    controller_queue=None,
    repo=None,
    commit=None,
    requirements=None,
):
    """Schedule exactly two independently useful steps. No implicit test after normal fits."""
    local = Task.running_locally()
    if local and controller_queue:
        _check_release(repo, commit, requirements)
    controller = PipelineController(
        name=f"pl-field {flow}",
        project=project,
        abort_on_failure=True,
        target_project=False,
        retry_on_failure=0,
    )
    spec = controller.connect_configuration(plan if local else {}, name="Workflow")
    first, second = flow.split("-")
    if set(spec) != {first, second}:
        raise ValueError(f"Workflow needs {first} and {second}")
    skipped = False

    def selected(controller, node, params):
        # Lack of an eligible model is a valid result. Do not request holdout labels.
        nonlocal skipped
        skipped = not assets.fit_outputs(params["Inputs/fit_task_id"])["selected"]
        return not skipped

    for action in (first, second):
        step = dict(spec[action])
        base = step.pop("template")
        queue = step.pop("queue")
        if not base or not queue:
            raise ValueError(f"{action} requires template and queue")
        _check_template(action, base)
        if action == second:
            parent = "fit_task_id" if first == "fit" else "result_task_id"
            if parent in step:
                raise ValueError(f"pipeline supplies {parent}")
            step[parent] = "${" + first + ".id}"
        refs = {**operations.defaults(action), **step}
        operations.validate(action, refs)
        if refs.get("training_config", "dataset") != "dataset":
            raise ValueError("pipelines use a fixed training file from the dataset")
        controller.add_step(
            name=action,
            base_task_id=base,
            execution_queue=queue,
            clone_base_task=True,
            parents=[first] if action == second else [],
            parameter_override={f"Inputs/{k}": v for k, v in refs.items()},
            cache_executed_step=False,
            pre_execute_callback=selected if action == "evaluate" else None,
        )
    controller_id = controller.task.id
    if local and controller_queue:
        controller.task.set_packages(str(requirements))
        controller.task.set_script(
            repository=repo,
            commit=commit,
            branch="",
            working_dir=".",
            diff="",
            entry_point=f"-m pl_field_clearml pipeline {flow}",
        )
        print(
            json.dumps({"controller_id": controller_id, "queue": controller_queue}),
            flush=True,
        )
        controller.start(queue=controller_queue)
    else:
        controller.start_locally()
        if not controller.is_successful(fail_on_step_fail=not skipped):
            raise RuntimeError(f"pipeline failed: {controller_id}")
        if skipped:
            return {"controller_id": controller_id, "evaluate": "no eligible model"}
    return {"controller_id": controller_id}
