"""Templates for real workers. Controllers pass IDs, never arrays or rankings."""

import json
import re
from pathlib import Path

import pl_field
from clearml import Task
from clearml.automation import PipelineController
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from . import assets, operations

FLOWS = ("fit-evaluate", "predict-score")


def _check_release(repo, commit, requirements):
    if (
        not repo
        or not repo.strip()
        or not re.fullmatch("[0-9a-fA-F]{40}", commit or "")
        or not requirements
    ):
        raise ValueError(
            "provide --repo, --commit (full SHA) and --requirements for remote code"
        )
    if isinstance(requirements, Path):
        requirements = requirements.read_text(encoding="utf-8-sig")
    pins = {}
    for line in requirements.splitlines():
        line = line.partition("#")[0].strip()
        match = re.match(r"[\w.-]+", line)
        if not match or (name := canonicalize_name(match[0])) not in operations.VERSIONED_PACKAGES:
            continue
        spec = line[match.end() :].strip()
        if name in pins or not spec.startswith("=="):
            raise ValueError(f"pin {name} once with == in pip requirements")
        try:
            pins[name] = Version(spec[2:].strip())
        except InvalidVersion:
            raise ValueError(f"expected an exact pip version for {name}") from None
    if missing := set(operations.VERSIONED_PACKAGES) - pins.keys():
        raise ValueError(f"missing pip version pins for {sorted(missing)}")
    return repo, commit.lower(), pins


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
    task.set_parameters_as_dict(operations.task_settings(action, {}))
    return {"template_id": task.id, "operation": action}


def _check_template(action, base):
    # Task.get_script() omits version_num, diff and requirements in SDK 2.4.2.
    script = Task.get_task(task_id=base).data.script
    if not script or script.entry_point != f"-m pl_field_clearml run {action}":
        raise ValueError(f"expected a {action} base Task")
    if script.diff:
        raise ValueError(f"{action} template has uncommitted changes")
    return _check_release(
        script.repository, script.version_num, (script.requirements or {}).get("pip")
    )


def submit(action, base, queue, settings, name, override=None):
    config = operations.task_settings(action, settings)
    operations.validate(action, config["Inputs"])
    if bool(override) != (config["Inputs"].get("training_config") == "TrainingJSON"):
        raise ValueError("use --training-json with training_config=TrainingJSON")
    _check_template(action, base)
    if override:
        refs = config["Inputs"]
        dataset = assets.fetch_dataset(refs["dataset_id"])
        source = assets.input_file(dataset, refs["source_rel"], training=True)
        pl_field.check_training_override(source, override)
    job = Task.clone(source_task=base, name=name or f"pl-field {action}")
    job.set_parameters_as_dict(config)
    if override:
        job.set_configuration_object(
            name="TrainingJSON",
            config_type="json",
            config_text=override.read_text(encoding="utf-8"),
        )
    response = Task.enqueue(job, queue_name=queue)
    if not response or response.queued != 1:
        raise RuntimeError(f"enqueue not confirmed for Task {job.id}, check the queue")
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
    release = None
    if local and controller_queue:
        release = _check_release(repo, commit, requirements)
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
    skipped = None

    def selected(controller, node, params):
        # Only a validation winner permits requesting holdout labels.
        nonlocal skipped
        info = assets.fit_outputs(params["Inputs/fit_task_id"])
        if info.get("train_only"):
            skipped = "train_only"
        elif not info["selected"]:
            skipped = "no eligible model"
        return not skipped

    for action in (first, second):
        step = dict(spec[action])
        base = step.pop("template")
        queue = step.pop("queue")
        if not base or not queue:
            raise ValueError(f"{action} requires template and queue")
        current = _check_template(action, base)
        if release is not None and current != release:
            raise ValueError(f"{action} template does not match the workflow release")
        release = current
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
            return {"controller_id": controller_id, "evaluate": skipped}
    return {"controller_id": controller_id}
