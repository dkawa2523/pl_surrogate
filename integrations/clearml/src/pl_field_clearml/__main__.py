"""CLI for running pl-field from immutable ClearML inputs and exporting portable results."""

import argparse
import json
import shutil
from pathlib import Path

from clearml import Task

from . import assets, operations, pipelines, worker

FILE_RESULTS = ("outputs", "effective_input")


def _release(parser):
    parser.add_argument("--repo", help="Git repository URL, without credentials")
    parser.add_argument("--commit", help="full Git commit SHA")
    parser.add_argument(
        "--requirements", type=Path, help="locked Agent Python requirements"
    )


def _parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", default="pl-field", help="ClearML project")
    sub = p.add_subparsers(dest="command", required=True)
    for key, about in {
        "dataset": "register one dedicated input directory",
        "training-data": "register a training JSON and separate its holdout labels",
        "import-model": "register a complete local run without retraining",
    }.items():
        q = sub.add_parser(key, help=about)
        q.add_argument("path", type=Path)
        q.add_argument("--name", required=True)
        q.add_argument("--output-uri", help="shared storage destination")
        if key == "training-data":
            q.add_argument("--test-project")
            q.add_argument("--test-output-uri")
    for kind in ("model", "result", "dataset"):
        q = sub.add_parser(
            f"export-{kind}", help=f"download a portable {kind} to a new folder"
        )
        q.add_argument("id", help="Task ID" if kind == "result" else f"{kind} ID")
        if kind == "result":
            q.add_argument(
                "key", choices=["training", "validation", *FILE_RESULTS, *operations.RESULTS.values()]
            )
        q.add_argument("-o", "--out", type=Path, required=True)
    for key, about in {
        "run": "execute on this machine, recording a new Task",
        "template": "create a draft Agent task pinned to a release",
        "submit": "clone an operation template, configure and enqueue",
    }.items():
        q = sub.add_parser(key, help=about)
        q.add_argument("action", choices=operations.KINDS)
        q.add_argument("--name")
        if key == "template":
            _release(q)
            continue
        if key == "submit":
            q.add_argument("--template", required=True)
            q.add_argument("--queue", required=True)
        else:
            q.add_argument("--output-uri")
            q.add_argument(
                "--work",
                type=Path,
                help="keep the local run in a new private directory",
            )
        q.add_argument(
            "settings",
            type=Path,
            nargs="?" if key == "run" else None,
            help="Task settings JSON with Inputs and optional Runtime",
        )
        q.add_argument(
            "--training-json",
            type=Path,
            help="explicit replacement training JSON for fit",
        )
    q = sub.add_parser(
        "pipeline", help="launch remote child tasks from verified templates"
    )
    q.add_argument("flow", choices=pipelines.FLOWS)
    q.add_argument("settings", type=Path, nargs="?", help="workflow JSON")
    q.add_argument(
        "--controller-queue",
        help="run controller remotely, requires Git and requirements",
    )
    _release(q)
    return p


def main():
    parser = _parser()
    args = parser.parse_args()
    cmd = args.command
    if Task.is_offline():
        parser.error(
            "This integration requires ClearML Server. Use pl-field for local operation."
        )
    if cmd == "dataset":
        receipt = {
            "dataset_id": assets.register_dataset(
                args.path, args.project, args.name, output_uri=args.output_uri
            )
        }
    elif cmd == "training-data":
        receipt = assets.register_training(
            args.path,
            args.project,
            args.name,
            output_uri=args.output_uri,
            test_project=args.test_project,
            test_output_uri=args.test_output_uri,
        )
    elif cmd == "import-model":
        receipt = worker.run(
            cmd,
            {},
            project=args.project,
            name=args.name,
            local_model=args.path,
            output_uri=args.output_uri,
        )
    elif cmd in ("export-model", "export-result", "export-dataset"):
        if cmd == "export-model":
            source = assets.fetch_model(None, args.id)
        elif cmd == "export-dataset":
            source = assets.fetch_dataset(args.id)
        else:
            source = assets.fetch_result(args.id, args.key)
        if cmd == "export-result" and args.key in FILE_RESULTS:
            args.out.mkdir(parents=True)
            shutil.copyfile(source, args.out / f"{args.key}.json")
        else:
            shutil.copytree(source, args.out)
        receipt = {"path": str(args.out), "id": args.id}
    elif cmd == "template":
        receipt = pipelines.template(
            args.action,
            args.project,
            args.name,
            args.repo,
            args.commit,
            args.requirements,
        )
    else:
        settings = {}
        if Task.running_locally() or cmd == "submit":
            if args.settings is None:
                parser.error(f"{cmd} requires a settings JSON")
            settings = json.loads(args.settings.read_bytes())
        if cmd == "submit":
            receipt = pipelines.submit(
                args.action,
                args.template,
                args.queue,
                settings,
                args.name,
                args.training_json,
            )
        elif cmd == "run":
            receipt = worker.run(
                args.action,
                settings,
                project=args.project,
                name=args.name,
                output_uri=args.output_uri,
                work=args.work,
                override=args.training_json,
            )
        else:
            receipt = pipelines.pipeline(
                args.flow,
                settings,
                args.project,
                args.controller_queue,
                args.repo,
                args.commit,
                args.requirements,
            )
    print(json.dumps(receipt, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
