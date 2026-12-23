"""Command-line entry points for Plasma Surrogate."""

from __future__ import annotations

import argparse
import json


def _run_task(args: argparse.Namespace) -> int:
    from plasma_surrogate.core.artifact_store import dumps_json
    from plasma_surrogate.pipeline.workflows import execute

    result = execute(args.command, args.config)
    print(dumps_json(result, indent=2))
    return int(result.get("status") in {"invalid", "failed"})


def _list_models(args: argparse.Namespace) -> int:
    from dataclasses import asdict
    from plasma_surrogate.core.model_specs import MODEL_SPECS

    rows = [asdict(spec) for spec in MODEL_SPECS.values()]
    if args.json:
        print(json.dumps(rows, indent=2, allow_nan=False))
    else:
        print("Model                          Input                              Backend   Prediction     Status")
        for row in rows:
            print(f"{row['name']:<30} {','.join(row['supported_input_modes']):<34} "
                  f"{row['backend']:<9} {row['prediction_inputs']:<14} {row['product_status']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="plasma_surrogate")
    sub = p.add_subparsers(dest="command", required=True)

    models = sub.add_parser("models", help="List model capabilities and input requirements")
    models.add_argument("--json", action="store_true", help="Emit the capability records as JSON")
    models.set_defaults(func=_list_models)

    from plasma_surrogate.pipeline.workflows import OPERATIONS
    for name in (*OPERATIONS, "run"):
        command = sub.add_parser(name)
        command.add_argument("--config", required=True, help="Path to the YAML configuration")
        command.set_defaults(func=_run_task)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
