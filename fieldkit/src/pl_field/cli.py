"""Command-line operations share the same public Python functions."""

import argparse
import json
from pathlib import Path

import torch

import pl_field

from .data import load, save
from .results import model_source


def _parser():
    p = argparse.ArgumentParser(description="Learn, inspect and design physical fields on 1D, 2D and 3D grids.")
    p.add_argument("--threads", type=int, default=1, help="Torch CPU threads (default 1)")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("models", help="list available predictors")
    for action, help_text in {
        "features": "export raw inputs from a case or training definition without reading teacher files",
        "audit": "check training/validation inputs without opening test labels",
        "fit": "train candidates and select by validation unless train_only is true in the task JSON",
        "cv": "compare settings or assess a selection procedure on explicit development folds",
        "predict": "predict new cases",
        "evaluate": "evaluate the validation winner on held-out cases in the original training JSON",
        "measure": "measure profiles, integrals and residuals on saved or external fields",
        "score": "compare saved predictions against paired reference cases",
        "search": "compare designs across loads, rank only with the validation winner. "
        "Set physics to [] to skip residual checks",
        "confirm": "reassess designs and distinguish independent evidence from other matches",
        "plot": "render a physical frame to PNG",
        "brief": "prepare a local question and selected evidence for optional advice",
    }.items():
        q = sub.add_parser(action, help=help_text, description=help_text)
        if action in {"predict", "evaluate", "search"}:
            q.add_argument("run", type=Path)
            q.add_argument(
                "--model",
                help="validation winner only"
                if action == "evaluate"
                else "candidate label, required for train_only or when validation chose no winner",
            )
        if action in {"score", "confirm", "plot", "measure"}:
            q.add_argument("results", type=Path)
        if action == "plot":
            q.add_argument("--field", required=True)
            q.add_argument("--case", required=True)
            q.add_argument("--frame", type=int, default=0, help="zero-based saved frame")
            q.add_argument("--axis", choices=list("xyz"), help="normal axis of the 3D cut")
            q.add_argument("--at", type=float, help="position along the normal axis [m]")
        else:
            q.add_argument("source", type=Path, help="JSON input")
        if action == "cv":
            q.add_argument("plan", type=Path, help="JSON with mode, folds and optional average")
        if action == "brief":
            q.add_argument("--question", required=True)
        if action != "audit":
            q.add_argument(
                "-o",
                "--out",
                type=Path,
                required=True,
                help="new output directory (plot/brief: new file)",
            )
    return p


def main():
    parser = _parser()
    a = parser.parse_args()
    if a.threads < 1:
        parser.error("positive --threads required")
    torch.set_num_threads(a.threads)
    try:
        if a.action == "models":
            from .models import MODELS

            result = MODELS
        elif a.action == "audit":
            result = pl_field.audit(a.source)
        elif a.action == "features":
            report = pl_field.features(a.source, a.out)
            result = {"cases": len(report["cases"]), "index": str(a.out / "index.json")}
        elif a.action == "fit":
            result = pl_field.fit(a.source, a.out)
        elif a.action == "cv":
            summary = pl_field.cross_validate(a.source, a.plan, a.out)
            result = {k: summary[k] for k in ("mode", "average", "results", "recommended") if k in summary}
            result["selection_average"] = summary["selection"].get("average", "case")
            result["summary"] = str(a.out / "summary.json")
        elif a.action in {"predict", "evaluate"}:
            report = pl_field.run_prediction(a.run, a.source, a.out, model=a.model, test=a.action == "evaluate")
            result = {
                "stage": report["stage"],
                **model_source(report),
                "cases": len(report["cases"]),
                "metrics": report.get("metrics"),
                "index": str(a.out / "index.json"),
            }
            for key in (
                "average",
                "observation_errors",
                "selection_masks",
                "selection_metrics",
                "input_history",
                "new_input_metrics",
                "new_input_selection_metrics",
            ):
                if key in report:
                    result[key] = report[key]
        elif a.action == "measure":
            report = pl_field.measure(a.results, a.source, a.out)
            result = {
                **model_source(report),
                "cases": len(report["cases"]),
                "summary": str(a.out / "summary.json"),
            }
        elif a.action == "score":
            result = pl_field.score(a.results, a.source, a.out)
        elif a.action in {"search", "confirm"}:
            report = (
                pl_field.search(a.run, a.source, a.out, model=a.model)
                if a.action == "search"
                else pl_field.confirm(a.results, a.source, a.out)
            )
            result = {k: v for k, v in report.items() if k not in {"candidates", "errors", "provenance"}}
        elif a.action == "brief":
            if a.out.exists():
                raise FileExistsError(a.out)
            save(a.out, pl_field.briefing(load(a.source), a.question))
            result = {"briefing": str(a.out)}
        else:
            pl_field.plot(a.results, a.field, a.case, a.frame, a.out, axis=a.axis, at=a.at)
            result = {"plot": str(a.out)}
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except (
        ValueError,
        TypeError,
        OSError,
        KeyError,
        RuntimeError,
        IndexError,
        ArithmeticError,
    ) as exc:
        parser.error(f"{a.action}: {type(exc).__name__}: {exc}")
