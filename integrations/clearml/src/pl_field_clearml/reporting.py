"""Project core results into the ClearML UI. No metrics or rankings are recomputed."""

import json


def report(logger, action, summary, work):
    if action == "audit":
        logger.report_text(
            f"Grid y,x: {summary['shape_yx']}, targets: {summary['targets']}"
        )
        ranges = [["candidate", "input", "train min", "train max", "projected"]]
        for label, model in summary["models"].items():
            projected = model.get("projected")
            ranges.extend(
                [label, key, lo, hi, key in projected if projected is not None else "unknown"]
                for key, lo, hi in zip(
                    model["range_order"],
                    model["training_min"],
                    model["training_max"],
                    strict=True,
                )
            )
        if len(ranges) > 1:
            logger.report_table(
                "Training ranges", "audit", iteration=0, table_plot=ranges
            )
    if action == "fit":
        logger.report_text(f"Validation selection: {summary['selected']}")
        masks = summary.get("selection", {}).get("masks", {})
        records = [[
            "candidate", "kind", "epoch", "field", "unit", "RMSE (all valid)",
            "selection region", "RMSE (selection)", "scale", "validation score", "unmet conditions",
        ]]
        for label, model in summary["models"].items():
            trace = json.loads((work / "run" / label / "validation.json").read_bytes())
            for item in trace["history"]:
                for key, title in (
                    ("score", "validation/score"),
                    ("loss", "training/loss"),
                ):
                    logger.report_scalar(title, label, item[key], item["epoch"])
            logger.report_single_value(f"{label}/best_epoch", model["epoch"])
            _metrics(logger, label, model["metrics"])
            _observations(logger, label, model)
            for field, row in model.get("selection_metrics", model["metrics"]).items():
                mask = masks.get(field)
                if isinstance(mask, dict):
                    region = f"truth: {mask['truth']}"
                else:
                    region = f"input: {mask}" if mask else "all valid"
                records.append([
                    label, model["kind"], model["epoch"], field, row["unit"],
                    model["metrics"][field]["rmse"], region, row["rmse"],
                    model.get("selection_scales", {}).get(field, "unknown"),
                    model["score"], ", ".join(model["unmet"]),
                ])
        logger.report_table("Candidates", "validation", iteration=0, table_plot=records)
    if "model" in summary:
        selected = summary.get("selected", "unknown")
        label = summary["model"]
        if "selected" in summary and selected != label:
            label += " (exploratory)"
        logger.report_text(
            f"Model: {label}, validation selection: {selected}, "
            f"model.json: {summary.get('model_digest', 'unknown')}, "
            f"weights: {summary.get('weight_id', 'unknown')}"
        )
    if "metrics" in summary:
        _metrics(logger, action, summary["metrics"])
        _observations(logger, action, summary)
    if "cases" in summary:
        logger.report_single_value(f"{action}/cases", len(summary["cases"]))
    if "unmatched" in summary:
        logger.report_single_value("score/unmatched", len(summary["unmatched"]))
        logger.report_text(f"Unmatched cases: {summary['unmatched'][:20]} (first 20)")
    if action == "confirm":
        logger.report_text(f"Comparison criteria: {summary.get('criteria_source', 'unknown')}")
        logger.report_single_value("confirm/incomplete", summary["incomplete"])
        for group, counts in (
            ("confirm", summary), ("confirm/physical", summary.get("physical_comparison"))
        ):
            if counts is not None:
                logger.report_single_value(f"{group}/comparable", counts["comparable"])
                for key in ("false_accepts", "missed"):
                    logger.report_single_value(f"{group}/{key}", len(counts[key]))
    if "counts" in summary:
        for key, count in summary["counts"].items():
            logger.report_single_value(f"{action}/{key}", count)
    if "best" in summary:
        logger.report_text(
            f"{action} best: {summary['best']}, front: {summary['front']}"
        )
    if action in ("predict", "evaluate", "features"):
        first = summary["cases"][0]
        logger.report_text(
            f"Example: {first['id']}, times [s]: {first['times'][:20]} (first 20)"
        )
        if action == "features":
            logger.report_text(f"Features: {first['features']}")
        else:
            logger.report_text(f"Units: {summary['spec']['targets']}")
            outside = [
                (row["id"], row["outside"])
                for row in summary["cases"]
                if row["outside"]
            ]
            logger.report_single_value(f"{action}/outside", len(outside))
            if outside:
                logger.report_text(f"Outside training range: {outside[:20]} (first 20)")


def _observations(logger, group, result):
    for name, row in result.get("observation_errors", {}).items():
        logger.report_text(
            f"{group}/{name}: max absolute error {row['max_abs']} [{row['unit']}], "
            f"incomplete cases: {row['incomplete']}"
        )


def _metrics(logger, group, metrics):
    for field, row in metrics.items():
        for key in ("rmse", "mae", "max_abs"):
            logger.report_single_value(
                f"{group}/{field}/{key} [{row['unit']}]", row[key]
            )
