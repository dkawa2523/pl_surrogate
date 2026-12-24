"""Project core results into the ClearML UI. No metrics or rankings are recomputed."""

import json


def report(logger, action, summary, work):
    if action == "audit":
        logger.report_text(
            f"Grid y,x: {summary['shape_yx']}, targets: {summary['targets']}"
        )
        ranges = [["candidate", "input", "train min", "train max"]]
        for label, model in summary["models"].items():
            ranges.extend(
                [label, key, lo, hi]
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
        records = [
            ["candidate", "kind", "epoch", "validation score", "unmet conditions"]
        ]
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
            records.append(
                [
                    label,
                    model["kind"],
                    model["epoch"],
                    model["score"],
                    ", ".join(model["unmet"]),
                ]
            )
        logger.report_table("Candidates", "validation", iteration=0, table_plot=records)
    if "metrics" in summary:
        _metrics(logger, action, summary["metrics"])
    if "cases" in summary:
        logger.report_single_value(f"{action}/cases", len(summary["cases"]))
    if "unmatched" in summary:
        logger.report_single_value("score/unmatched", len(summary["unmatched"]))
        logger.report_text(f"Unmatched cases: {summary['unmatched'][:20]} (first 20)")
    if action == "confirm":
        for key in ("comparable", "incomplete"):
            logger.report_single_value(f"confirm/{key}", summary[key])
        for key in ("false_accepts", "missed"):
            logger.report_single_value(f"confirm/{key}", len(summary[key]))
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
            logger.report_text(
                f"Model: {summary['model']}, weights: {summary['weight_id']}, units: {summary['spec']['targets']}"
            )
            outside = [
                (row["id"], row["outside"])
                for row in summary["cases"]
                if row["outside"]
            ]
            logger.report_single_value(f"{action}/outside", len(outside))
            if outside:
                logger.report_text(f"Outside training range: {outside[:20]} (first 20)")


def _metrics(logger, group, metrics):
    for field, row in metrics.items():
        for key in ("rmse", "mae", "max_abs"):
            logger.report_single_value(
                f"{group}/{field}/{key} [{row['unit']}]", row[key]
            )
