"""Project core results into the ClearML UI. No metrics or rankings are recomputed."""

import json


def _unit(row):
    return row["unit"] or "unit unspecified"


def _physics(logger, group, cases):
    # Optional, empty regions have no residual. Never turn a missing value into zero.
    columns = ("status", "count", "relation", "unit", "rms", "max_abs", "violation_fraction",
               "measure_total", "measure_unit", "signed_integral")
    rows = [["case", "term", *columns]]
    for case, terms in cases:
        for name, values in terms.items():
            rows.append([case, name, *(values.get(key, "") for key in columns)])
    if len(rows) > 1:
        logger.report_table("Physics residuals", group, iteration=0, table_plot=rows)


def report(logger, action, summary, work):
    train_only = summary.get("train_only", False)
    new_inputs = summary.get("selection_inputs") == "new"
    if groups := summary.get("groups"):
        scope = " overall" if new_inputs else ""
        logger.report_text(f"Equal group weighting ({len(set(groups.values()))} groups{scope})")
    if reason := summary.get("selection_withheld"):
        logger.report_text(f"Selection withheld: {reason}")
    surface = summary.get("spec", summary).get("surface")
    if surface:
        logger.report_text(f"Surface (u, v) in world coordinates: origin [m] {surface['origin']}, "
                           f"basis {surface['basis']}")
        if "surface_checked" in summary:
            logger.report_text("Reference surface matched" if summary["surface_checked"]
                               else "Surface assumed for comparison only, excluded from independent results")
    if action in ("audit", "fit"):
        if train_only:
            logger.report_text("train_only: no validation or candidate selection")
        if repeats := summary.get("repeated_validation_inputs"):
            logger.report_text(f"Validation inputs also used for training ({len(repeats)}): {repeats[:20]}")
        if new_inputs:
            logger.report_text("Selection RMSE, RMSE limits and score use only validation inputs unseen in training. "
                               "Full metrics and individual coverage, observation and residual checks include repeats.")
        for label, model in summary["models"].items():
            if "volume_grid" in model:
                logger.report_text(f"{label}: surface sampled from volume grid {model['volume_grid']}")
    if action == "audit":
        for reason in summary.get("unmet", []):
            logger.report_text(f"Cannot meet selection limit: {reason}")
        signature = next(iter(summary["models"].values()), {}).get("signature", {})
        if sdf := signature.get("sdf"):
            logger.report_text(f"Supplied SDF {sdf['map']} [m], inside {sdf['inside']}, boundary {sdf['boundary']}")
        for name, info in summary.get("map_grids", {}).items():
            measure = f", {info['measure']}" if "measure" in info else ""
            for source in ("maps", "geometry"):
                if info.get(source):
                    logger.report_text(f"Inputs on {name} ({source}{measure}): {info[source]}")
        for key, shape in summary.items():
            if key.startswith("shape_"):
                axes = "v,u" if surface else ",".join(key.removeprefix("shape_"))
                logger.report_text(f"Grid {axes}: {shape} (first training case), targets: {summary['targets']}")
        ranges = [["candidate", "input", "train min", "train max", "projected"]]
        for label, model in summary["models"].items():
            for reason in model.get("unmet", ()):
                logger.report_text(f"{label}: {reason}")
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
        stage = "training" if train_only else "validation"
        columns = ["candidate", "kind", "training"]
        series = {"loss": "training/loss"}
        if train_only:
            columns.append("final epoch")
        else:
            logger.report_text(f"Validation selection: {summary['selected']}")
            if summary["selected"] is not None:
                # A lower point on the curve may have failed a required constraint.
                winner = summary["models"][summary["selected"]]
                logger.report_single_value("validation/selected_score", winner["score"])
            masks = summary.get("selection", {}).get("masks", {})
            series["score"] = "validation/score"
            columns.extend([
                "epoch", "quantity", "unit", "RMSE (all valid)", "selection region",
                "RMSE (new inputs)" if new_inputs else "RMSE (selection)",
                "scale", "validation score", "unmet conditions",
            ])
        records = [columns]
        for label, model in summary["models"].items():
            path = work / "run" / label / f"{stage}.json"
            trace = json.loads(path.read_bytes()) if path.is_file() else {}
            for item in trace.get("history", []):
                for key, title in series.items():
                    if item.get(key) is None:
                        continue
                    if "epoch" in item:
                        logger.report_scalar(title, label, item[key], item["epoch"])
                    else:
                        logger.report_single_value(f"{label}/{title}", item[key])
            if "epoch" in model:
                epoch_key = "final_epoch" if train_only else "best_epoch"
                logger.report_single_value(f"{label}/{epoch_key}", model["epoch"])
            candidate = [label, model["kind"], model.get("training", "unknown"), model.get("epoch", "")]
            if train_only:
                records.append(candidate)
                continue
            _physics(logger, f"validation/{label}",
                     ((case, row.get("physics", {})) for case, row in trace.get("cases", {}).items()))
            _metrics(logger, label, model["metrics"])
            _observations(logger, label, model.get("observation_errors", {}))
            for field, row in model.get("selection_metrics", model["metrics"]).items():
                mask = masks.get(field)
                if isinstance(mask, dict):
                    region = f"truth: {mask['truth']}"
                else:
                    region = f"input: {mask}" if mask else "all valid"
                records.append([
                    *candidate, field, _unit(row),
                    model["metrics"][field]["rmse"], region, row["rmse"],
                    model.get("selection_scales", {}).get(field, "unknown"),
                    model["score"], ", ".join(model["unmet"]),
                ])
        logger.report_table("Candidates", stage, iteration=0, table_plot=records)
    if "model" in summary:
        if "volume_grid" in summary:
            logger.report_text(f"Surface sampled from volume grid {summary['volume_grid']}")
        selected = "skipped (train_only)" if train_only else summary.get("selected", "unknown")
        label = summary["model"]
        if train_only or ("selected" in summary and selected != label):
            label += " (exploratory)"
        logger.report_text(
            f"Model: {label}, validation selection: {selected}, "
            f"model.json: {summary.get('model_digest', 'unknown')}, "
            f"weights: {summary.get('weight_id', 'unknown')}"
        )
    if summary.get("physics_skipped"):
        logger.report_text("Physics residuals skipped when generating the predicted fields")
    if "metrics" in summary:
        _metrics(logger, action, summary["metrics"])
        _observations(logger, action, summary.get("observation_errors", {}))
    if "selection_metrics" in summary:
        logger.report_text(f"Validation scoring regions: {summary['selection_masks']}")
        _metrics(logger, f"{action}/selection", summary["selection_metrics"])
        if "independent_selection_metrics" in summary:
            _metrics(logger, f"{action}/independent/selection", summary["independent_selection_metrics"])
    if "new_input_selection_metrics" in summary:
        source = "new" if action == "evaluate" else "independent/new"
        _metrics(logger, f"{action}/{source}/selection", summary["new_input_selection_metrics"])
    if action == "evaluate":
        if "input_history" in summary:
            logger.report_text(f"Held-out input history: {summary['input_history']}")
            _metrics(logger, f"{action}/new", summary["new_input_metrics"])
    if "cases" in summary:
        logger.report_single_value(f"{action}/cases", len(summary["cases"]))
    if action == "measure":
        _physics(logger, action, summary.get("physics", {}).items())
        rows = [["case", "observation", "unit", "complete", "sample shape"]]
        for case, observations in summary["cases"].items():
            for name, item in observations.items():
                shape = " × ".join(map(str, item.get("shape", ())))
                rows.append([case, name, _unit(item), item["complete"], shape])
        if len(rows) > 1:
            logger.report_table("Measurements", action, iteration=0, table_plot=rows)
    if "unmatched" in summary:
        logger.report_single_value("score/unmatched", len(summary["unmatched"]))
        logger.report_text(f"Unmatched cases: {summary['unmatched'][:20]} (first 20)")
    if "provenance" in summary:
        rows = [["case", "reference status", "source", "input history", "units checked"]]
        for case, origin in summary["provenance"].items():
            rows.append([case, origin["status"], origin.get("source", ""), origin.get("input_history", "unverified"),
                         origin.get("units_checked", "unknown")])
        logger.report_table("References", action, iteration=0, table_plot=rows)
        logger.report_text("Unfiltered comparisons include all matched references.")
    if "independent_metrics" in summary:
        if "matched_cases" in summary:
            logger.report_text(f"Independent references: {summary['independent_cases']} / {summary['matched_cases']} matched")
        _metrics(logger, f"{action}/independent", summary["independent_metrics"])
        if "independent_input_history" in summary:
            logger.report_text(f"Independent references by input history: {summary['independent_input_history']}")
            _metrics(logger, f"{action}/independent/new", summary["new_input_metrics"])
        _observations(logger, f"{action}/independent", summary.get("independent_observation_errors", {}))
    if action in ("search", "confirm"):
        rows = [["candidate", "cannot revert alone", "joint input changed", "identifiable"]]
        hidden_loads = [["candidate", "indistinguishable loads"]]
        for candidate in summary["candidates"]:
            if hidden := candidate.get("indistinguishable_loads"):
                hidden_loads.append([candidate["id"], ", ".join(hidden)])
            if blocked := candidate.get("individual_unavailable"):
                changed = candidate.get("joint_input_changed")
                rows.append([candidate["id"], ", ".join(blocked),
                             "unknown" if changed is None else changed, candidate["identifiable"]])
        if len(rows) > 1:
            logger.report_table("Linked changes", action, iteration=0, table_plot=rows)
        if len(hidden_loads) > 1:
            logger.report_table("Indistinguishable changes", action, iteration=0, table_plot=hidden_loads)
    if action == "confirm":
        logger.report_text(f"Comparison criteria: {summary.get('criteria_source', 'unknown')}")
        logger.report_single_value("confirm/incomplete", summary["incomplete"])
        for status, count in summary.get("confirmation_counts", {}).items():
            logger.report_single_value(f"confirm/confirmation/{status}", count)
        for status, count in summary.get("predicted_counts", {}).items():
            logger.report_single_value(f"confirm/predicted/{status}", count)
        deltas = [["case", "criterion", "unit", "model input changed", "predicted Δ", "reference Δ", "Δ error"]]
        for candidate in summary["candidates"]:
            for case, points in candidate.get("loads", {}).items():
                for name, point in points.items():
                    if "delta_error" in point:
                        deltas.append([case, name, _unit(point), candidate.get("model_input_changed", "unknown"),
                                       point["predicted_delta"], point["delta"], point["delta_error"]])
        if len(deltas) > 1:
            logger.report_table("Changes from baseline", action, iteration=0, table_plot=deltas)
        independent = summary.get("independent_comparison", {})
        if independent:
            logger.report_text(f"Independent best: {independent['best']}, front: {independent['front']}")
        for group, counts in (
            ("confirm", summary), ("confirm/physical", summary.get("physical_comparison")),
            ("confirm/independent", independent),
            ("confirm/independent/physical", independent.get("physical_comparison")),
        ):
            if counts:
                for key in ("comparable", "predicted_feasible", "reference_feasible"):
                    if key in counts:  # Earlier comparisons omit the two denominators.
                        logger.report_single_value(f"{group}/{key}", counts[key])
                for key in ("false_accepts", "missed"):
                    logger.report_single_value(f"{group}/{key}", len(counts[key]))
    result = summary.get("design", summary)
    for key, count in result.get("counts", {}).items():
        logger.report_single_value(f"{action}/{key}", count)
    if train_only and result.get("stage") == "design":
        logger.report_text("train_only: predicted designs are unranked. Check feasibility and independent references.")
    elif "best" in result:
        group = "All matched references" if action == "confirm" else action
        logger.report_text(f"{group} best: {result['best']}, front: {result['front']}")
    if action in ("predict", "evaluate", "features"):
        first = summary["cases"][0]
        timing = ("steady" if first.get("timed") is False
                  else f"times [s]: {first['times'][:20]} (first 20)")
        logger.report_text(f"Example: {first['id']}, {timing}")
        if action == "features":
            logger.report_text(f"Features: {first['features']}")
        else:
            _physics(logger, action, ((row["id"], row.get("physics", {})) for row in summary["cases"]))
            logger.report_text(f"Units: {summary['spec']['targets']}")
            outside = [
                (row["id"], row["outside"])
                for row in summary["cases"]
                if row["outside"]
            ]
            logger.report_single_value(f"{action}/outside", len(outside))
            if outside:
                logger.report_text(f"Outside training range: {outside[:20]} (first 20)")


def _observations(logger, group, errors):
    for name, row in errors.items():
        logger.report_text(
            f"{group}/{name}: max absolute error {row['max_abs']} [{_unit(row)}], "
            f"incomplete cases: {row['incomplete']}"
        )


def _metrics(logger, group, metrics):
    for field, row in metrics.items():
        logger.report_single_value(f"{group}/{field}/cases", row["cases"])
        if row.get("omitted_cases") or row.get("missing_cases"):
            logger.report_text(f"{group}/{field}: {row.get('omitted_cases', 0)} absent, "
                               f"{row.get('missing_cases', 0)} entirely missing inside requested domain")
        if row.get("coverage") is not None:
            logger.report_single_value(f"{group}/{field}/coverage", row["coverage"])
        for key in ("rmse", "mae", "max_abs"):
            if row[key] is None:
                continue
            logger.report_single_value(
                f"{group}/{field}/{key} [{_unit(row)}]", row[key]
            )
