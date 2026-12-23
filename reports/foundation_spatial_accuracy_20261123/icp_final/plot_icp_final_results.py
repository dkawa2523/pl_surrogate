"""Compare saved ICP evaluations and their train-only physical-field mean.

This producer reads saved results only. It neither fits nor loads a numerical
model. Mean-reference metrics use the exact saved evaluation helper and the
training numerical source associated with those results.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


COHORTS = ("old75", "geometry10", "mixed30", "controls50")
TARGETS = ("ne", "ni", "Te", "phi")
METHODS = ("POD_table", "FFNO_SDF", "train_mean")
LABELS = {"old75": "Known regression", "geometry10": "New geometry / center",
          "mixed30": "New geometry + operation OOD", "controls50": "Known-shape controls"}


def digest(path: Path) -> str:
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def saved_helper(lane_root: Path) -> tuple[Path, Path]:
    source = lane_root.parent / "evaluation_source"
    request = json.loads((source / "execution_request.json").read_text(encoding="utf-8"))
    training_path = Path(request["training_request"])
    if digest(training_path) != request["training_request_sha256"]:
        raise ValueError("Training execution request differs from the saved evaluation")
    training = json.loads(training_path.read_text(encoding="utf-8"))
    helper = source / "spatial_evaluation.py"
    if digest(helper) != request["evaluation_source_sha256"][str(helper)]:
        raise ValueError("Saved physical evaluation helper changed")
    return helper, Path(training["snapshot"]) / "src"


def aggregate(rows: list[dict], *, cohort: str, target: str, method: str,
              units: str, floor_applicable: bool) -> dict:
    if not rows:
        raise ValueError(f"No saved case measurements for {cohort}/{target}/{method}")
    result = {"cohort": cohort, "target": target, "method": method, "units": units, "case_count": len(rows)}
    for source, name in (("rmse", "rmse"), ("relative_rmse", "relative_rmse"),
                         ("gradient_relative_l2", "gradient_relative_l2")):
        values = [float(row[source]) for row in rows if row[source] is not None]
        if source != "gradient_relative_l2" and len(values) != len(rows):
            raise ValueError("Required saved RMSE is unavailable")
        if values and (not np.isfinite(values).all() or min(values) < 0):
            raise ValueError("Invalid saved case measurement")
        result[f"{name}_mean"] = float(np.mean(values)) if values else None
        result[f"{name}_p90"] = float(np.percentile(values, 90)) if values else None
        result[f"{name}_worst"] = float(np.max(values)) if values else None
    result.update(
        gradient_available_cases=sum(row["gradient_relative_l2"] is not None for row in rows),
        gradient_unavailable_reasons=dict(Counter(row["gradient_unavailable_reason"] for row in rows
                                                  if row["gradient_relative_l2"] is None)),
        negative_fraction_mean=float(np.mean([row["negative_fraction"] for row in rows])),
        negative_fraction_worst=float(max(row["negative_fraction"] for row in rows)),
        negative_points_total=sum(int(round(row["negative_fraction"] * row["n_points"])) for row in rows),
        measured_points_total=sum(int(row["n_points"]) for row in rows),
        floor_hit_count=sum(int(row["floor_hit_count"]) for row in rows) if floor_applicable else None,
        floor_status="saved_value_transform_floor" if floor_applicable else "not_applicable_no_value_transform",
        pred_min=float(min(row["pred_min"] for row in rows)),
        positivity_expected=bool(rows[0].get("positivity_expected", target in {"ne", "ni", "Te"})),
    )
    return result


def ratio(numerator: float | None, denominator: float | None) -> tuple[float | None, str]:
    if numerator is None or denominator is None:
        return None, "unavailable_measurement"
    if denominator == 0:
        return None, "zero_train_mean_error"
    return float(numerator / denominator), ""


def comparison_plot(rows: list[dict], output: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = ("#2864b4", "#e58b2a", "#7a7a7a")
    fig, axes = plt.subplots(4, 4, figsize=(16, 12.5), constrained_layout=True)
    definitions = {}
    for row_i, cohort in enumerate(COHORTS):
        for col_i, target in enumerate(TARGETS):
            selected = [next(row for row in rows if row["cohort"] == cohort and row["target"] == target
                             and row["method"] == method) for method in METHODS]
            values = [100 * row["relative_rmse_mean"] for row in selected]
            ax = axes[row_i, col_i]
            logarithmic = min(values) > 0 and max(values) / min(values) >= 20
            if logarithmic:
                ax.set_yscale("log")
            ax.bar(np.arange(3), values, color=colors)
            for x, value in enumerate(values):
                ax.annotate(f"{value:.3g}", (x, value), ha="center", va="bottom", fontsize=9)
            ax.set_xticks([])
            ax.set_title(f"{target}: {LABELS[cohort]}\nn={selected[0]['case_count']}", fontsize=10)
            ax.set_ylabel("Case-mean relative RMSE [%]" + (" (log)" if logarithmic else ""), fontsize=9)
            ax.grid(axis="y", alpha=.22)
            definitions[f"{cohort}/{target}"] = {"axis": "log" if logarithmic else "linear", "values_percent": values}
    fig.legend([Patch(color=c) for c in colors], ["POD / table", "FFNO / spatial", "Train-only field mean"],
               loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.025))
    fig.suptitle("ICP: separate evaluation conditions; no pooled score or application tolerance", fontsize=14)
    path = output / "icp_method_comparison.png"
    fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)
    return {"file": str(path), "panels": definitions,
            "definition": "100 * mean_case(RMSE(pred,true) / RMS(true)) over the original declared domain",
            "zero_policy": "Exact zeros retained; a panel containing zero stays linear; no epsilon replacement"}


def center_plot(case: dict, output: Path, units: dict, coordinate_units: dict, components: list[str]) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.ticker import LogFormatterSciNotation, LogLocator

    fig, axes = plt.subplots(4, 5, figsize=(22, 15), constrained_layout=True)
    c, mask, metadata = case["coordinates"], case["mask"], {}
    for i, target in enumerate(TARGETS):
        truth, pod, sdf = (case[key][target] for key in ("truth", "pod", "sdf"))
        fields = (truth, pod, sdf)
        field_names = ("Truth", "POD_table", "FFNO_SDF")
        active = [np.asarray(field[mask], dtype=np.float64) for field in fields]
        rms = {name: float(np.sqrt(np.mean(values * values))) for name, values in zip(field_names, active)}
        rms_ratios = {name: rms[name] / rms["Truth"] if rms["Truth"] else None for name in field_names[1:]}
        lower, upper = min(float(values.min()) for values in active), max(float(values.max()) for values in active)
        actual_range = [lower, upper]
        all_positive = lower > 0
        rms_range_ratio = max(rms.values()) / min(rms.values()) if min(rms.values()) else None
        logarithmic = all_positive and rms_range_ratio is not None and rms_range_ratio >= 1000
        constant = lower == upper
        if constant:
            # Only expand a degenerate color scale; the saved/input fields are untouched.
            display_scale = abs(lower) or 1.0
            lower -= .01 * display_scale; upper += .01 * display_scale
        norm = LogNorm(vmin=lower, vmax=upper, clip=False) if logarithmic else Normalize(vmin=lower, vmax=upper, clip=False)
        peak = float(np.max(np.abs(truth[mask])))
        errors = tuple(100 * (np.asarray(field, dtype=np.float64) - truth) / peak for field in (pod, sdf)) if peak else (None, None)
        saturation = {name: float(np.mean(np.abs(error[mask]) > 10)) if error is not None else None
                      for name, error in zip(field_names[1:], errors)}
        panels = (*fields, *errors)
        titles = ("Truth", "POD / table", "FFNO / SDF", "POD signed error / truth peak [%]", "FFNO signed error / truth peak [%]")
        metadata[target] = {"units": units[target], "field_color_min": lower, "field_color_max": upper,
            "actual_shared_field_range": actual_range, "constant_shared_display_expanded": constant,
            "field_normalization": "log" if logarithmic else "linear",
            "field_normalization_rule": "Log only when all active Truth/POD/SDF values are positive and max RMS / min RMS >= 1000; otherwise linear",
            "all_fields_strictly_positive": all_positive, "max_rms_to_min_rms": rms_range_ratio,
            "raw_field_rms": rms, "model_rms_to_truth_rms": rms_ratios,
            "rms_ratio_unavailable_reason": "Truth RMS is zero" if not rms["Truth"] else None,
            "truth_absolute_peak": peak,
            "error_display_percent": [-10, 10],
            "error_unavailable_reason": "Truth absolute peak is zero" if not peak else None,
            "error_saturation_fraction": saturation,
            "field_saturation_fraction": {"POD_table": float(np.mean((pod[mask] < lower) | (pod[mask] > upper))),
                                           "FFNO_SDF": float(np.mean((sdf[mask] < lower) | (sdf[mask] > upper)))},
            "maximum_absolute_error": {"POD_table": float(np.max(np.abs(pod[mask] - truth[mask]))),
                                       "FFNO_SDF": float(np.max(np.abs(sdf[mask] - truth[mask])))}}
        for j, (field, title) in enumerate(zip(panels, titles)):
            ax = axes[i, j]
            if field is None:
                ax.set_title(f"{target}: {title}\nUnavailable: zero truth peak", fontsize=9)
                ax.set_axis_off()
                continue
            image = ax.pcolormesh(c[0], c[1], np.ma.array(field, mask=~mask), shading="auto",
                cmap="coolwarm" if j >= 3 else "viridis", norm=Normalize(-10, 10, clip=False) if j >= 3 else norm)
            if j < 3:
                details = f"RMS={rms[field_names[j]]:.3e} [{units[target]}]"
                if j:
                    value = rms_ratios[field_names[j]]
                    details += f"\nRMS / truth={value:.3e}; " if value is not None else "\nRMS / truth=N/A (zero RMS); "
                else:
                    details += "\n"
                title += f"\n{details}{'log' if logarithmic else 'linear'} scale"
            else:
                title += f"\nSaturated beyond ±10%: {100*saturation[field_names[j-2]]:.2f}% of domain"
            ax.set_title(f"{target}: {title}", fontsize=9)
            ax.set_xlabel(f"{components[0]} [{coordinate_units[components[0]]}]")
            ax.set_ylabel(f"{components[1]} [{coordinate_units[components[1]]}]")
            ax.set_aspect("equal")
            colorbar = fig.colorbar(image, ax=ax, shrink=.8)
            colorbar.set_label("Signed error / truth peak [%]" if j >= 3 else f"{units[target]} ({'log' if logarithmic else 'linear'})", fontsize=8)
            if j < 3 and logarithmic:
                colorbar.locator = LogLocator(base=10, numticks=6)
                colorbar.formatter = LogFormatterSciNotation(base=10)
                colorbar.update_ticks()
    fig.suptitle(f"First saved center case: {case['id']}\nSame coordinates/domain; shared actual field range; error saturation shown; predictions unchanged", fontsize=13)
    path = output / "icp_center_fields.png"
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return {"file": str(path), "case_id": case["id"], "selection": "First case in the saved geometry-center membership; no selection by prediction error",
            "error_normalization": "signed error / maximum absolute true value in the declared domain, not pointwise relative error", "targets": metadata}


def produce(table: Path, sdf: Path, reference: Path, output: Path) -> dict:
    table, sdf, reference, output = (p.resolve() for p in (table, sdf, reference, output))
    reference_json = reference if reference.is_file() else reference / "reference.json"
    ref = json.loads(reference_json.read_text(encoding="utf-8"))
    if ref["status"] != "train_only_physical_field_mean_ready":
        raise ValueError("Reference must be the explicit train-only physical-field mean")
    if len(ref["training_cases"]) != ref["training_case_count"] or len(set(ref["training_cases"])) != ref["training_case_count"]:
        raise ValueError("Reference training IDs are not distinct and complete")
    helper_path, numerical_source = saved_helper(table)
    sdf_helper, sdf_numerical_source = saved_helper(sdf)
    if digest(helper_path) != digest(sdf_helper):
        raise ValueError("Methods must use the same saved physical metric implementation")
    metric_module = Path("plasma_surrogate/eval/metrics.py")
    if digest(numerical_source / metric_module) != digest(sdf_numerical_source / metric_module):
        raise ValueError("The numerical RMSE definitions differ between method snapshots")
    sys.path.insert(0, str(numerical_source))
    spec = importlib.util.spec_from_file_location("_saved_icp_report_metrics", helper_path)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    import plasma_surrogate
    if not Path(plasma_surrogate.__file__).resolve().is_relative_to(numerical_source):
        raise RuntimeError("Run this report producer in a fresh Python process so its saved numerical source is used")
    physical_case_metrics = helper.physical_case_metrics
    from plasma_surrogate.eval.held_out import _payload_hash
    inputs = {str(path): digest(path) for path in (reference_json, helper_path, sdf_helper, numerical_source / metric_module,
                                                  sdf_numerical_source / metric_module, Path(__file__).resolve())}
    mean_path = Path(ref["artifacts"]["train_mean_fields"]["path"])
    geometry_path = Path(ref["artifacts"]["coordinates_and_domain"]["path"])
    for name, path in (("train_mean_fields", mean_path), ("coordinates_and_domain", geometry_path)):
        if digest(path) != ref["artifacts"][name]["sha256"]:
            raise ValueError(f"Reference artifact changed: {path}")
        inputs[str(path)] = digest(path)
    with np.load(mean_path, allow_pickle=False) as data:
        means = {key: data[key] for key in TARGETS}
    with np.load(geometry_path, allow_pickle=False) as data:
        reference_coordinates, reference_mask = data["coord_grid"], data["mask_plasma"] > .5
    names = ("icp_metrics.csv", "icp_metrics.json", "icp_method_comparison.png", "icp_center_fields.png", "summary.md", "icp_source_inputs.json", "plot_icp_final_results.py")
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in names):
        raise FileExistsError("Preserving existing ICP report outputs; use a fresh output directory")
    rows, counts, overlaps, center, reference_case_rows = [], {}, {}, None, []
    units = dict(ref["targets"])
    for cohort in COHORTS:
        files = {}
        summaries = {}
        for method, root in (("POD_table", table), ("FFNO_SDF", sdf)):
            folder = root / cohort
            summaries[method] = json.loads((folder / "spatial_summary.json").read_text(encoding="utf-8"))
            files[method] = {key: folder / name for key, name in (("summary", "spatial_summary.json"),
                ("pairs", "test_predictions.npz"), ("coordinates", "coordinates.npz"))}
            for path in files[method].values():
                inputs[str(path)] = digest(path)
        a, b = summaries["POD_table"], summaries["FFNO_SDF"]
        if a["coordinate_units"] != b["coordinate_units"] or a["coordinate_units"] != ref["coordinate_units"]:
            raise ValueError(f"{cohort}: coordinate units differ")
        if a["coordinate_components"] != b["coordinate_components"] or a["coordinate_components"] != ref["coordinate_components"]:
            raise ValueError(f"{cohort}: coordinate components differ")
        with np.load(files["POD_table"]["pairs"], allow_pickle=False) as za, np.load(files["FFNO_SDF"]["pairs"], allow_pickle=False) as zb, \
                np.load(files["POD_table"]["coordinates"], allow_pickle=False) as ca, np.load(files["FFNO_SDF"]["coordinates"], allow_pickle=False) as cb:
            ids = za["case_ids"].tolist()
            if set(za["targets"].tolist()) != set(TARGETS) or set(zb["targets"].tolist()) != set(TARGETS):
                raise ValueError(f"{cohort}: this report requires all four declared ICP targets")
            for archive in (za, zb):
                payload = {key: archive[key] for key in archive.files if key != "payload_hash"}
                if _payload_hash(payload) != str(archive["payload_hash"].item()):
                    raise ValueError(f"{cohort}: saved pair payload hash does not match its contents")
                del payload
            if ids != zb["case_ids"].tolist() or ids != ca["case_ids"].tolist() or ids != cb["case_ids"].tolist() or not ids:
                raise ValueError(f"{cohort}: saved case order differs")
            if ids != a["case_ids"] or ids != b["case_ids"] or len(set(ids)) != len(ids):
                raise ValueError(f"{cohort}: summary case IDs differ")
            overlaps[cohort] = len(set(ids) & set(ref["training_cases"]))
            if cohort != "controls50" and overlaps[cohort]:
                raise ValueError(f"{cohort}: evaluation IDs overlap reference training cases")
            ma, mb = za["mask_plasma"], zb["mask_plasma"]
            coordinates, distance = ca["coord_grid"], ca["distance_any"]
            if not np.array_equal(ma, mb) or not np.array_equal(coordinates, cb["coord_grid"]) or not np.array_equal(distance, cb["distance_any"]):
                raise ValueError(f"{cohort}: coordinates/domain/distance differ")
            masks = ma > .5
            if not np.array_equal(masks, np.broadcast_to(reference_mask, masks.shape)):
                raise ValueError(f"{cohort}: reference domain differs")
            if not np.array_equal(coordinates, np.broadcast_to(reference_coordinates.astype(coordinates.dtype), coordinates.shape)):
                raise ValueError(f"{cohort}: reference grid differs after saved coordinate precision")
            counts[cohort] = len(ids)
            if cohort == "geometry10":
                center = {"id": ids[0], "mask": masks[0].copy(), "coordinates": coordinates[0].copy(),
                          "truth": {}, "pod": {}, "sdf": {}}
            for target in TARGETS:
                if a["per_target"][target]["units"] != units[target] or b["per_target"][target]["units"] != units[target]:
                    raise ValueError(f"{cohort}/{target}: target units differ")
                ia, ib = za["targets"].tolist().index(target), zb["targets"].tolist().index(target)
                truth, other_truth = za[f"true_{ia}"], zb[f"true_{ib}"]
                if not np.array_equal(truth, other_truth):
                    raise ValueError(f"{cohort}/{target}: saved teachers differ")
                method_rows = {method: [row for row in summary["case_rows"] if row["target"] == target]
                               for method, summary in summaries.items()}
                for method, measured in method_rows.items():
                    if [row["case_id"] for row in measured] != ids:
                        raise ValueError(f"{cohort}/{target}/{method}: case measurements differ")
                mean_rows = []
                for index, case_id in enumerate(ids):
                    measured = physical_case_metrics(truth[index, 0], means[target], masks[index], coordinates[index], distance[index])
                    measured.update(case_id=case_id, cohort=cohort, target=target, units=units[target], floor_hit_count=None)
                    if any(measured["boundary_points"] != method_rows[method][index]["boundary_points"] for method in METHODS[:2]):
                        raise ValueError(f"{cohort}/{target}: reference boundary band differs")
                    mean_rows.append(measured)
                reference_case_rows.extend(mean_rows)
                for method in METHODS[:2]:
                    measured = method_rows[method]
                    rows.append(aggregate(measured, cohort=cohort, target=target, method=method, units=units[target],
                                          floor_applicable=any(row.get("floor_value") is not None for row in measured)))
                rows.append(aggregate(mean_rows, cohort=cohort, target=target, method="train_mean", units=units[target], floor_applicable=False))
                if cohort == "geometry10":
                    center["truth"][target] = truth[0, 0].copy()
                    center["pod"][target] = za[f"pred_{ia}"][0, 0].copy()
                    center["sdf"][target] = zb[f"pred_{ib}"][0, 0].copy()
        print(f"Compared saved {cohort}: {counts[cohort]} cases, four targets; train mean reused", flush=True)
    for row in rows:
        baseline = next(r for r in rows if r["cohort"] == row["cohort"] and r["target"] == row["target"] and r["method"] == "train_mean")
        for key in ("rmse_mean", "relative_rmse_mean", "gradient_relative_l2_mean"):
            value, reason = ratio(row[key], baseline[key])
            row[f"ratio_{key}_to_train_mean"] = value
            row[f"ratio_{key}_unavailable_reason"] = reason
    with (output / "icp_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        header = [key for key in rows[0] if key != "gradient_unavailable_reasons"]
        writer = csv.DictWriter(stream, fieldnames=header, extrasaction="ignore"); writer.writeheader(); writer.writerows(rows)
    figure_summary = comparison_plot(rows, output)
    center_summary = center_plot(center, output, units, ref["coordinate_units"], ref["coordinate_components"])
    result = {"status": "completed_descriptive_comparison", "cohort_case_counts": counts,
              "cohort_training_id_overlap": overlaps,
              "application_accuracy_acceptance": "not_defined; no threshold inferred from GEC or the reference",
              "reference_training_case_count": ref["training_case_count"], "reference_definition": ref["method"],
              "ratio_definition": "Ratio of the two case-mean errors, not mean of per-case ratios; zero reference error is undefined",
              "new_geometry_scope": "Center and mixed cohorts intentionally share the same ten physical geometries in the real experiment; never pooled",
              "comparison_scope": "Input representation and numerical model both differ; not a model-only ablation",
              "coordinate_reference_check": "Reference cast to saved evaluation coordinate dtype, followed by exact equality",
              "metrics": rows, "reference_case_rows": reference_case_rows,
              "figures": {"comparison": figure_summary, "center": center_summary}}
    if any(digest(Path(path)) != expected for path, expected in inputs.items()):
        raise RuntimeError("Report input/source changed during generation")
    save_json(output / "icp_metrics.json", result)
    (output / "plot_icp_final_results.py").write_bytes(Path(__file__).read_bytes())
    save_json(output / "icp_source_inputs.json", {"source_body": str(Path(__file__).resolve()),
              "saved_source_body": str(output / "plot_icp_final_results.py"), "inputs_sha256": inputs,
              "metric_helper": str(helper_path), "numerical_source": str(numerical_source), "model_jobs_started": False,
              "python": sys.version, "numpy": np.__version__,
              "parameters": {"table_evaluation": str(table), "sdf_evaluation": str(sdf),
                             "reference": str(reference_json), "output": str(output)}})
    lines = ["# ICP saved-result comparison", "", "This report reads saved predictions and teachers. It does not train, refit, clip predictions, or create a checkpoint for the train-mean reference.", "",
             f"Reference: physical-field arithmetic mean of {ref['training_case_count']} training cases only. This is context, not an application acceptance threshold.", "",
             "POD uses scalar conditions; FFNO uses spatial inputs. Both representation and model differ. The real ICP recipes declare32 conditions versus2 conditions plus physical SDF.", "",
             "Center and mixed cohorts share ten geometries in the real experiment and are reported separately. Known regression and known-shape controls are not untouched unknown-geometry tests.", ""]
    for cohort in COHORTS:
        lines.extend([f"## {LABELS[cohort]} — {counts[cohort]} cases", "", "| Target | Method | Relative RMSE mean / p90 / worst [%] | Central-gradient mean [%] | Negative points | Floor points | Mean-error / train-mean error |",
                      "| --- | --- | --- | ---: | ---: | ---: | ---: |"])
        for row in [r for r in rows if r["cohort"] == cohort]:
            rel = " / ".join(f"{100*row['relative_rmse_'+key]:.3g}" for key in ("mean", "p90", "worst"))
            gradient = "N/A" if row["gradient_relative_l2_mean"] is None else f"{100*row['gradient_relative_l2_mean']:.3g}"
            value = row["ratio_relative_rmse_mean_to_train_mean"]
            lines.append(f"| {row['target']} | {row['method']} | {rel} | {gradient} | {row['negative_points_total']} | {row['floor_hit_count'] if row['floor_hit_count'] is not None else 'N/A'} | {value:.3g} |" if value is not None else
                         f"| {row['target']} | {row['method']} | {rel} | {gradient} | {row['negative_points_total']} | N/A | N/A |")
        lines.append("")
    lines.extend(["Physical-unit RMSE mean/p90/worst and full gradient/count/ratio definitions are in `icp_metrics.csv` and `icp_metrics.json`. Negative values of signed potential are not automatically physical violations. Gradient-unavailable reasons and counts are retained.", "",
                  "![Separate cohort comparison](icp_method_comparison.png)", "", "![First center case](icp_center_fields.png)", "",
                  "The center figure shares the actual active Truth/POD/SDF range within each target. It uses a labeled logarithmic color scale only if all three fields are strictly positive and max RMS / min RMS is at least1000; any zero or negative value keeps a linear scale. Raw RMS and model/truth RMS ratios are shown. Signed-error colors stay fixed at ±10% of the true absolute peak, with actual saturation percentages shown; a zero true peak makes this panel unavailable. These color scales do not change predictions or define pointwise relative error.", ""])
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table-evaluation", type=Path, required=True, help="Lane directory containing old75/geometry10/mixed30/controls50")
    parser.add_argument("--sdf-evaluation", type=Path, required=True, help="Lane directory containing the same four cohorts")
    parser.add_argument("--reference", type=Path, required=True, help="icp_reference directory or its reference.json")
    parser.add_argument("--output", type=Path, required=True, help="Output directory; existing report products are preserved")
    args = parser.parse_args()
    produce(args.table_evaluation, args.sdf_evaluation, args.reference, args.output)


if __name__ == "__main__":
    main()
