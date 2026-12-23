"""Compare completed V4 optimizations against the same structure-held-out ICP cases."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.icp_stage4.scripts.plot_best_bohm_profile_high_resolution import OBJECTIVE, select_feasible
from plasma_surrogate.eval.spatial_metrics import build_spatial_distribution_summary_rows
from plasma_surrogate.models.checkpoint import read_checkpoint_metadata

UNITS = {"ne": "m^-3", "ni": "m^-3", "Te": "eV", "phi": "V"}
ERRORS = ("physical_rel_l2_median", "physical_rel_l2_p90", "gradient_rel_l2_median")


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _heldout(summary: dict, representation: str) -> tuple[list[dict], tuple]:
    run = Path(summary["run_dir"]).resolve()
    lane = run / "models" / summary["model_id"] / "eval_protocol/structure_holdout"
    meta = read_checkpoint_metadata(lane / "checkpoints", verify_weights=True)
    if any(summary[key] != meta[key] for key in ("model_id", "effective_seed", "weights_sha256")):
        raise ValueError(f"Optimization checkpoint differs from {lane}")
    if meta["scaler_fit_split"] != "structure_holdout" or (
        ("part_sdf_union" in meta["input_feature_channels"]) != (representation == "union_sdf")
    ):
        raise ValueError(f"Unexpected split or input representation for {lane}")

    schema = _json(run / "preprocessing/schema.json")
    units = {item["id"]: item["units"] for item in schema["targets"]}
    ids = _json(run / "preprocessing/split/split_structure_holdout_v1.json")["test"]
    if units != UNITS or not ids or len(ids) != len(set(ids)):
        raise ValueError(f"Unexpected target units or held-out cases in {run}")
    cases = _read(lane / "eval/spatial_distribution_by_case.csv")
    domain = {(r["case_id"], r["var"]): (r["target_region"], int(float(r["n_points"])), float(r["integral_true"]))
              for r in cases}
    if len(domain) != len(cases) or set(domain) != {(i, v) for i in ids for v in UNITS}:
        raise ValueError(f"Missing, duplicated or unexpected held-out cases in {lane}")

    # Only the saved case-level diagnostics are needed to verify the reported aggregates.
    computed = build_spatial_distribution_summary_rows(cases)
    saved = _read(lane / "eval/spatial_distribution_summary.csv")
    rows = []
    for actual, row in zip(computed, sorted(saved, key=lambda r: r["var"]), strict=True):
        name = actual["var"]
        if (row["var"] != name or actual["target_region"] != row["target_region"] or row["target_region"] != "plasma_only"
                or any(float(row[key]) != len(ids) for key in ("n_cases", "physical_rel_l2_n_valid", "gradient_rel_l2_n_valid"))
                or any(float(row[key]) != actual[key] for key in ERRORS)):
            raise ValueError(f"Invalid or incomplete held-out metrics for {name} in {lane}")
        rows.append({"representation": representation, "var": name, "units": units[name],
                     "target_region": row["target_region"], "n_cases": len(ids),
                     **{key: actual[key] for key in ERRORS}, "run_dir": str(run)})
    return rows, (schema["grid_spec"], schema["base_geometry_hash"], domain)


def _profile(path: Path, summary: dict, best: dict) -> tuple[np.ndarray, np.ndarray]:
    rows = _read(path)
    radii = np.array([float(row["radius"]) for row in rows])
    flux = np.array([float(row["normalized_bohm_flux"]) for row in rows])
    lower, upper = summary["objective_radial_range"]
    if (len(rows) != summary["radial_bins"] or not np.isfinite([radii, flux]).all()
            or not lower < radii[0] <= radii[-1] < upper or np.any(np.diff(radii) <= 0)):
        raise ValueError(f"Invalid Bohm profile or radial bins in {path}")
    # Match the float32 replay tolerance used for the high-resolution profiles.
    if not np.isclose(np.max(np.abs(flux - 1)), best["bohm_max_deviation"], rtol=1.3e-6, atol=1e-5):
        raise ValueError(f"Profile does not match the selected maximum deviation in {path}")
    return radii, flux


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension-result", type=Path, required=True)
    parser.add_argument("--sdf-result", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    dim_dir, sdf_dir, out = args.dimension_result.resolve(), args.sdf_result.resolve(), args.out_dir.resolve()
    dim, sdf = _json(dim_dir / "summary.json"), _json(sdf_dir / "summary.json")
    if dim["representation"] != "dimension":
        raise ValueError("--dimension-result must point to a dimension optimization")
    for key in OBJECTIVE:
        if dim[key] != sdf[key]:
            raise ValueError(f"Cannot compare different {key} settings")
    lower, upper = dim["objective_radial_range"]
    if (not np.isfinite([lower, upper]).all() or not 0 <= lower < upper
            or dim["radial_binning"] not in ("uniform_radius", "equal_area")
            or any(type(dim[key]) is not int or dim[key] <= 0 for key in ("radial_bins", "wafer_layers"))):
        raise ValueError("Invalid objective interval, binning or wafer layers")
    dimension, reference = _heldout(dim, "dimension")
    union_sdf, compared = _heldout(sdf, "union_sdf")
    if reference != compared:
        raise ValueError("Held-out cases, geometry, domains or reference integrals differ")
    threshold = dim["density_threshold"]
    dim_rows = [
        {"nncoil": int(row["nncoil"]), "candidate_id": int(row["candidate_id"]),
         "bohm_max_deviation": float(row["bohm_max_deviation"]), "mean_density": float(row["mean_density"]),
         "density_feasible": json.loads(row["density_feasible"].lower())}
        for row in _read(dim_dir / "best_by_coil_count.csv")
    ]
    dim_best = select_feasible([dim["best"]], threshold)
    sdf_best = select_feasible(sdf["best"], threshold)
    counts = sorted(dim["coil_counts"])
    candidates = {"dimension": dim_rows, "union_sdf": sdf["best"]}
    for values in (sdf["coil_counts"], *([r["nncoil"] for r in rows] for rows in candidates.values())):
        if sorted(values) != counts or len(set(counts)) != len(counts):
            raise ValueError("Missing, duplicated or mismatched coil counts")
    if (select_feasible(dim_rows, threshold)["bohm_max_deviation"] != dim_best["bohm_max_deviation"]
            or not any(all(dim_best[key] == value for key, value in row.items()) for row in dim_rows)):
        raise ValueError("Dimension best does not match the feasible per-count results")
    dim_profile = _profile(dim_dir / "best_wafer_bohm_profile.csv", dim, dim_best)
    sdf_profile = _profile(sdf_dir / f"coil_{sdf_best['nncoil']}/seed_{sdf_best['seed']}/best_profile.csv", sdf, sdf_best)
    if not np.array_equal(dim_profile[0], sdf_profile[0]):
        raise ValueError("Radial bin centres differ")

    validation = []
    for name, directory, filename, key in (
        ("dimension", dim_dir, "icp_validation_manifest.csv", "candidate_id"),
        ("union_sdf", sdf_dir, "icp_validation_candidates.csv", "seed"),
    ):
        manifest = directory / filename
        source = _read(manifest)
        for row in candidates[name]:
            if not any(int(r["nncoil"]) == row["nncoil"] and int(r[key]) == row[key]
                       and float(r["bohm_max_deviation"]) == row["bohm_max_deviation"]
                       and float(r["mean_density"]) == row["mean_density"] for r in source):
                raise ValueError(f"Missing {row['nncoil']}-coil design in {manifest}")
            validation.append({
                "representation": name, "nncoil": row["nncoil"], "candidate_id": row.get("candidate_id"),
                "seed": row.get("seed"), "surrogate_max_deviation": row["bohm_max_deviation"],
                "surrogate_mean_density": row["mean_density"], "source_candidate_manifest": str(manifest),
                "optimized_candidate_icp_status": "pending_external_solver" if row["density_feasible"] else "infeasible",
                "optimized_candidate_icp_max_deviation": "", "absolute_validation_error": "", "optimization_regret": "",
            })

    comparison = []
    for left, right in zip(*(sorted(rows, key=lambda r: r["nncoil"]) for rows in candidates.values()), strict=True):
        a, b = left["bohm_max_deviation"], right["bohm_max_deviation"]
        valid = left["density_feasible"] and right["density_feasible"]
        comparison.append({
            "nncoil": left["nncoil"], "dimension_max_deviation": a, "sdf_max_deviation": b,
            "dimension_mean_density": left["mean_density"], "sdf_mean_density": right["mean_density"],
            "dimension_feasible": left["density_feasible"], "sdf_feasible": right["density_feasible"],
            "sdf_improvement_percent": 100 * (a - b) / a if valid and a else None,
            "improvement_unavailable": "infeasible" if not valid else "zero_dimension_objective" if not a else "",
        })

    out.mkdir(parents=True)
    _write(out / "optimization_comparison.csv", comparison)
    _write(out / "heldout_icp_error_comparison.csv", dimension + union_sdf)
    _write(out / "optimized_candidate_icp_validation_manifest.csv", validation)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
    x = np.arange(len(UNITS))
    for i, (key, label, rows, profile) in enumerate((
        ("dimension", "Dimension", dimension, dim_profile), ("sdf", "Union SDF", union_sdf, sdf_profile),
    )):
        deviations = [r[f"{key}_max_deviation"] if r[f"{key}_feasible"] else np.nan for r in comparison]
        axes[0].plot(counts, deviations, "o-", label=label)
        medians = {r["var"]: r["physical_rel_l2_median"] for r in rows}
        axes[1].bar(x + (i - 0.5) * 0.36, [medians[var] for var in UNITS], 0.36, label=label)
        axes[2].plot(*profile, linewidth=2.3, label=label)
    axes[0].set(title="Feasible surrogate designs", xlabel="Coil count", ylabel="Maximum local deviation", xticks=counts)
    axes[1].set(title="Held-out ICP field error", ylabel="Median physical relative L2", xticks=x, xticklabels=list(UNITS))
    axes[2].axhline(1.0, color="black", linestyle="--", label="Perfectly uniform")
    axes[2].set(title="Best feasible profiles", xlabel="Radius (cm)", ylabel=r"$\Gamma_B/\langle\Gamma_B\rangle$")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    for extension in ("png", "svg"):
        fig.savefig(out / f"representation_validation_summary.{extension}", dpi=220)
    plt.close(fig)

    report = [
        "# Dimension vs union-SDF validation", "",
        f"The search covered {', '.join(map(str, counts))} coils and radii from {lower:g} to {upper:g} cm. "
        f"Both objectives use {dim['radial_bins']} {dim['radial_binning']} bins and {dim['wafer_layers']} wafer layers. "
        f"Feasible designs require mean density of at least {threshold:g} m⁻³.", "",
        f"Field errors cover {dimension[0]['n_cases']} held-out ICP cases in the plasma region. "
        "The table averages each field's median and 90th percentile across the four targets.", "",
        "| Input | Feasible designs | Best coils | Minimum predicted deviation | Mean median relative L2 | Mean p90 relative L2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, best, rows in (("dimension", dim_best, dimension), ("union_sdf", sdf_best, union_sdf)):
        n = sum(r["density_feasible"] for r in candidates[name])
        median, p90 = (np.mean([r[key] for r in rows]) for key in ERRORS[:2])
        report.append(f"| {name} | {n}/{len(counts)} | {best['nncoil']} | {best['bohm_max_deviation']:.6f} | {median:.6f} | {p90:.6f} |")
    report += [
        "", "The optimizations used different layout parameterizations. Candidate-specific errors and regret "
        "require external ICP solver measurements.", "",
        "- [Summary figure](representation_validation_summary.png)",
        "- [Optimization comparison](optimization_comparison.csv)",
        "- [Held-out ICP error comparison](heldout_icp_error_comparison.csv)",
        "- [Optimized-candidate validation manifest](optimized_candidate_icp_validation_manifest.csv)",
    ]
    (out / "index.md").write_text("\n".join(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

