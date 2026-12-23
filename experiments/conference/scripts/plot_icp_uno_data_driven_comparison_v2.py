"""Build data-driven conference figures for Dimension-UNO versus SDF-UNO.

This is a standalone analysis script.  It reads completed training and
optimization artifacts and writes figures below reports/.  It does not modify
training code, checkpoints, preprocessing artifacts, or optimization results.

The geometry-support analysis deliberately separates:

* a 2-D PCA view (visualization only), and
* a full-feature nearest-training distance (quantitative support diagnostic).

The distance diagnostic is normalized by the 95th percentile of leave-one-out
nearest-neighbour distances among the training structures.  It is an empirical
support indicator, not a calibrated OOD probability.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np


ROOT = Path(__file__).resolve().parents[3]

RUN_ROOT = ROOT / "runs/icp_axisymmetric_operator_case_v1/final"
DIM_RUN = RUN_ROOT / "dimension/u_no/seed_1237"
SDF_RUN = RUN_ROOT / "union_sdf/u_no/seed_1237"
PROTOCOL = Path("models/u_no/eval_protocol/structure_holdout")

DATA_INDEX = ROOT / "data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1/index_ignited.csv"
SPLIT_JSON = SDF_RUN / "preprocessing/split/split_structure_holdout_v1.json"
CASE_PACK = SDF_RUN / "preprocessing/features/case_structure_feature_pack.npz"
STATIC_PACK = SDF_RUN / "preprocessing/features/static_spatial_feature_pack.npz"
DIM_SCALER = DIM_RUN / "preprocessing/scalers/by_split/structure_holdout/cond_scaler.json"
SDF_SPATIAL_SCALER = SDF_RUN / "preprocessing/scalers/by_split/structure_holdout/coord_feature_scaler.json"

DIM_ERROR = DIM_RUN / PROTOCOL / "eval/spatial_distribution_by_case.csv"
SDF_ERROR = SDF_RUN / PROTOCOL / "eval/spatial_distribution_by_case.csv"

OPT_ROOT = ROOT / "runs/icp_axisymmetric_operator_case_v1/optimization_size_min1_uno_train1237_optseed8191"
DIM_SUMMARY = OPT_ROOT / "dimension/summary.json"
SDF_SUMMARY = OPT_ROOT / "union_sdf/summary.json"
DIM_PROFILE = OPT_ROOT / "dimension/best_wafer_bohm_profile.csv"
SDF_PROFILE = OPT_ROOT / "union_sdf/best_wafer_bohm_profile.csv"

DEFAULT_OUT = ROOT / "reports/icp_conference_materials/uno_data_driven_comparison_v2"

BLUE = "#0072B2"
ORANGE = "#D55E00"
INK = "#172033"
MID = "#657086"
LIGHT = "#D9DEE8"
XLIGHT = "#F3F5F8"
GRID = "#D8DDE6"
WHITE = "#FFFFFF"

STRUCTURE_COLUMNS = ["llcoil", "rrc", "nncoil", "rrce", "zzc"]
FIELD_ORDER = ["ne", "ni", "Te", "phi"]


@dataclass(frozen=True)
class Layout:
    r: np.ndarray
    z: np.ndarray
    size: np.ndarray

    @property
    def count(self) -> int:
        return int(self.r.size)


@dataclass(frozen=True)
class PcaFit:
    mean: np.ndarray
    components: np.ndarray
    explained_ratio: np.ndarray
    scale: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        raw = (np.asarray(values, dtype=np.float64) - self.mean) @ self.components.T
        return raw / self.scale


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--spatial-stride", type=int, default=4)
    return parser.parse_args()


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Yu Gothic", "Meiryo", "Arial", "DejaVu Sans"],
            "font.size": 11.5,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "axes.edgecolor": INK,
            "axes.linewidth": 1.0,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    outputs: list[str] = []
    for suffix, kwargs in (("png", {"dpi": 180}), ("pdf", {}), ("svg", {})):
        path = out_dir / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        outputs.append(path.name)
    plt.close(fig)
    return outputs


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.06, 0.965, title, fontsize=22, fontweight="bold", va="top", color=INK)
    fig.text(0.06, 0.915, subtitle, fontsize=11.5, va="top", color=MID)


def _unique_rows(rows: list[dict[str, str]], case_ids: Iterable[str]) -> list[dict[str, str]]:
    allowed = {str(case_id) for case_id in case_ids}
    first: dict[str, dict[str, str]] = {}
    for row in rows:
        if row["case_id"] in allowed:
            first.setdefault(row["base_case_id"], row)
    return list(first.values())


def _layout_from_best(best: dict[str, Any]) -> Layout:
    count = int(best["nncoil"])
    return Layout(
        r=np.asarray([float(best[f"r_center_{index:02d}"]) for index in range(1, count + 1)]),
        z=np.asarray([float(best[f"z_center_{index:02d}"]) for index in range(1, count + 1)]),
        size=np.asarray([float(best[f"coil_size_{index:02d}"]) for index in range(1, count + 1)]),
    )


def _continuous_sdf_source(layout: Layout, r: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dr = float(np.median(np.diff(r[0, :])))
    dz = float(np.median(np.diff(z[:, 0])))
    sdf = np.full(r.shape, 1.0e6, dtype=np.float64)
    source = np.zeros(r.shape, dtype=np.float64)
    for center_r, center_z, size in zip(layout.r, layout.z, layout.size, strict=True):
        q_r = np.abs(r - center_r) / dr - 0.5 * size / dr
        q_z = np.abs(z - center_z) / dz - 0.5 * size / dz
        rectangle = np.maximum(q_r, 0.0) + np.maximum(q_z, 0.0) + np.minimum(
            np.maximum(q_r, q_z), 0.0
        )
        sdf = np.minimum(sdf, rectangle)
        outside = np.sqrt(np.square(np.maximum(q_r, 0.0)) + np.square(np.maximum(q_z, 0.0)) + 1.0e-12)
        source += np.exp(-outside / 4.0)
    return (sdf + 1.0).astype(np.float32), (source / float(layout.count)).astype(np.float32)


def _fit_pca(train: np.ndarray, components: int = 2) -> PcaFit:
    values = np.asarray(train, dtype=np.float64)
    mean = np.mean(values, axis=0)
    centered = values - mean
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    eigen = np.square(singular) / max(values.shape[0] - 1, 1)
    total = float(np.sum(eigen))
    explained = eigen / total if total > 0 else np.zeros_like(eigen)
    component_rows = vt[:components]
    train_scores = centered @ component_rows.T
    scale = np.std(train_scores, axis=0, ddof=1)
    scale = np.where(scale > 1.0e-12, scale, 1.0)
    return PcaFit(mean=mean, components=component_rows, explained_ratio=explained[:components], scale=scale)


def _pairwise_rms(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    feature_count = float(a.shape[1])
    squared = (
        np.sum(np.square(a), axis=1)[:, None]
        + np.sum(np.square(b), axis=1)[None, :]
        - 2.0 * (a @ b.T)
    ) / feature_count
    return np.sqrt(np.maximum(squared, 0.0))


def _support_stats(train: np.ndarray, candidates: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    train_distances = _pairwise_rms(train, train)
    np.fill_diagonal(train_distances, np.inf)
    train_loo = np.min(train_distances, axis=1)
    q95 = float(np.quantile(train_loo, 0.95))
    candidate_nn = np.min(_pairwise_rms(candidates, train), axis=1)
    ratios = candidate_nn / max(q95, 1.0e-12)
    percentiles = np.asarray([100.0 * np.mean(train_loo <= value) for value in candidate_nn])
    return train_loo, q95, ratios, percentiles


def _convex_hull(points: np.ndarray) -> np.ndarray:
    unique = sorted({(float(x), float(y)) for x, y in np.asarray(points)})
    if len(unique) <= 2:
        return np.asarray(unique, dtype=np.float64)

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _plot_holdout_errors(out_dir: Path) -> tuple[list[str], list[dict[str, Any]]]:
    rows_by_rep = {"Dimension": _read_csv(DIM_ERROR), "SDF": _read_csv(SDF_ERROR)}
    metrics: list[dict[str, Any]] = []
    values: dict[tuple[str, str], np.ndarray] = {}
    for representation, rows in rows_by_rep.items():
        for field in FIELD_ORDER:
            selected = np.asarray(
                [100.0 * float(row["physical_rel_l2"]) for row in rows if row["var"] == field],
                dtype=np.float64,
            )
            if selected.size != 36:
                raise ValueError(f"expected 36 holdout rows for {representation}/{field}, got {selected.size}")
            values[(representation, field)] = selected
            metrics.append(
                {
                    "representation": representation,
                    "field": field,
                    "case_count": int(selected.size),
                    "mean_relative_l2_pct": float(np.mean(selected)),
                    "median_relative_l2_pct": float(np.median(selected)),
                    "p25_relative_l2_pct": float(np.quantile(selected, 0.25)),
                    "p75_relative_l2_pct": float(np.quantile(selected, 0.75)),
                }
            )

    fig, axes = plt.subplots(1, 4, figsize=(13.333, 6.3), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.79, bottom=0.17, wspace=0.26)
    _header(
        fig,
        "UNO holdout error distributions",
        "36 unseen regular-layout cases; case-wise physical relative L2 error on a shared logarithmic scale.",
    )
    rng = np.random.default_rng(20260823)
    global_min = min(float(np.min(array)) for array in values.values())
    global_max = max(float(np.max(array)) for array in values.values())
    for axis, field in zip(axes, FIELD_ORDER, strict=True):
        arrays = [values[("Dimension", field)], values[("SDF", field)]]
        box = axis.boxplot(
            arrays,
            positions=[0, 1],
            widths=0.45,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": INK, "linewidth": 1.8},
            whiskerprops={"color": MID},
            capprops={"color": MID},
        )
        for patch, color in zip(box["boxes"], [BLUE, ORANGE], strict=True):
            patch.set_facecolor(color)
            patch.set_alpha(0.18)
            patch.set_edgecolor(color)
            patch.set_linewidth(1.5)
        for index, (array, color) in enumerate(zip(arrays, [BLUE, ORANGE], strict=True)):
            jitter = rng.uniform(-0.11, 0.11, size=array.size)
            axis.scatter(index + jitter, array, s=18, color=color, alpha=0.58, edgecolor=WHITE, linewidth=0.3)
            mean = float(np.mean(array))
            axis.scatter([index], [mean], marker="D", s=54, color=color, edgecolor=INK, linewidth=0.7, zorder=5)
        axis.set_yscale("log")
        axis.set_ylim(global_min * 0.78, global_max * 1.42)
        for index, (array, color) in enumerate(zip(arrays, [BLUE, ORANGE], strict=True)):
            axis.text(index, global_max * 1.25, f"mean {np.mean(array):.2f}%", ha="center", va="top", fontsize=9.2, color=color)
        axis.set_xticks([0, 1], ["Dimension", "SDF"])
        axis.set_title(field, fontweight="bold")
        axis.grid(axis="y", color=GRID, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Relative L2 error (%)")
    fig.text(0.5, 0.07, "Box = interquartile range; diamond = mean; each dot = one holdout case", ha="center", color=MID, fontsize=10)
    return _save(fig, out_dir, "01_holdout_error_distributions"), metrics


def _plot_current_profiles(
    out_dir: Path, dim_best: dict[str, Any], sdf_best: dict[str, Any]
) -> tuple[list[str], list[dict[str, Any]]]:
    profiles = {"Dimension": _read_csv(DIM_PROFILE), "SDF": _read_csv(SDF_PROFILE)}
    fig = plt.figure(figsize=(13.333, 6.3))
    _header(
        fig,
        "Current optimized UNO results",
        "Surrogate predictions; CMA evaluations are Dimension 7,040 and SDF 56,320, so this is not a fair-budget model ranking.",
    )
    gs = fig.add_gridspec(1, 2, left=0.07, right=0.965, top=0.79, bottom=0.15, width_ratios=(2.25, 1.0), wspace=0.28)
    profile_ax = fig.add_subplot(gs[0, 0])
    bar_ax = fig.add_subplot(gs[0, 1])

    summary_rows: list[dict[str, Any]] = []
    for label, color, best in (("Dimension", BLUE, dim_best), ("SDF", ORANGE, sdf_best)):
        rows = profiles[label]
        radius = np.asarray([float(row["radius"]) for row in rows])
        normalized = np.asarray([float(row["normalized_bohm_flux"]) for row in rows])
        dmax = 100.0 * float(best["bohm_max_deviation"])
        profile_ax.plot(radius, normalized, color=color, linewidth=2.3, label=f"{label}  Dmax={dmax:.2f}%")
        summary_rows.append(
            {
                "representation": label,
                "coil_count": int(best["nncoil"]),
                "dmax_pct": dmax,
                "mean_bohm_flux": float(best["mean_bohm_flux"]),
                "mean_density": float(best["mean_density"]),
                "cma_evaluations": 7040 if label == "Dimension" else 56320,
            }
        )
    profile_ax.axhline(1.0, color=INK, linestyle="--", linewidth=1.4, label="Target")
    profile_ax.set_xlabel("Wafer radius (cm)")
    profile_ax.set_ylabel("Normalized Bohm flux")
    profile_ax.set_title("A. Radial profile", loc="left", fontweight="bold")
    profile_ax.grid(color=GRID, linewidth=0.7)
    profile_ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=10)
    profile_ax.spines[["top", "right"]].set_visible(False)

    names = ["Dimension", "SDF"]
    dmax_values = [float(row["dmax_pct"]) for row in summary_rows]
    bars = bar_ax.barh(names, dmax_values, color=[BLUE, ORANGE], height=0.48, edgecolor=INK, linewidth=0.8)
    bar_ax.invert_yaxis()
    bar_ax.set_xlim(0, max(dmax_values) * 1.32)
    bar_ax.set_xlabel("Maximum deviation, Dmax (%)")
    bar_ax.set_title("B. Current objective value", loc="left", fontweight="bold")
    bar_ax.grid(axis="x", color=GRID, linewidth=0.7)
    bar_ax.spines[["top", "right", "left"]].set_visible(False)
    bar_ax.tick_params(axis="y", length=0)
    for bar, row in zip(bars, summary_rows, strict=True):
        bar_ax.text(
            bar.get_width() + 0.12,
            bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.2f}%\n{row['coil_count']} coils",
            va="center",
            fontsize=10.5,
        )
    return _save(fig, out_dir, "02_current_optimized_profiles"), summary_rows


def _geometry_inputs(
    stride: int,
) -> dict[str, Any]:
    rows = _read_csv(DATA_INDEX)
    split = _read_json(SPLIT_JSON)
    train_rows = _unique_rows(rows, split["train"])
    test_rows = _unique_rows(rows, split["test"])
    if len(train_rows) != 48 or len(test_rows) != 6:
        raise ValueError(f"unexpected structure counts train={len(train_rows)} test={len(test_rows)}")

    dim_scaler = _read_json(DIM_SCALER)
    median = np.asarray(dim_scaler["median"][:5], dtype=np.float64)
    iqr = np.asarray(dim_scaler["iqr"][:5], dtype=np.float64)

    def dimension_matrix(selected: list[dict[str, str]]) -> np.ndarray:
        raw = np.asarray([[float(row[column]) for column in STRUCTURE_COLUMNS] for row in selected], dtype=np.float64)
        return (raw - median) / iqr

    dim_train = dimension_matrix(train_rows)
    dim_test = dimension_matrix(test_rows)

    dim_best = _read_json(DIM_SUMMARY)["best"]
    sdf_best = _read_json(SDF_SUMMARY)["best"]
    candidate_raw = np.asarray(
        [[float(dim_best[column]) for column in STRUCTURE_COLUMNS], [float(sdf_best[column]) for column in STRUCTURE_COLUMNS]],
        dtype=np.float64,
    )
    dim_candidates = (candidate_raw - median) / iqr

    with np.load(CASE_PACK, allow_pickle=False) as pack:
        case_data = np.asarray(pack["data"], dtype=np.float32)
        case_channels = [str(value) for value in pack["channels"]]
        case_ids = [str(value) for value in pack["case_ids"]]
    with np.load(STATIC_PACK, allow_pickle=False) as pack:
        static_data = np.asarray(pack["data"], dtype=np.float32)
        static_channels = [str(value) for value in pack["channels"]]
    r = static_data[static_channels.index("x")]
    z = static_data[static_channels.index("y")]
    sdf_index = case_channels.index("part_sdf_union")
    source_index = case_channels.index("part_source_mean")
    case_lookup = {case_id: index for index, case_id in enumerate(case_ids)}
    row_mask = z[:, 0] >= 13.0

    scale = _read_json(SDF_SPATIAL_SCALER)["channels"]["part_sdf_union"]
    sdf_mean = float(scale["mean"][0])
    sdf_std = float(scale["std"][0])

    def compress_pair(sdf: np.ndarray, source: np.ndarray) -> np.ndarray:
        sdf_view = ((np.asarray(sdf)[row_mask, ::stride] - sdf_mean) / sdf_std).reshape(-1)
        source_view = np.asarray(source)[row_mask, ::stride].reshape(-1)
        return np.concatenate([sdf_view, source_view]).astype(np.float64)

    def sdf_matrix(selected: list[dict[str, str]]) -> np.ndarray:
        packed = []
        for row in selected:
            index = case_lookup[row["case_id"]]
            packed.append(compress_pair(case_data[index, sdf_index], case_data[index, source_index]))
        return np.stack(packed)

    sdf_train = sdf_matrix(train_rows)
    sdf_test = sdf_matrix(test_rows)
    layouts = [_layout_from_best(dim_best), _layout_from_best(sdf_best)]
    candidate_fields = [_continuous_sdf_source(layout, r, z) for layout in layouts]
    sdf_candidates = np.stack([compress_pair(sdf, source) for sdf, source in candidate_fields])

    return {
        "train_rows": train_rows,
        "test_rows": test_rows,
        "dim_train": dim_train,
        "dim_test": dim_test,
        "dim_candidates": dim_candidates,
        "sdf_train": sdf_train,
        "sdf_test": sdf_test,
        "sdf_candidates": sdf_candidates,
        "candidate_fields": candidate_fields,
        "r": r,
        "z": z,
        "case_data": case_data,
        "case_channels": case_channels,
        "case_lookup": case_lookup,
        "sdf_scaler": (sdf_mean, sdf_std),
        "row_mask": row_mask,
        "stride": stride,
    }


def _plot_pca(out_dir: Path, geometry: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    panels = [
        ("Dimension input: 5 geometry scalars", geometry["dim_train"], geometry["dim_test"], geometry["dim_candidates"]),
        ("SDF input: geometry + source fields", geometry["sdf_train"], geometry["sdf_test"], geometry["sdf_candidates"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.333, 6.4))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.79, bottom=0.16, wspace=0.25)
    _header(
        fig,
        "Geometry inputs projected from each model's training space",
        "PCA is fitted on 48 training structures only. The SDF optimum is compressed to five scalars in the Dimension panel.",
    )
    output_rows: list[dict[str, Any]] = []
    for axis, (title, train, test, candidates) in zip(axes, panels, strict=True):
        fit = _fit_pca(train)
        train_xy = fit.transform(train)
        test_xy = fit.transform(test)
        candidate_xy = fit.transform(candidates)
        hull = _convex_hull(train_xy)
        if hull.shape[0] >= 3:
            axis.add_patch(
                patches.Polygon(hull, closed=True, facecolor=LIGHT, edgecolor=MID, linewidth=1.0, alpha=0.38, label="2-D train hull")
            )
        axis.scatter(train_xy[:, 0], train_xy[:, 1], s=34, color=MID, alpha=0.78, edgecolor=WHITE, linewidth=0.45, label="Train structures")
        axis.scatter(test_xy[:, 0], test_xy[:, 1], s=58, facecolor=WHITE, edgecolor=INK, linewidth=1.2, label="Held-out structures")
        for index, (label, color) in enumerate((("Dimension optimum", BLUE), ("SDF optimum", ORANGE))):
            axis.scatter(candidate_xy[index, 0], candidate_xy[index, 1], s=260, marker="*", color=color, edgecolor=INK, linewidth=1.0, zorder=6, label=label)
            output_rows.append(
                {
                    "representation_space": "dimension" if title.startswith("Dimension") else "sdf",
                    "candidate": label,
                    "pc1_train_sd": float(candidate_xy[index, 0]),
                    "pc2_train_sd": float(candidate_xy[index, 1]),
                    "pc1_explained_pct": float(100.0 * fit.explained_ratio[0]),
                    "pc2_explained_pct": float(100.0 * fit.explained_ratio[1]),
                }
            )
        axis.axhline(0, color=GRID, linewidth=0.8)
        axis.axvline(0, color=GRID, linewidth=0.8)
        axis.set_xlabel(f"PC1 ({100.0 * fit.explained_ratio[0]:.1f}% variance; train SD units)")
        axis.set_ylabel(f"PC2 ({100.0 * fit.explained_ratio[1]:.1f}% variance; train SD units)")
        axis.set_title(title, loc="left", fontweight="bold")
        axis.grid(color=GRID, linewidth=0.55, alpha=0.55)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.04), fontsize=9.5)
    return _save(fig, out_dir, "03_model_input_pca"), output_rows


def _plot_support_distance(
    out_dir: Path, geometry: dict[str, Any]
) -> tuple[list[str], list[dict[str, Any]]]:
    candidate_names = ["Dimension optimum", "SDF optimum"]
    entries: list[dict[str, Any]] = []
    for representation, train, candidates in (
        ("Dimension input", geometry["dim_train"], geometry["dim_candidates"]),
        ("SDF input", geometry["sdf_train"], geometry["sdf_candidates"]),
    ):
        train_loo, q95, ratios, percentiles = _support_stats(train, candidates)
        for index, candidate in enumerate(candidate_names):
            entries.append(
                {
                    "representation_space": representation,
                    "candidate": candidate,
                    "train_structure_count": int(train.shape[0]),
                    "train_loo_nn_median": float(np.median(train_loo)),
                    "train_loo_nn_p95": q95,
                    "candidate_nn_distance": float(ratios[index] * q95),
                    "distance_over_train_p95": float(ratios[index]),
                    "percentile_vs_train_loo": float(percentiles[index]),
                    "inside_empirical_p95": bool(ratios[index] <= 1.0),
                }
            )

    fig, axes = plt.subplots(1, 2, figsize=(13.333, 4.7), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.71, bottom=0.20, wspace=0.16)
    _header(
        fig,
        "Geometry-space distance from each current optimum to training",
        "pp/pp0 excluded; nearest-neighbour distance divided by the train leave-one-out 95th percentile. 1.0 is not an OOD probability.",
    )
    for axis, representation in zip(axes, ["Dimension input", "SDF input"], strict=True):
        selected = [row for row in entries if row["representation_space"] == representation]
        ratios = [float(row["distance_over_train_p95"]) for row in selected]
        colors = [BLUE, ORANGE]
        y = np.arange(2)
        axis.axvspan(0, 1, color=XLIGHT, zorder=0)
        axis.axvline(1.0, color=INK, linestyle="--", linewidth=1.5)
        for index, (row, ratio, color) in enumerate(zip(selected, ratios, colors, strict=True)):
            axis.hlines(index, 0, ratio, color=color, linewidth=2.0)
            axis.scatter(ratio, index, s=110, color=color, edgecolor=INK, linewidth=0.8, zorder=4)
            axis.text(
                ratio + 0.025,
                index,
                f"{ratio:.2f}×  ({float(row['percentile_vs_train_loo']):.0f}th pct)",
                ha="left",
                va="center",
                fontsize=9.5,
                color=color,
            )
        axis.set_yticks(y, candidate_names)
        axis.set_xlim(0, max(1.25, max(ratios) * 1.38))
        axis.set_xlabel("Nearest-train distance / train p95")
        axis.set_title(representation, loc="left", fontweight="bold", pad=23)
        axis.text(
            0.0,
            1.015,
            "SDF optimum uses a lossy 5-scalar summary" if representation == "Dimension input" else "Actual SDF + source geometry fields",
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.9,
            color=MID,
        )
        axis.grid(axis="x", color=GRID, linewidth=0.7)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    return _save(fig, out_dir, "04_training_support_distance"), entries


def _plot_sdf_spatial_comparison(
    out_dir: Path, geometry: dict[str, Any]
) -> tuple[list[str], list[dict[str, Any]]]:
    candidate_sdf, candidate_source = geometry["candidate_fields"][1]
    candidate_vector = geometry["sdf_candidates"][1:2]
    train = geometry["sdf_train"]
    distances = _pairwise_rms(candidate_vector, train)[0]
    train_rows = geometry["train_rows"]
    nearest_train_position = int(np.argmin(distances))
    nearest_row = train_rows[nearest_train_position]
    nearest_index = geometry["case_lookup"][nearest_row["case_id"]]
    sdf_index = geometry["case_channels"].index("part_sdf_union")
    source_index = geometry["case_channels"].index("part_source_mean")
    nearest_sdf = geometry["case_data"][nearest_index, sdf_index]
    nearest_source = geometry["case_data"][nearest_index, source_index]

    r = geometry["r"]
    z = geometry["z"]
    crop = z[:, 0] >= 13.0
    extent = [float(r.min()), float(r.max()), float(z[crop].min()), float(z[crop].max())]
    candidate_boundary = np.exp(-np.abs(candidate_sdf[crop]) / 4.0)
    nearest_boundary = np.exp(-np.abs(nearest_sdf[crop]) / 4.0)
    absolute_difference = np.abs(candidate_boundary - nearest_boundary)

    fig, axes = plt.subplots(1, 3, figsize=(13.333, 6.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.79, bottom=0.14, wspace=0.13)
    _header(
        fig,
        "SDF optimum and its nearest training input",
        f"Boundary-proximity field; nearest in the SDF+source geometry metric is {nearest_row['base_case_id']} ({int(round(float(nearest_row['nncoil'])))} coils).",
    )
    views = [candidate_boundary, nearest_boundary, absolute_difference]
    titles = ["A. Current SDF optimum", f"B. Nearest train: {nearest_row['base_case_id']}", "C. Absolute difference"]
    cmaps = ["magma", "magma", "viridis"]
    for index, (axis, view, title, cmap) in enumerate(zip(axes, views, titles, cmaps, strict=True)):
        image = axis.imshow(view, origin="lower", extent=extent, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        axis.set_title(title, fontweight="bold")
        axis.set_xlabel("r (cm)")
        if index == 0:
            axis.set_ylabel("z (cm)")
        colorbar = fig.colorbar(image, ax=axis, orientation="horizontal", fraction=0.055, pad=0.10)
        colorbar.ax.tick_params(labelsize=9)
    comparison_rows = [
        {
            "candidate": "SDF optimum",
            "candidate_coil_count": 3,
            "nearest_train_base_case_id": nearest_row["base_case_id"],
            "nearest_train_case_id": nearest_row["case_id"],
            "nearest_train_coil_count": int(round(float(nearest_row["nncoil"]))),
            "processed_field_rms_distance": float(distances[nearest_train_position]),
            "boundary_mean_absolute_difference": float(np.mean(absolute_difference)),
            "source_mean_absolute_difference": float(np.mean(np.abs(candidate_source[crop] - nearest_source[crop]))),
        }
    ]
    return _save(fig, out_dir, "05_sdf_spatial_nearest_train"), comparison_rows


def _write_index(out_dir: Path, catalog: list[dict[str, str]]) -> None:
    lines = [
        "# ICP UNO：実データ中心の比較図 v2",
        "",
        "模式説明ではなく、学習結果・現行最適化結果・モデル別入力支持範囲を数値と空間分布で示す比較案です。",
        "既存の学習・最適化本体には変更を加えず、完了済み成果物を読み取って作図しています。",
        "",
        "| ID | 図 | 直接示す量 |",
        "|---|---|---|",
    ]
    for row in catalog:
        lines.append(f"| {row['id']} | [{row['title']}]({row['png']}) | {row['measure']} |")
    lines += [
        "",
        "## 解釈",
        "",
        "- 図01は構造holdout 36ケースに対する実際の予測誤差です。",
        "- 図02は現行最適化ケースのサロゲート予測結果です。探索予算が異なるため、モデル優劣の公平比較ではありません。",
        "- 図03のPCAは可視化専用です。2次元包絡の内外だけで内挿／外挿を判定しません。",
        "- 図04はPCAではなく、各モデルの幾何入力全体で計算した最近傍距離です。1.0はtrain leave-one-out距離の95%点です。",
        "- 図05はSDF空間の実際の局所差を示します。モデル内部特徴やICP誤差ではありません。",
        "",
        "## 再生成",
        "",
        "```powershell",
        "$env:PYTHONPATH='src'",
        ".\\.venv-torch\\Scripts\\python.exe experiments\\conference\\scripts\\plot_icp_uno_data_driven_comparison_v2.py",
        "```",
    ]
    (out_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = _args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _style()

    dim_best = _read_json(DIM_SUMMARY)["best"]
    sdf_best = _read_json(SDF_SUMMARY)["best"]
    geometry = _geometry_inputs(int(args.spatial_stride))

    catalog: list[dict[str, str]] = []
    files, holdout_rows = _plot_holdout_errors(out_dir)
    catalog.append({"id": "01", "title": "UNO holdout error distributions", "png": files[0], "measure": "36 holdout cases × 4 fieldsのphysical relative L2 error"})
    files, current_rows = _plot_current_profiles(out_dir, dim_best, sdf_best)
    catalog.append({"id": "02", "title": "Current optimized UNO results", "png": files[0], "measure": "現行最適化候補のnormalized Bohm fluxとDmax"})
    files, pca_rows = _plot_pca(out_dir, geometry)
    catalog.append({"id": "03", "title": "Model-input PCA", "png": files[0], "measure": "train fit PCA上のtrain/test/current候補"})
    files, support_rows = _plot_support_distance(out_dir, geometry)
    catalog.append({"id": "04", "title": "Training-support distance", "png": files[0], "measure": "最近傍train距離 ÷ train leave-one-out p95"})
    files, spatial_rows = _plot_sdf_spatial_comparison(out_dir, geometry)
    catalog.append({"id": "05", "title": "SDF spatial nearest-train comparison", "png": files[0], "measure": "SDF境界近接場の候補・最近傍train・絶対差"})

    _write_csv(out_dir / "holdout_error_summary.csv", holdout_rows)
    _write_csv(out_dir / "current_optimization_summary.csv", current_rows)
    _write_csv(out_dir / "pca_candidate_coordinates.csv", pca_rows)
    _write_csv(out_dir / "training_support_distance.csv", support_rows)
    _write_csv(out_dir / "sdf_spatial_nearest_train.csv", spatial_rows)
    _write_csv(out_dir / "figure_catalog.csv", catalog)
    metadata = {
        "status": "exploratory_not_adopted",
        "standalone_analysis": True,
        "core_code_modified": False,
        "train_structure_count": len(geometry["train_rows"]),
        "test_structure_count": len(geometry["test_rows"]),
        "spatial_stride": int(args.spatial_stride),
        "support_reference": "95th percentile of leave-one-out nearest-neighbour RMS distances among train structures",
        "pca_policy": "fit on train structures only; scores expressed in train PC standard-deviation units",
        "source_paths": [
            str(DIM_ERROR.relative_to(ROOT)),
            str(SDF_ERROR.relative_to(ROOT)),
            str(DIM_SUMMARY.relative_to(ROOT)),
            str(SDF_SUMMARY.relative_to(ROOT)),
            str(CASE_PACK.relative_to(ROOT)),
        ],
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_index(out_dir, catalog)
    print(json.dumps({"out_dir": str(out_dir), "figures": len(catalog)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
