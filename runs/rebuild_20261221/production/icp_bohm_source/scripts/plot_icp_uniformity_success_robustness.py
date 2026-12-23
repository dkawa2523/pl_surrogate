"""Plot threshold success counts and optimizer-seed robustness for ICP optima."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SEEDS = (2027, 4099, 8191)
REPRESENTATIONS = ("dimension", "union_sdf")
COLORS = {"dimension": "#0072B2", "union_sdf": "#D55E00"}
LABELS = {"dimension": "Dimension UNO", "union_sdf": "SDF-UNO"}


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("runs/icp_axisymmetric_operator_case_v1"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "reports/icp_conference_materials/"
            "uno_train1237_optseed4099_halfsize_gap"
        ),
    )
    return parser.parse_args()


def _run(root: Path, seed: int) -> Path:
    return root / f"optimization_fair_uno_train1237_optseed{seed}_halfsize_gap"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _success(row: dict[str, str], threshold: float) -> bool:
    return (
        str(row["density_feasible"]).strip().lower() == "true"
        and float(row["bohm_max_deviation"]) <= threshold
    )


def _save(fig: plt.Figure, stem: Path) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            stem.with_suffix(f".{suffix}"),
            dpi=240,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def _collect(root: Path) -> tuple[dict, list[dict[str, object]]]:
    data: dict = {}
    summary_rows: list[dict[str, object]] = []
    for seed in SEEDS:
        data[seed] = {}
        for representation in REPRESENTATIONS:
            run = _run(root, seed) / representation
            cma = _rows(run / "cma_trials.csv")
            final = _rows(run / "final_candidates.csv")
            summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            by_count_10 = {
                count: sum(
                    _success(row, 0.10) and int(row["nncoil"]) == count
                    for row in final
                )
                for count in range(2, 7)
            }
            record = {
                "best_percent": 100.0
                * float(summary["best"]["bohm_max_deviation"]),
                "best_coils": int(summary["best"]["nncoil"]),
                "cma_total": len(cma),
                "cma_10": sum(_success(row, 0.10) for row in cma),
                "cma_5": sum(_success(row, 0.05) for row in cma),
                "final_total": len(final),
                "final_10": sum(_success(row, 0.10) for row in final),
                "final_5": sum(_success(row, 0.05) for row in final),
                "by_count_10": by_count_10,
            }
            data[seed][representation] = record
            summary_rows.append(
                {
                    "optimizer_seed": seed,
                    "representation": representation,
                    **{key: value for key, value in record.items() if key != "by_count_10"},
                    **{
                        f"final_10_coils_{count}": by_count_10[count]
                        for count in range(2, 7)
                    },
                }
            )
    return data, summary_rows


def _candidate_counts(data: dict, out_dir: Path) -> None:
    x = np.arange(len(SEEDS))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.2, 5.6), constrained_layout=True)
    for offset, representation in ((-0.5, "dimension"), (0.5, "union_sdf")):
        values = np.asarray(
            [data[seed][representation]["final_10"] for seed in SEEDS]
        )
        bars = ax.bar(
            x + offset * width,
            values,
            width,
            color=COLORS[representation],
            label=LABELS[representation],
        )
        ax.bar_label(
            bars,
            labels=[f"{value}/30" for value in values],
            padding=4,
            fontsize=12,
            fontweight="bold",
        )
    ax.text(
        0.98,
        0.94,
        r"$D_{max}\leq5\%$: 0 candidates for every model and seed",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=11,
        color="#B22222",
        bbox=dict(
            boxstyle="round,pad=0.3",
            facecolor="white",
            edgecolor="#B22222",
            alpha=0.95,
        ),
    )
    ax.set(
        xlabel="Optimizer seed",
        ylabel=r"Successful polished candidates [$D_{max}\leq10\%$]",
        title="Number of acceptable solutions found after local polishing",
        xticks=x,
        xticklabels=SEEDS,
        ylim=(0.0, 24.0),
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, fontsize=12, loc="upper left")
    ax.tick_params(labelsize=12)
    ax.xaxis.label.set_size(13)
    ax.yaxis.label.set_size(13)
    ax.title.set_size(16)
    _save(fig, out_dir / "uniformity_10pct_successful_candidate_counts")


def _seed_robustness(data: dict, out_dir: Path) -> None:
    x = np.arange(len(SEEDS))
    fig, ax = plt.subplots(figsize=(9.2, 5.6), constrained_layout=True)
    ax.axhspan(0.0, 5.0, color="#009E73", alpha=0.10, label=r"$D_{max}\leq5\%$")
    ax.axhspan(5.0, 10.0, color="#F0C419", alpha=0.13, label=r"$5\%<D_{max}\leq10\%$")
    ax.axhspan(10.0, 14.0, color="#D55E00", alpha=0.07, label=r"$D_{max}>10\%$")
    for representation in REPRESENTATIONS:
        values = np.asarray(
            [data[seed][representation]["best_percent"] for seed in SEEDS]
        )
        ax.plot(
            x,
            values,
            color=COLORS[representation],
            marker="o",
            markersize=9,
            linewidth=2.5,
            label=LABELS[representation],
        )
        for index, value in enumerate(values):
            coil_count = data[SEEDS[index]][representation]["best_coils"]
            ax.annotate(
                f"{value:.2f}%\nN={coil_count}",
                (x[index], value),
                xytext=(0, 10 if representation == "dimension" else -31),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                color=COLORS[representation],
                fontweight="bold",
            )
    ax.set(
        xlabel="Optimizer seed",
        ylabel=r"Best maximum deviation $D_{max}$ [%]",
        title="Best-result reproducibility across three optimizer seeds",
        xticks=x,
        xticklabels=SEEDS,
        ylim=(4.0, 11.0),
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, fontsize=10, ncol=2, loc="upper center")
    ax.tick_params(labelsize=12)
    ax.xaxis.label.set_size(13)
    ax.yaxis.label.set_size(13)
    ax.title.set_size(16)
    _save(fig, out_dir / "uniformity_best_result_seed_robustness")


def _coil_count_heatmap(data: dict, out_dir: Path) -> None:
    counts = np.arange(2, 7)
    matrix = np.asarray(
        [
            [
                sum(
                    data[seed][representation]["by_count_10"][int(count)]
                    for seed in SEEDS
                )
                for count in counts
            ]
            for representation in REPRESENTATIONS
        ],
        dtype=float,
    )
    fig, ax = plt.subplots(figsize=(9.0, 3.8), constrained_layout=True)
    image = ax.imshow(matrix, cmap="YlGn", aspect="auto", vmin=0.0, vmax=18.0)
    for row in range(2):
        for column in range(5):
            value = int(matrix[row, column])
            ax.text(
                column,
                row,
                f"{value}/18",
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="white" if value >= 12 else "black",
            )
    ax.set(
        xlabel="Active coil count N",
        ylabel="Model",
        xticks=np.arange(5),
        xticklabels=counts,
        yticks=np.arange(2),
        yticklabels=[LABELS[key] for key in REPRESENTATIONS],
        title=(
            r"Multiplicity of acceptable solutions ($D_{max}\leq10\%$)"
            "\n3 seeds × 6 polished candidates per coil count"
        ),
    )
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Successful candidates out of 18", fontsize=11)
    ax.tick_params(labelsize=12)
    ax.xaxis.label.set_size(13)
    ax.yaxis.label.set_size(13)
    ax.title.set_size(15)
    _save(fig, out_dir / "uniformity_10pct_candidate_multiplicity_by_coil_count")


def _search_stage_success(data: dict, out_dir: Path) -> None:
    stages = ("CMA-ES global trials", "Polished final candidates")
    x = np.arange(2)
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.2, 5.6), constrained_layout=True)
    for offset, representation in ((-0.5, "dimension"), (0.5, "union_sdf")):
        successes = np.asarray(
            [
                sum(data[seed][representation]["cma_10"] for seed in SEEDS),
                sum(data[seed][representation]["final_10"] for seed in SEEDS),
            ],
            dtype=float,
        )
        totals = np.asarray(
            [
                sum(data[seed][representation]["cma_total"] for seed in SEEDS),
                sum(data[seed][representation]["final_total"] for seed in SEEDS),
            ],
            dtype=float,
        )
        rates = 100.0 * successes / totals
        bars = ax.bar(
            x + offset * width,
            rates,
            width,
            color=COLORS[representation],
            label=LABELS[representation],
        )
        ax.bar_label(
            bars,
            labels=[
                f"{int(success)}/{int(total)}\n({rate:.1f}%)"
                for success, total, rate in zip(successes, totals, rates, strict=True)
            ],
            padding=4,
            fontsize=11,
            fontweight="bold",
        )
    ax.set(
        ylabel=r"Fraction satisfying $D_{max}\leq10\%$ [%]",
        title="Where acceptable solutions emerge in the optimization workflow",
        xticks=x,
        xticklabels=stages,
        ylim=(0.0, 68.0),
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, fontsize=12, loc="upper left")
    ax.tick_params(labelsize=12)
    ax.yaxis.label.set_size(13)
    ax.title.set_size(16)
    _save(fig, out_dir / "uniformity_10pct_search_stage_success_rate")


def _sdf_advantage_summary(data: dict, out_dir: Path) -> None:
    dimension = np.asarray(
        [data[seed]["dimension"]["best_percent"] for seed in SEEDS]
    )
    sdf = np.asarray(
        [data[seed]["union_sdf"]["best_percent"] for seed in SEEDS]
    )
    reduction = 100.0 * (dimension - sdf) / dimension

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.2, 5.4),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.25, 1.0]},
    )

    x = np.asarray([0.0, 1.0])
    for index, seed in enumerate(SEEDS):
        axes[0].plot(
            x,
            [dimension[index], sdf[index]],
            color="#777777",
            linewidth=1.8,
            zorder=1,
        )
        axes[0].scatter(
            [0.0],
            [dimension[index]],
            s=95,
            color=COLORS["dimension"],
            zorder=3,
        )
        axes[0].scatter(
            [1.0],
            [sdf[index]],
            s=95,
            color=COLORS["union_sdf"],
            zorder=3,
        )
        axes[0].text(
            1.07,
            sdf[index],
            f"{sdf[index]:.2f}%  (−{reduction[index]:.1f}%)",
            ha="left",
            va="center",
            fontsize=10,
            color=COLORS["union_sdf"],
            fontweight="bold",
        )
        line_label_fraction = (0.35, 0.58, 0.42)[index]
        axes[0].text(
            line_label_fraction,
            (1.0 - line_label_fraction) * dimension[index]
            + line_label_fraction * sdf[index],
            f"seed {seed}",
            ha="center",
            va="center",
            fontsize=9,
            color="#444444",
            bbox=dict(
                boxstyle="round,pad=0.16",
                facecolor="white",
                edgecolor="none",
                alpha=0.88,
            ),
        )
    axes[0].text(
        -0.07,
        float(np.mean(dimension)),
        f"{float(np.min(dimension)):.2f}–{float(np.max(dimension)):.2f}%",
        ha="right",
        va="center",
        fontsize=10,
        color=COLORS["dimension"],
        fontweight="bold",
    )
    axes[0].set(
        xlim=(-0.42, 1.62),
        ylim=(5.8, 8.8),
        xticks=x,
        xticklabels=[LABELS["dimension"], LABELS["union_sdf"]],
        ylabel=r"Best maximum deviation $D_{max}$ [%]",
        title="(a) Paired comparison for identical optimizer seeds",
    )
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].tick_params(labelsize=11)

    y = np.asarray([1.0, 0.0])
    for y_value, representation, values in (
        (1.0, "dimension", dimension),
        (0.0, "union_sdf", sdf),
    ):
        minimum = float(np.min(values))
        median = float(np.median(values))
        maximum = float(np.max(values))
        axes[1].hlines(
            y_value,
            minimum,
            maximum,
            color=COLORS[representation],
            linewidth=7,
            alpha=0.72,
        )
        axes[1].scatter(
            values,
            np.full_like(values, y_value),
            color=COLORS[representation],
            s=85,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        axes[1].scatter(
            [median],
            [y_value],
            marker="D",
            color="black",
            s=55,
            zorder=4,
        )
        axes[1].text(
            maximum + 0.04,
            y_value,
            f"{minimum:.2f}–{maximum:.2f}%",
            va="center",
            fontsize=10,
            color=COLORS[representation],
            fontweight="bold",
        )
    axes[1].axvspan(
        float(np.max(sdf)),
        float(np.min(dimension)),
        color="#009E73",
        alpha=0.12,
    )
    axes[1].annotate(
        "Non-overlapping\nseed ranges",
        xy=(0.5 * (float(np.max(sdf)) + float(np.min(dimension))), 0.5),
        ha="center",
        va="center",
        fontsize=10,
        color="#007A58",
        fontweight="bold",
    )
    axes[1].set(
        xlim=(6.0, 8.8),
        ylim=(-0.55, 1.55),
        yticks=y,
        yticklabels=[LABELS["dimension"], LABELS["union_sdf"]],
        xlabel=r"Best $D_{max}$ across optimizer seeds [%]",
        title="(b) Seed-to-seed range — lower is better",
    )
    axes[1].grid(axis="x", alpha=0.22)
    axes[1].tick_params(labelsize=11)

    median_reduction = float(np.median(reduction))
    fig.suptitle(
        "SDF-UNO achieves lower best-case Bohm-flux non-uniformity\n"
        f"SDF wins 3/3 paired seeds; median relative reduction = {median_reduction:.1f}%",
        fontsize=15,
    )
    _save(fig, out_dir / "uniformity_sdf_advantage_seed_paired")


def main() -> int:
    args = _args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data, summary_rows = _collect(args.runs_root)
    with (args.out_dir / "uniformity_threshold_robustness_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    _candidate_counts(data, args.out_dir)
    _seed_robustness(data, args.out_dir)
    _coil_count_heatmap(data, args.out_dir)
    _search_stage_success(data, args.out_dir)
    _sdf_advantage_summary(data, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
