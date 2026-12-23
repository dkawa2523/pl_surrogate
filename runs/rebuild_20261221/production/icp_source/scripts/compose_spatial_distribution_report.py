#!/usr/bin/env python3
"""Compose per-field truth/prediction/error plots into one spatial report."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


VARS = ("ne", "ni", "Te", "phi")
RANKS = ("median", "p90", "worst")


def _read_case_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _select_plot(*, plot_dir: Path, rank: str, var: str, rows: list[dict[str, str]]) -> Path:
    candidates = sorted(plot_dir.glob(f"spatial_distribution_{rank}_{var}_*.png"))
    if not candidates:
        raise FileNotFoundError(f"missing {rank} plot for {var}: {plot_dir}")
    if len(candidates) == 1 or rank != "worst":
        return candidates[0]
    var_rows = [row for row in rows if str(row.get("var")) == var]
    worst = max(var_rows, key=lambda row: float(row["distribution_error_score"]))
    matching = [path for path in candidates if str(worst["case_id"]) in path.stem]
    return matching[0] if matching else candidates[0]


def compose(
    eval_root: Path,
    output_dir: Path,
    *,
    report_name: str = "ICP response-scale U-Net",
) -> list[Path]:
    eval_root = eval_root.resolve()
    output_dir = output_dir.resolve()
    plot_dir = eval_root / "plots"
    rows = _read_case_rows(eval_root / "spatial_distribution_by_case.csv")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    selected: dict[str, dict[str, Path]] = {}
    for rank in RANKS:
        selected[rank] = {}
        fig, axes = plt.subplots(len(VARS), 1, figsize=(15, 11), constrained_layout=True)
        for axis, var in zip(axes, VARS):
            source = _select_plot(plot_dir=plot_dir, rank=rank, var=var, rows=rows)
            selected[rank][var] = source
            axis.imshow(plt.imread(source))
            axis.set_title(
                f"{var} - {rank} representative "
                f"({source.stem.split('_')[-2]}_{source.stem.split('_')[-1]})"
            )
            axis.axis("off")
        fig.suptitle(
            f"{report_name}: spatial truth / prediction / absolute error - {rank}",
            fontsize=15,
        )
        png = output_dir / f"spatial_distribution_{rank}_all_fields.png"
        pdf = output_dir / f"spatial_distribution_{rank}_all_fields.pdf"
        fig.savefig(png, dpi=180, bbox_inches="tight")
        fig.savefig(pdf, bbox_inches="tight")
        plt.close(fig)
        outputs.extend([png, pdf])

    lines = [
        f"# {report_name} spatial distributions",
        "",
        "Each row shows the evaluation-generated truth, prediction, and absolute-error triplet.",
        "",
    ]
    for rank in RANKS:
        lines.extend(
            [
                f"## {rank}",
                "",
                f"[![{rank} all fields](spatial_distribution_{rank}_all_fields.png)]"
                f"(spatial_distribution_{rank}_all_fields.png)",
                "",
                f"[PDF](spatial_distribution_{rank}_all_fields.pdf)",
                "",
            ]
        )
        for var in VARS:
            source = selected[rank][var]
            relative = source.relative_to(output_dir.parent)
            lines.append(f"- `{var}`: [{source.name}](../{relative.as_posix()})")
        lines.append("")
    lines.extend(
        [
            "## Metrics",
            "",
            "- [Spatial distribution summary](../spatial_distribution_summary.csv)",
            "- [Per-case spatial metrics](../spatial_distribution_by_case.csv)",
            "- [Structure/residual correlation](../structure_residual_correlation_summary.csv)",
            "",
        ]
    )
    index_path = output_dir / "index.md"
    index_path.write_text("\n".join(lines), encoding="utf-8")
    outputs.append(index_path)
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=Path(
            "runs/icp_stage4_response_scale_v1/unet/models/unet/"
            "eval_protocol/structure_holdout/eval"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-name", default="ICP response-scale U-Net")
    args = parser.parse_args()
    output_dir = args.output_dir or (args.eval_root / "spatial_report")
    for output in compose(args.eval_root, output_dir, report_name=str(args.report_name)):
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
