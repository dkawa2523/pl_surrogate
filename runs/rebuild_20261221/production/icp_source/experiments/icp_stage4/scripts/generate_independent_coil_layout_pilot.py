"""Generate the 150-case independent-coil ICP pilot design.

This script creates geometry and process inputs only.  It deliberately does
not synthesize plasma targets: every case remains ``pending_high_fidelity``
until an ICP solver export is attached and converted by the normal pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.icp_stage4.independent_coil_layout import IndependentCoilLayout


LAYOUT_FIELDS = [
    "case_id",
    "coil_index",
    "active",
    "order",
    "r_min",
    "r_max",
    "z_min",
    "z_max",
    "r_center",
    "z_center",
    "width",
    "height",
    "pitch",
]


def _read_process_pairs(index_path: Path) -> list[tuple[float, float]]:
    with index_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    pairs = sorted({(float(row["pp"]), float(row["pp0"])) for row in rows})
    if len(pairs) < 3:
        raise ValueError("source index must contain at least three process pairs")
    values = np.asarray(pairs, dtype=np.float64)
    lo = np.min(values, axis=0)
    span = np.maximum(np.max(values, axis=0) - lo, 1.0e-12)
    normalized = (values - lo) / span
    targets = np.asarray(((0.2, 0.2), (0.5, 0.5), (0.8, 0.8)), dtype=np.float64)
    chosen: list[int] = []
    for target in targets:
        distance = np.sum((normalized - target) ** 2, axis=1)
        for index in np.argsort(distance):
            if int(index) not in chosen:
                chosen.append(int(index))
                break
    return [pairs[index] for index in chosen]


def _independent_centers(
    rng: np.random.Generator,
    *,
    coil_count: int,
    width: float,
    r_bounds: tuple[float, float],
    min_gap_fraction: float,
) -> tuple[float, ...]:
    minimum_pitch = width * (1.0 + min_gap_fraction)
    free_span = (r_bounds[1] - r_bounds[0] - width) - (coil_count - 1) * minimum_pitch
    if free_span <= 0.0:
        raise ValueError("requested coil count and width do not fit radial bounds")
    # Two edge margins and N-1 additional gaps share the remaining chamber
    # span.  Dirichlet sampling covers compact, shifted and uneven layouts
    # without rejection loops or coil-label dependence.
    extras = rng.dirichlet(np.full(coil_count + 1, 0.8)) * free_span
    centers = [r_bounds[0] + 0.5 * width + extras[0]]
    for index in range(coil_count - 1):
        centers.append(centers[-1] + minimum_pitch + extras[index + 1])
    return tuple(float(value) for value in centers)


def build_layouts(seed: int = 411) -> list[tuple[str, str, IndependentCoilLayout]]:
    rng = np.random.default_rng(seed)
    layouts: list[tuple[str, str, IndependentCoilLayout]] = []
    r_bounds = (2.0, 30.0)
    for coil_count in range(2, 7):
        for design_index in range(10):
            width = float(rng.uniform(0.65, 1.35))
            zzc = float(rng.uniform(0.5, 4.5))
            z_center = 14.0 + zzc + 0.5 * width
            kind = "regular_anchor" if design_index < 2 else "independent_irregular"
            if kind == "regular_anchor":
                edge_fraction = 0.12 if design_index == 0 else 0.30
                left = r_bounds[0] + 0.5 * width + edge_fraction * 5.0
                right = r_bounds[1] - 0.5 * width - edge_fraction * 5.0
                centers = tuple(float(value) for value in np.linspace(left, right, coil_count))
            else:
                centers = _independent_centers(
                    rng,
                    coil_count=coil_count,
                    width=width,
                    r_bounds=r_bounds,
                    min_gap_fraction=0.2,
                )
            layout = IndependentCoilLayout(
                centers,
                width=width,
                z_center=z_center,
                r_bounds=r_bounds,
                min_gap_fraction=0.2,
            )
            layout_id = f"layout_n{coil_count}_s{design_index + 1:02d}"
            layouts.append((layout_id, kind, layout))
    return layouts


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_designs(
    layouts: list[tuple[str, str, IndependentCoilLayout]], path: Path
) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(12.0, 11.5), sharex=True)
    for axis, coil_count in zip(axes, range(2, 7)):
        selected = [item for item in layouts if item[2].coil_count == coil_count]
        for y_index, (_, kind, layout) in enumerate(selected):
            color = "#355c9a" if kind == "regular_anchor" else "#d56a37"
            for center in layout.r_centers:
                axis.add_patch(
                    plt.Rectangle(
                        (center - 0.5 * layout.width, y_index - 0.34),
                        layout.width,
                        0.68,
                        facecolor=color,
                        edgecolor="black",
                        linewidth=0.45,
                    )
                )
        axis.set_ylim(-0.8, 9.8)
        axis.set_yticks(range(10), [f"s{i:02d}" for i in range(1, 11)])
        axis.set_ylabel(f"N={coil_count}")
        axis.grid(axis="x", color="0.88", linewidth=0.6)
    axes[-1].set_xlim(2.0, 30.0)
    axes[-1].set_xlabel("Radial position r")
    fig.suptitle("Independent-coil pilot layouts (blue: regular anchors; orange: irregular)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def generate(*, source_index: Path, output_root: Path, seed: int = 411) -> dict[str, object]:
    layouts = build_layouts(seed)
    process_pairs = _read_process_pairs(source_index)
    output_root.mkdir(parents=True, exist_ok=True)
    layout_rows: list[dict[str, object]] = []
    case_rows: list[dict[str, object]] = []
    case_layout_root = output_root / "structure" / "coil_layout"
    layout_root = output_root / "layouts"
    for layout_id, kind, layout in layouts:
        zzc = layout.z_center - 14.0 - 0.5 * layout.width
        summary: dict[str, object] = {
            "layout_id": layout_id,
            "layout_kind": kind,
            "nncoil": layout.coil_count,
            "llcoil": layout.width,
            "zzc": zzc,
        }
        for slot in range(6):
            summary[f"coil_active_{slot + 1:02d}"] = int(slot < layout.coil_count)
            summary[f"coil_r_center_{slot + 1:02d}"] = (
                layout.r_centers[slot] if slot < layout.coil_count else ""
            )
        layout_rows.append(summary)
        _write_csv(layout_root / f"{layout_id}__coil_layout.csv", layout.rows(case_id=layout_id), LAYOUT_FIELDS)
        for process_index, (pp, pp0) in enumerate(process_pairs, start=1):
            case_id = f"{layout_id}_op{process_index:02d}"
            relative_layout = Path("structure") / "coil_layout" / f"{case_id}__coil_layout.csv"
            _write_csv(case_layout_root / relative_layout.name, layout.rows(case_id=case_id), LAYOUT_FIELDS)
            row = dict(summary)
            row.update(
                {
                    "case_id": case_id,
                    "operation_id": f"op{process_index:02d}",
                    "pp": pp,
                    "pp0": pp0,
                    "coil_layout_csv": relative_layout.as_posix(),
                    "solver_status": "pending_high_fidelity",
                }
            )
            case_rows.append(row)
    layout_fields = list(layout_rows[0].keys())
    case_fields = ["case_id", "operation_id", "pp", "pp0", *layout_fields, "coil_layout_csv", "solver_status"]
    _write_csv(output_root / "layouts.csv", layout_rows, layout_fields)
    _write_csv(output_root / "cases.csv", case_rows, case_fields)
    _plot_designs(layouts, output_root / "layout_designs.png")
    summary = {
        "schema": "icp_independent_coil_layout_pilot_v1",
        "seed": seed,
        "source_process_index": str(source_index),
        "layout_count": len(layouts),
        "case_count": len(case_rows),
        "layouts_per_coil_count": 10,
        "regular_anchors_per_coil_count": 2,
        "irregular_layouts_per_coil_count": 8,
        "process_pairs": [{"pp": pp, "pp0": pp0} for pp, pp0 in process_pairs],
        "coil_count_range": [2, 6],
        "radial_bounds": [2.0, 30.0],
        "minimum_gap_fraction": 0.2,
        "targets": ["ne", "ni", "Te", "phi"],
        "targets_available": False,
        "next_required_step": "run high-fidelity ICP solver for every cases.csv row",
    }
    (output_root / "design_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_root / "README.md").write_text(
        "# Independent-coil ICP pilot\n\n"
        "This directory contains **inputs only** for 150 high-fidelity ICP cases. "
        "No plasma field is synthesized or treated as ground truth.\n\n"
        "- `layouts.csv`: 50 unique structures (N=2..6)\n"
        "- `cases.csv`: three observed-range process pairs per structure\n"
        "- `structure/coil_layout/`: established six-slot solver/converter contract\n"
        "- `layout_designs.png`: visual design audit\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-index",
        type=Path,
        default=Path("data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1/index_ignited.csv"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/designs/icp_stage4_independent_coil_layout_v1_pilot"),
    )
    parser.add_argument("--seed", type=int, default=411)
    args = parser.parse_args()
    print(json.dumps(generate(source_index=args.source_index, output_root=args.output_root, seed=args.seed), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
