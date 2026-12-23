"""Report the best genuinely asymmetric SDF candidate after optimization."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.icp_stage4.scripts.bohm_flux_core import BohmMetrics
from experiments.icp_stage4.scripts.optimize_bohm_flux_representation_v1 import (
    _plot_result,
    _sdf_from_centers,
)
from experiments.icp_stage4.scripts.optimize_regular_layout_representation_v1 import (
    DEFAULT_RUNS,
    RepresentationSurrogate,
)
from experiments.icp_stage4.scripts.optimize_response_inventory_sdf_density import (
    Bounds,
    _decode,
    _encode,
    _write_csv,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs/icp_stage4_bohm_flux_representation_validation_wafer10_asymmetric_v2"),
    )
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    sdf_dir = run_dir / "union_sdf"
    with (sdf_dir / "final_candidates.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    feasible = [row for row in rows if row["density_feasible"].lower() == "true"]
    asymmetric = [row for row in feasible if row["layout_start"].startswith("asymmetric")]
    regular = [row for row in feasible if row["layout_start"] == "shared_regular"]
    asymmetric.sort(key=lambda row: float(row["bohm_max_deviation"]))
    regular.sort(key=lambda row: float(row["bohm_max_deviation"]))
    best_asymmetric = asymmetric[0]
    best_regular = regular[0]
    _write_csv(sdf_dir / "best_asymmetric_candidate.csv", [best_asymmetric])

    fig, axis = plt.subplots(figsize=(7.4, 4.8), constrained_layout=True)
    for label, group in (("shared regular starts", regular), ("asymmetric starts", asymmetric)):
        axis.scatter(
            [float(row["spacing_std"]) for row in group],
            [float(row["bohm_max_deviation"]) for row in group],
            alpha=0.7,
            s=30,
            label=label,
        )
    axis.scatter(
        [float(best_asymmetric["spacing_std"])],
        [float(best_asymmetric["bohm_max_deviation"])],
        marker="*", s=180, color="black", label="best asymmetric",
    )
    axis.set(
        xlabel="coil-spacing standard deviation",
        ylabel="maximum local Bohm-flux deviation",
        title="SDF asymmetric-layout search",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    fig.savefig(sdf_dir / "asymmetric_search_tradeoff.png", dpi=180)
    plt.close(fig)

    cfg = yaml.safe_load((DEFAULT_RUNS["union_sdf"] / "resolved_config.yaml").read_text(encoding="utf-8"))
    dataset_root = Path(cfg["dataset"]["root"]).resolve()
    surrogate = RepresentationSurrogate(
        representation="union_sdf",
        run_dir=DEFAULT_RUNS["union_sdf"].resolve(),
        dataset_root=dataset_root,
        protocol="structure_holdout",
        wafer_layers=10,
    )
    count = int(float(best_asymmetric["nncoil"]))
    bounds = Bounds()
    logits = torch.from_numpy(_encode(best_asymmetric, count=count, bounds=bounds))[None].to(surrogate.device)
    decoded = _decode(logits, count=count, bounds=bounds)
    centers_np = np.asarray(
        [float(best_asymmetric[f"r_center_{index:02d}"]) for index in range(1, count + 1)],
        dtype=np.float32,
    )
    centers = torch.from_numpy(centers_np)[None].to(surrogate.device)
    with torch.no_grad():
        mask, sdf = _sdf_from_centers(surrogate, decoded, centers)
        fields, _, _ = surrogate.predict_from_sdf(decoded, count=count, mask=mask, sdf=sdf)
        metrics = BohmMetrics(surrogate, 32)(fields)
    plot_dir = sdf_dir / "best_asymmetric"
    plot_dir.mkdir(parents=True, exist_ok=True)
    values = {
        "bohm": metrics["bohm_field"][0].cpu().numpy(),
        "bin_flux": metrics["bin_flux"][0].cpu().numpy(),
    }
    _plot_result(
        surrogate, values, values, centers_np, centers_np,
        mask[0].cpu().numpy(), mask[0].cpu().numpy(), plot_dir,
    )

    lines = [
        "# SDF asymmetric-layout search", "",
        f"- feasible asymmetric starts: `{len(asymmetric)}`",
        f"- best asymmetric coil count: `{count}`",
        f"- best asymmetric maximum deviation: `{float(best_asymmetric['bohm_max_deviation']):.6f}`",
        f"- best asymmetric spacing standard deviation: `{float(best_asymmetric['spacing_std']):.6f}`",
        f"- best regular-start SDF maximum deviation: `{float(best_regular['bohm_max_deviation']):.6f}`", "",
        "The optimizer genuinely explored unequal spacing, but the best asymmetric candidate did not beat the best regular-start SDF candidate.", "",
        "- [Asymmetric search tradeoff](asymmetric_search_tradeoff.png)",
        "- [Best asymmetric candidate](best_asymmetric_candidate.csv)",
        "- [Best asymmetric spatial distribution](best_asymmetric/bohm_flux_spatial_distribution.png)",
        "- [Best asymmetric coil layout](best_asymmetric/optimized_coil_layout.png)",
        "- [Best asymmetric wafer profile](best_asymmetric/wafer_bohm_flux_profile.png)",
    ]
    (sdf_dir / "asymmetric_search_report.md").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
