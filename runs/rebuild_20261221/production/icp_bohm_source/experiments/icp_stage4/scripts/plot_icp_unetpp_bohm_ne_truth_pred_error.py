"""Plot ne truth/prediction/signed-error triplets for the four production models."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT / "src", ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from plot_icp_stage4_selected_models_truth_pred_error import (  # noqa: E402
    ModelSpec,
    _load_predictions,
    _relative_l2,
)


OUT = ROOT / "runs/icp_unetpp_bohm_case_v1/evaluation/ne_truth_prediction_error"
SPECS = (
    ModelSpec(
        "Dimension UNet++",
        "unetpp",
        ROOT / "runs/icp_unetpp_bohm_case_v1/full/dimension/unetpp/ch32_lr3e4",
    ),
    ModelSpec(
        "Dimension UNet++ Attention",
        "unetpp_attn",
        ROOT / "runs/icp_unetpp_bohm_case_v1/full/dimension/unetpp_attn/ch32_red2_lr3e4",
    ),
    ModelSpec(
        "SDF UNet++",
        "unetpp",
        ROOT / "runs/icp_unetpp_bohm_case_v1/full/sdf/unetpp/ch32_lr3e4",
    ),
    ModelSpec(
        "SDF UNet++ Attention",
        "unetpp_attn",
        ROOT / "runs/icp_unetpp_bohm_case_v1/full/sdf/unetpp_attn/ch32_red4_lr3e4",
    ),
)


def _safe(value: str) -> str:
    return value.lower().replace("++", "pp").replace(" ", "_")


def _plot_row(*, label: str, case_id: str, truth: np.ndarray, pred: np.ndarray, mask: np.ndarray, extent, path: Path) -> None:
    truth_m = np.where(mask, truth, np.nan)
    pred_m = np.where(mask, pred, np.nan)
    error = pred_m - truth_m
    field_values = np.concatenate((truth_m[np.isfinite(truth_m)], pred_m[np.isfinite(pred_m)]))
    field_lo, field_hi = np.percentile(field_values, (1.0, 99.0))
    error_lim = max(float(np.nanpercentile(np.abs(error), 99.0)), 1.0)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)
    panels = (
        ("Ground truth", truth_m, "viridis", field_lo, field_hi),
        ("Prediction", pred_m, "viridis", field_lo, field_hi),
        ("Prediction - truth", error, "coolwarm", -error_lim, error_lim),
    )
    for ax, (title, field, cmap, lo, hi) in zip(axes, panels, strict=True):
        image = ax.imshow(field, origin="lower", extent=extent, aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
        ax.set(title=title, xlabel="r", ylabel="z")
        fig.colorbar(image, ax=ax, shrink=0.82)
    rel = _relative_l2(pred_m[mask], truth_m[mask])
    fig.suptitle(f"{label} | ne [m$^{{-3}}$] | {case_id} | relative L2={rel:.4f}", fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    truth_ref = None
    case_ids_ref = None
    mask_ref = None
    extent_ref = None
    predictions: dict[str, dict[str, np.ndarray]] = {}
    per_case: dict[str, list[float]] = {}
    for spec in SPECS:
        print(f"loading {spec.label}", flush=True)
        case_ids, truth, pred, mask, extent, _ = _load_predictions(spec, "structure_holdout")
        if case_ids_ref is not None and case_ids != case_ids_ref:
            raise ValueError(f"test-case mismatch for {spec.label}")
        case_ids_ref = case_ids
        truth_ref = truth if truth_ref is None else truth_ref
        mask_ref = mask if mask_ref is None else mask_ref
        extent_ref = extent if extent_ref is None else extent_ref
        predictions[spec.label] = {case_id: pred[case_id]["ne"] for case_id in case_ids}
        for case_id in case_ids:
            per_case.setdefault(case_id, []).append(
                _relative_l2(pred[case_id]["ne"][mask], truth[case_id]["ne"][mask])
            )
    assert case_ids_ref is not None and truth_ref is not None and mask_ref is not None
    ranked = sorted(case_ids_ref, key=lambda case_id: float(np.mean(per_case[case_id])))
    case_id = ranked[len(ranked) // 2]
    rows = []
    for spec in SPECS:
        truth = truth_ref[case_id]["ne"]
        pred = predictions[spec.label][case_id]
        rel = _relative_l2(pred[mask_ref], truth[mask_ref])
        rows.append({"model": spec.label, "case_id": case_id, "ne_relative_l2": rel})
        _plot_row(
            label=spec.label,
            case_id=case_id,
            truth=truth,
            pred=pred,
            mask=mask_ref,
            extent=extent_ref,
            path=OUT / f"{_safe(spec.label)}_ne_truth_prediction_error.png",
        )
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Production-model electron-density spatial distributions",
        "",
        f"Common structure-holdout representative case: `{case_id}`.",
        "Error panels show prediction minus ground truth in physical electron-density units.",
        "",
    ]
    for row in rows:
        filename = f"{_safe(str(row['model']))}_ne_truth_prediction_error.png"
        lines += [f"## {row['model']}", "", f"Relative L2: `{float(row['ne_relative_l2']):.6f}`", "", f"[![{row['model']}]({filename})]({filename})", ""]
    lines += ["[Metrics CSV](metrics.csv)", ""]
    (OUT / "index.md").write_text("\n".join(lines), encoding="utf-8")
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
