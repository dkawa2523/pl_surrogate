"""Animate the virtual-PAP inverse run with ne fields and loss."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.gec_ccp.assimilation import (
    case_inputs,
    load_cases,
    load_interpolation_predictor,
)


DEFAULT_RUN = Path("runs/gec_ccp_ffno_pap_inverse_example_v1")
DEFAULT_OUT = Path("reports/gec_conference_materials/optimization_assets/pap_inverse_example/field_loss_animation")


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--dpi", type=int, default=105)
    parser.add_argument("--cpu-threads", type=int, default=20)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.cpu_threads); torch.set_num_interop_threads(1)

    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    rows = _csv(args.run / "trials.csv")
    run_root = Path(summary["run_root"])
    case = load_cases(run_root)[summary["case_id"]]
    engine = load_interpolation_predictor(run_root, "ffno")
    if engine.result_metadata["weights_sha256"] != summary["weights_sha256"]:
        raise ValueError("Saved trial history was generated with different model weights")
    geom, axis = case_inputs(case)
    geom_ctx = engine.geometry(geom, axis=axis)
    mask = np.asarray(geom_ctx.mask_plasma) > .5
    coords = np.asarray(geom_ctx.coord_grid, dtype=float)
    extent = [1000 * coords[0].min(), 1000 * coords[0].max(), 1000 * coords[1].min(), 1000 * coords[1].max()]
    variables = list(summary["search_space"])
    predicted = []
    predicted_te = []
    fixed = {key: float(value) for key, value in summary["fixed_conditions"].items() if key != "geometry"}
    for index, row in enumerate(rows):
        cond = {**fixed, **{key: float(row[key]) for key in variables}}
        result = engine.predict(cond=cond, geom=geom, axis=axis)
        predicted.append(np.squeeze(np.asarray(result.fields_phys["ne"], dtype=np.float32)))
        predicted_te.append(np.squeeze(np.asarray(result.fields_phys["Te"], dtype=np.float32)))
        if index == 0 or (index + 1) % 50 == 0:
            print(f"predicted fields: {index + 1}/{len(rows)}", flush=True)
    fields = np.stack(predicted)
    te_fields = np.stack(predicted_te)

    losses = np.asarray([float(row["loss"]) for row in rows])
    running = np.minimum.accumulate(losses)
    best_index = np.empty(len(losses), dtype=int)
    incumbent = 0
    for i in range(len(losses)):
        if losses[i] < losses[incumbent]: incumbent = i
        best_index[i] = incumbent
    # Only the measured total online optimization time survives in the source run.
    # Interpolate it monotonically across completed evaluations and retain the exact final time.
    elapsed = np.linspace(0.0, float(summary["optimization_wall_s"]), len(rows))
    scale = 1e15
    vmax = float(np.quantile(fields[:, mask] / scale, .995))
    te_vmax = float(np.quantile(te_fields[:, mask], .995))
    fig = plt.figure(figsize=(11.7, 4.55), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.05, 1.0), height_ratios=(1, 1))
    ax_field = fig.add_subplot(grid[0, 0])
    ax_te = fig.add_subplot(grid[1, 0], sharex=ax_field)
    ax_loss = fig.add_subplot(grid[:, 1])
    image = ax_field.imshow(np.where(mask, fields[0] / scale, np.nan), origin="lower", extent=extent,
                            aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
    fig.colorbar(image, ax=ax_field, label=r"$n_e$ [$10^{15}$ m$^{-3}$]", pad=.02)
    ax_field.axhline(float(summary["z_mm"]), color="white", ls=":", lw=1.2)
    ax_field.set(ylabel="z [mm]", title="Electron density")
    ax_field.tick_params(labelbottom=False)
    info = ax_field.text(.02, .98, "", transform=ax_field.transAxes, va="top", color="white", fontsize=9,
                         bbox={"fc": "black", "alpha": .52, "ec": "none", "pad": 3})
    te_image = ax_te.imshow(np.where(mask, te_fields[0], np.nan), origin="lower", extent=extent,
                            aspect="auto", cmap="magma", vmin=0, vmax=te_vmax)
    fig.colorbar(te_image, ax=ax_te, label=r"$T_e$ [eV]", pad=.02)
    ax_te.axhline(float(summary["z_mm"]), color="white", ls=":", lw=1.2)
    ax_te.set(xlabel="r [mm]", ylabel="z [mm]", title="Electron temperature")
    x = np.arange(1, len(rows) + 1)
    ax_loss.scatter(x, 100 * losses, s=10, color="#a7b0ba", alpha=.32, label="All trials")
    done = ax_loss.scatter([], [], s=13, color="#0072B2", alpha=.65, label="Completed")
    best_line, = ax_loss.plot([], [], color="#D55E00", lw=2.3, label="Best so far")
    current = ax_loss.scatter([], [], marker="X", s=80, color="#CC79A7", edgecolor="black", zorder=5)
    loss_info = ax_loss.text(.98, .96, "", transform=ax_loss.transAxes, ha="right", va="top", fontsize=9,
                             bbox={"fc": "white", "alpha": .82, "ec": "none", "pad": 3})
    ax_loss.set_yscale("log")
    ax_loss.set(xlim=(0, len(rows) + 10), ylim=(100 * losses.min() * .8, 100 * losses.max() * 1.25),
                xlabel=f"{summary['optimizer']} trial", ylabel="PAP profile relative L2 [%]", title="Loss history")
    ax_loss.grid(which="both", alpha=.22)
    ax_loss.legend(frameon=False, loc="upper left")

    def update(i: int) -> None:
        image.set_data(np.where(mask, fields[i] / scale, np.nan))
        te_image.set_data(np.where(mask, te_fields[i], np.nan))
        row = rows[i]
        info.set_text(f"Trial {i + 1}/{len(rows)}\nElapsed: {elapsed[i]:.1f} s")
        done.set_offsets(np.column_stack((x[:i + 1], 100 * losses[:i + 1])))
        best_line.set_data(x[:i + 1], 100 * running[:i + 1])
        current.set_offsets([[x[i], 100 * losses[i]]])
        loss_info.set_text(
            f"PP0={float(row['PP0']):.3f} W, PA={float(row['PA']):.4f} Torr, γ={float(row.get('gamma', fixed.get('gamma'))):.4f}\n"
            f"current: {100 * losses[i]:.3f}%   best: {100 * running[i]:.3f}% (T{best_index[i] + 1})"
        )

    frames_dir = args.out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = []
    for i in range(len(rows)):
        update(i)
        path = frames_dir / f"trial_{i + 1:04d}.png"
        fig.savefig(path, dpi=args.dpi)
        frame_paths.append(path)
        if i == 0 or (i + 1) % 50 == 0: print(f"rendered frames: {i + 1}/{len(rows)}", flush=True)
    fig.savefig(args.out / f"pap_{len(rows)}trial_ne_te_loss_final.png", dpi=180)
    plt.close(fig)
    duration = max(20, round(1000 / args.fps))
    with Image.open(frame_paths[0]) as raw:
        first = raw.convert("P", palette=Image.Palette.ADAPTIVE, colors=128)
    def remaining():
        for path in frame_paths[1:]:
            with Image.open(path) as raw: yield raw.convert("P", palette=Image.Palette.ADAPTIVE, colors=128)
    gif = args.out / f"pap_{len(rows)}trial_ne_te_loss_history.gif"
    first.save(gif, save_all=True, append_images=remaining(), duration=[duration] * (len(rows) - 1) + [1800],
               optimize=False, disposal=2, loop=0)
    metadata = {"source_run": str(args.run), "frames": len(rows), "fps": args.fps, "gif": str(gif),
                "objective": summary["objective"], "measured_optimization_wall_s": summary["optimization_wall_s"],
                "elapsed_display": "linear interpolation by completed trial of the measured total wall time; final frame is exact",
                "virtual_sensor": summary["observation"], "sensor_height_mm": summary["z_mm"],
                "left_panels": ["electron density", "electron temperature"],
                "electron_temperature_color_scale": {"type": "linear", "vmin_eV": 0.0, "vmax_eV": te_vmax},
                "layout": "unchanged 11.7 x 4.55 inch canvas; left column split equally into two shorter panels",
                "density_annotation": "trial number and elapsed time only",
                "loss_annotation": "PP0, PA, gamma, current loss, and best loss",
                "loss_legend": "upper left, separated from the upper-right condition/current/best annotation"}
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(gif)


if __name__ == "__main__": main()
