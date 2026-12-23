"""Animate GEC-CCP conference TPE trials: ne field and synchronized loss history."""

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
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.gec_ccp.assimilation import (
    case_inputs,
    load_cases,
    load_interpolation_predictor,
)


def _rows(path: Path, method: str, noise_seed: int, optimizer_seed: int) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["method"] == method
                and int(row["noise_seed"]) == noise_seed
                and int(row["optimizer_seed"]) == optimizer_seed]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-root", type=Path, default=Path("runs/gec_ccp_ne_profile_assimilation_linear_cpu"))
    parser.add_argument("--method", default="tpe", choices=("tpe", "cmaes", "random"))
    parser.add_argument("--noise-seed", type=int, default=101)
    parser.add_argument("--optimizer-seed", type=int, default=11)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/gec_conference_materials/optimization_assets/data_assimilation_animation"))
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--dpi", type=int, default=115)
    parser.add_argument("--cpu-threads", type=int, default=20)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)

    meta = json.loads((args.case_root / "run_metadata.json").read_text(encoding="utf-8"))
    trials = _rows(args.case_root / "trials.csv", args.method, args.noise_seed, args.optimizer_seed)
    run_root = Path(meta["run_root"])
    case = load_cases(run_root)[meta["case_id"]]
    engine = load_interpolation_predictor(run_root, "fno")
    if engine.result_metadata["weights_sha256"] != meta["weights_sha256"]:
        raise ValueError("Saved trial history was generated with different model weights")
    geom, axis = case_inputs(case)
    geom_ctx = engine.geometry(geom, axis=axis)
    mask = np.asarray(geom_ctx.mask_plasma) > 0.5
    coords = np.asarray(geom_ctx.coord_grid, dtype=np.float64)
    extent = [1000 * float(coords[0].min()), 1000 * float(coords[0].max()),
              1000 * float(coords[1].min()), 1000 * float(coords[1].max())]

    stem = f"assimilation_{args.method}_noise{args.noise_seed}_opt{args.optimizer_seed}"
    fields_list = []
    for index, row in enumerate(trials):
        cond = {"PP0": float(row["PP0"]), "PA": float(row["PA"]),
                "gamma": float(row["gamma"]), "Td": float(meta["truth_cond"]["Td"])}
        result = engine.predict(cond=cond, geom=geom, axis=axis)
        fields_list.append(np.squeeze(np.asarray(result.fields_phys["ne"], dtype=np.float32)))
        if index == 0 or (index + 1) % 20 == 0:
            print(f"predicted fields: {index + 1}/{len(trials)}", flush=True)
    fields = np.stack(fields_list)

    losses = np.asarray([float(row["objective_value"]) for row in trials])
    running = np.minimum.accumulate(losses)
    scale = 1e15
    vmax = float(np.quantile(fields[:, mask] / scale, 0.995))
    fig, (ax_field, ax_loss) = plt.subplots(1, 2, figsize=(11.6, 4.6), constrained_layout=True)
    image = ax_field.imshow(np.where(mask, fields[0] / scale, np.nan), origin="lower", extent=extent,
                            aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
    fig.colorbar(image, ax=ax_field, label=r"$n_e$ [$10^{15}$ m$^{-3}$]")
    ax_field.set(xlabel="r [mm]", ylabel="z [mm]", title="Predicted electron-density field")
    ax_field.axhline(1000 * float(meta["z_m"]), color="white", ls=":", lw=1.2, alpha=.9)
    info = ax_field.text(.02, .98, "", transform=ax_field.transAxes, va="top", color="white",
                         fontsize=9, bbox={"fc": "black", "alpha": .48, "ec": "none", "pad": 3})

    x = np.arange(1, len(losses) + 1)
    ax_loss.scatter(x, losses, s=17, color="#9ca3af", alpha=.45, label="All assimilation trials")
    completed = ax_loss.scatter([], [], s=20, color="#0072B2", alpha=.7, label="Completed")
    best_line, = ax_loss.plot([], [], color="#D55E00", lw=2.2, label="Best so far")
    current = ax_loss.scatter([], [], marker="X", s=85, color="#CC79A7", edgecolor="black", zorder=5)
    ax_loss.set_yscale("log")
    ax_loss.set(xlim=(0, len(losses) + 2), ylim=(max(losses.min() * .75, 1e-4), losses.max() * 1.35),
                xlabel="Trial", ylabel="Data-assimilation objective",
                title="Data-assimilation loss history")
    ax_loss.grid(which="both", alpha=.22); ax_loss.legend(frameon=False, fontsize=9)

    def update(frame: int):
        image.set_data(np.where(mask, fields[frame] / scale, np.nan))
        row = trials[frame]
        info.set_text(f"Trial {frame + 1}/{len(trials)}\nPP0={float(row['PP0']):.3f} W\n"
                      f"PA={float(row['PA']):.4f} Torr\nγ={float(row['gamma']):.4f}")
        completed.set_offsets(np.column_stack((x[:frame + 1], losses[:frame + 1])))
        best_line.set_data(x[:frame + 1], running[:frame + 1])
        current.set_offsets([[x[frame], losses[frame]]])
        return image, info, completed, best_line, current

    anim = animation.FuncAnimation(fig, update, frames=len(trials), interval=1000 / args.fps, blit=False)
    gif = args.out_dir / f"{stem}_ne_field_loss_history.gif"
    anim.save(gif, writer=animation.PillowWriter(fps=args.fps), dpi=args.dpi)
    update(len(trials) - 1)
    fig.savefig(args.out_dir / f"{stem}_ne_field_loss_history_final.png", dpi=180)
    plt.close(fig)
    output_meta = {
        "source": str(args.case_root), "case_type": "linear electron-density data assimilation",
        "method": args.method, "noise_seed": args.noise_seed, "optimizer_seed": args.optimizer_seed,
        "case_id": meta["case_id"], "model_run": str(run_root), "frames": len(trials),
        "fps": args.fps, "objective": meta["objective"], "gif": str(gif),
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(output_meta, indent=2), encoding="utf-8")
    print(gif)


if __name__ == "__main__":
    main()
