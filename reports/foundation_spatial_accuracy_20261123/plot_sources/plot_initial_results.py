"""Render the completed GEC comparison and the predeclared ICP input geometries."""
from pathlib import Path
import csv
import json
import hashlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs/foundation_spatial_accuracy_20261123"


def gec_comparison():
    case_id = "case_td003_pp0_3_gamma_004__steady"
    old_path = RUN / "gec_baseline_test/test_predictions.npz"
    new_path = RUN / "gec/winner_test/test_predictions.npz"
    with np.load(old_path, allow_pickle=False) as a, np.load(new_path, allow_pickle=False) as b:
        ia, ib = a["case_ids"].tolist().index(case_id), b["case_ids"].tolist().index(case_id)
        mask = a["mask_plasma"][ia] > .5
        np.testing.assert_array_equal(mask, b["mask_plasma"][ib] > .5)
        with np.load(RUN / "gec/winner_test/coordinates.npz", allow_pickle=False) as z:
            coords = z["coord_grid"][ib]
        fig, axes = plt.subplots(2, 5, figsize=(22, 7.4), constrained_layout=True)
        for row, target in enumerate(("ne", "ni")):
            ka, kb = a["targets"].tolist().index(target), b["targets"].tolist().index(target)
            truth, old, new = a[f"true_{ka}"][ia, 0], a[f"pred_{ka}"][ia, 0], b[f"pred_{kb}"][ib, 0]
            np.testing.assert_array_equal(truth, b[f"true_{kb}"][ib, 0])
            peak = np.max(np.abs(truth[mask]))
            vmin = min(truth[mask].min(), old[mask].min(), new[mask].min())
            vmax = max(truth[mask].max(), old[mask].max(), new[mask].max())
            panels = (truth, old, new, 100 * (old-truth) / peak, 100 * (new-truth) / peak)
            titles = ("Truth", f"C: negative {100*np.mean(old[mask]<0):.3f}%",
                      f"L2: negative {100*np.mean(new[mask]<0):.3f}%", "C signed error / peak [%]", "L2 signed error / peak [%]")
            for col, (values, title) in enumerate(zip(panels, titles)):
                ax = axes[row, col]
                image = ax.pcolormesh(coords[0], coords[1], np.ma.array(values, mask=~mask),
                                     shading="auto", cmap="viridis" if col < 3 else "coolwarm",
                                     vmin=vmin if col < 3 else -10, vmax=vmax if col < 3 else 10)
                if col == 1 and np.any(old[mask] < 0):
                    ax.contour(coords[0], coords[1], np.ma.array((old < 0).astype(float), mask=~mask),
                               levels=[.5], colors=["cyan"], linewidths=.65)
                ax.set_title(f"{target}: {title}", fontsize=11)
                ax.set_xlabel("r [m]"); ax.set_ylabel("z [m]")
                if col in (2, 4):
                    fig.colorbar(image, ax=axes[row, :3] if col == 2 else axes[row, 3:],
                                 shrink=.8, label="m$^{-3}$" if col == 2 else "% of truth peak")
        fig.suptitle(f"Fixed common case: {case_id}\nShared density ranges include all three fields; cyan outlines negative C predictions. No clipping or domain reduction.", fontsize=13)
        path = OUT / "gec_density_comparison.png"
        fig.savefig(path, dpi=150); plt.close(fig)
    return path, [old_path, new_path]


def icp_geometries():
    view = ROOT / "runs/foundation_teacher_preparation_20261123/prepared_external_views/geometry485"
    ids = json.loads((view / "split_membership.json").read_text())["test"]
    rows = {row["case_id"]: row for row in csv.DictReader((view / "index_table.csv").open(encoding="utf-8-sig"))}
    geometry_path = RUN / "icp_reference/coordinates_and_domain.npz"
    with np.load(geometry_path, allow_pickle=False) as z:
        r, zz, mask = z["r_coords"], z["z_coords"], z["mask_plasma"]
    fig, axes = plt.subplots(2, 5, figsize=(18, 8), constrained_layout=True)
    for ax, case_id in zip(axes.flat, ids):
        row = rows[case_id]
        ax.pcolormesh(r, zz, np.ma.array(np.ones_like(mask), mask=mask < .5), shading="auto", cmap="Greys", vmin=0, vmax=4)
        top = float(zz.max())
        active = 0
        for i in range(1, 7):
            key = f"coil_{i:02d}_"
            if float(row[key + "active"]) == 0:
                continue
            x, y, w, h = (float(row[key + name]) for name in ("r_center", "z_center", "width", "height"))
            assert w > 0 and h > 0
            ax.add_patch(Rectangle((x-w/2, y-h/2), w, h, facecolor="#d36b30", edgecolor="black", linewidth=.6))
            top = max(top, y + h/2)
            active += 1
        ax.set(xlim=(0, 31), ylim=(0, top + .8), xlabel="r [cm]", ylabel="z [cm]")
        ax.set_title(f"{case_id.replace('layout_', '').replace('_geometry_center', '')}: {active} coils")
    fig.legend(handles=[Patch(facecolor="#d36b30", edgecolor="black", label="Declared coil rectangles"),
                        Patch(facecolor="#d0d0d0", label="Fixed plasma evaluation domain")], loc="outside lower center", ncol=2)
    fig.suptitle("Ten new physical coil geometries shared by both evaluation cohorts\nCenter10: Psp=1758.995 W, p0=0.017931 Torr; mixed30: the same geometries at three separately declared operating tuples", fontsize=13)
    path = OUT / "icp_new_geometries.png"
    fig.savefig(path, dpi=150); plt.close(fig)
    return path, [view / "index_table.csv", view / "split_membership.json", geometry_path]


if __name__ == "__main__":
    results = [gec_comparison(), icp_geometries()]
    manifest = {"producer": str(Path(__file__)), "producer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "figures": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                             "inputs": {str(s): hashlib.sha256(s.read_bytes()).hexdigest() for s in sources}}
                            for p, sources in results]}
    (OUT / "initial_figures.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps([str(p) for p, _ in results], indent=2))
