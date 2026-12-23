#!/usr/bin/env python
"""Isolated conference optimization for Formal Dimension versus E1 causal EM.

Both frozen seed-1237 models receive the same number of derivative-free
objective evaluations.  Dimension searches the regular layout represented by
its seven scalar inputs.  E1 searches the same scalar envelope plus ordered
radial slack, a bounded height trend, and a bounded size trend.  The result is
a surrogate proposal only; no optimized candidate is labelled COMSOL-verified.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle
import numpy as np
import torch
from cmaes import CMA
from PIL import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.icp_stage4.scripts.bohm_flux_core import BohmMetrics  # noqa: E402
from experiments.icp_stage4.scripts.optimize_bohm_flux_sdf_500trials_v4 import (  # noqa: E402
    _coil_heights_variable_size,
    _coil_sizes,
    _independent_centers_variable_size,
)
from experiments.icp_stage4.scripts.optimize_regular_layout_representation_v1 import (  # noqa: E402
    RepresentationSurrogate,
)
from experiments.icp_stage4.scripts.optimize_response_inventory_sdf_density import (  # noqa: E402
    Bounds,
    _decode,
)
from experiments.icp_stage4.axisymmetric_vacuum_field import coil_layout_vacuum_field  # noqa: E402


DATASET = ROOT / "data/outputs_icp_stage4_plus_v43_vacuum_q3_v45"
RUNS = {
    "dimension": ROOT / "runs/icp_uno_epoch500_four_model_v47/formal_200epoch/formal_dimension/seed_1237",
    "e1": ROOT / "runs/icp_uno_causal_response_v48/final/E1_causal_em/seed_1237",
}
DEFAULT_OUT = ROOT / "reports/icp_conference_materials/icp_uno_e1_dimension_conference_v49/optimization_seed1237"
LABELS = {"dimension": "Formal Dimension", "e1": "E1 causal EM"}
COLORS = {"dimension": "#2F6BFF", "e1": "#D55E00"}
STYLES = {"dimension": "--", "e1": "-"}
MARKERS = {"dimension": "^", "e1": "s"}
INK, MID, GRID = "#182230", "#667085", "#E4E7EC"
MU0 = 4.0e-7 * math.pi


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--coil-counts", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    parser.add_argument("--sobol-candidates", type=int, default=32)
    parser.add_argument("--cma-restarts", type=int, default=2)
    parser.add_argument("--cma-generations", type=int, default=6)
    parser.add_argument("--population-size", type=int, default=8)
    parser.add_argument("--cma-sigma", type=float, default=1.25)
    parser.add_argument("--dimension-batch-size", type=int, default=8)
    parser.add_argument("--e1-batch-size", type=int, default=2)
    parser.add_argument("--density-threshold", type=float, default=1.0e17)
    parser.add_argument("--radial-bins", type=int, default=200)
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--max-height-offset-cm", type=float, default=0.50)
    parser.add_argument("--min-edge-gap-size-fraction", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=1237)
    parser.add_argument("--animation-frames", type=int, default=90)
    parser.add_argument("--animation-fps", type=float, default=12.0)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _save_figure(fig: plt.Figure, stem: Path) -> list[str]:
    outputs: list[str] = []
    for suffix in ("png", "svg"):
        path = stem.with_suffix(f".{suffix}")
        fig.savefig(path, dpi=180 if suffix == "png" else None, bbox_inches="tight", facecolor="white")
        outputs.append(path.relative_to(ROOT).as_posix())
    plt.close(fig)
    ET.parse(stem.with_suffix(".svg"))
    return outputs


def _relative_l2(prediction: np.ndarray, truth: np.ndarray) -> float:
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(truth, dtype=np.float64)
    return float(100.0 * np.linalg.norm(pred - ref) / max(np.linalg.norm(ref), 1.0e-30))


class E1LayoutSurrogate(RepresentationSurrogate):
    """RepresentationSurrogate extended with all E1 geometry/EM channels."""

    def __init__(self, run_dir: Path, *, wafer_layers: int) -> None:
        from run_entry import CAUSAL_FEATURES, _install_causal_factory

        _install_causal_factory(tuple(CAUSAL_FEATURES))
        super().__init__(
            representation="union_sdf",
            run_dir=run_dir,
            dataset_root=DATASET,
            protocol="interp",
            wafer_layers=wafer_layers,
        )
        required = {
            "part_sdf_union",
            "part_source_mean",
            "vacuum_aphi_unit",
            "vacuum_br_unit",
            "vacuum_bz_unit",
            "vacuum_bmag_unit",
            *(f"sdf_coil_{slot:02d}" for slot in range(1, 7)),
        }
        missing = sorted(required - set(self.channels))
        if missing:
            raise ValueError(f"E1 checkpoint is missing required features: {missing}")

    def _assign_raw(self, spatial: torch.Tensor, name: str, value: torch.Tensor) -> None:
        rule = dict(self.coord_scaler["channels"][name])
        kind = str(rule.get("type", "none")).strip().lower()
        if kind == "none":
            scaled = value
        elif kind == "zscore":
            scaled = (value - float(rule["mean"][0])) / float(rule["std"][0])
        elif kind == "minmax":
            lower = float(rule["min"][0])
            scaled = (value - lower) / max(float(rule["max"][0]) - lower, 1.0e-30)
        else:
            raise ValueError(f"unsupported E1 feature scaler {kind!r} for {name}")
        spatial[:, self.channels.index(name)] = scaled

    def _rectangle_sdf(
        self, centers: torch.Tensor, heights: torch.Tensor, sizes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        per_coil: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        for slot in range(centers.shape[1]):
            ll = sizes[:, slot, None, None]
            qr = torch.abs(self.r[None] - centers[:, slot, None, None]) / self.dr - 0.5 * ll / self.dr
            qz = torch.abs(self.z[None] - heights[:, slot, None, None]) / self.dz - 0.5 * ll / self.dz
            sdf = torch.relu(qr) + torch.relu(qz) + torch.minimum(torch.maximum(qr, qz), torch.zeros_like(qr)) + 1.0
            per_coil.append(sdf)
            masks.append((torch.abs(self.r[None] - centers[:, slot, None, None]) <= 0.5 * ll) & (torch.abs(self.z[None] - heights[:, slot, None, None]) <= 0.5 * ll))
        stack = torch.stack(per_coil, dim=1)
        mask = torch.stack(masks, dim=1).any(dim=1)
        return stack.amin(dim=1), stack, mask.float()

    @staticmethod
    def _elliptic_ke(parameter: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = parameter.clamp(0.0, 1.0 - 1.0e-7)
        a = torch.ones_like(m)
        b = torch.sqrt(torch.clamp(1.0 - m, min=1.0e-12))
        correction = 0.5 * m
        coefficient = 1.0
        for _ in range(16):
            c = 0.5 * (a - b)
            correction = correction + coefficient * c.square()
            next_a = 0.5 * (a + b)
            b = torch.sqrt(torch.clamp(a * b, min=1.0e-30))
            a = next_a
            coefficient *= 2.0
        k = math.pi / (2.0 * a)
        return k, k * (1.0 - correction)

    def _loop_field(
        self,
        radius: torch.Tensor,
        axial: torch.Tensor,
        *,
        softening: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r = (self.r[None] * 1.0e-2).to(torch.float32)
        z = (self.z[None] * 1.0e-2).to(torch.float32)
        a = radius[:, None, None]
        dz = z - axial[:, None, None]
        eps2 = softening[:, None, None].square()
        d2 = (a + r).square() + dz.square() + eps2
        q2 = torch.clamp((a - r).square() + dz.square() + eps2, min=1.0e-30)
        d = torch.sqrt(torch.clamp(d2, min=1.0e-30))
        m = torch.clamp(4.0 * a * torch.clamp(r, min=0.0) / d2, 0.0, 1.0 - 1.0e-7)
        k, e = self._elliptic_ke(m)
        regular_ratio = ((2.0 - m) * k - 2.0 * e) / torch.clamp(m, min=1.0e-12)
        ratio = torch.where(m < 1.0e-7, math.pi * m / 16.0, regular_ratio)
        aphi = MU0 * a * ratio / (math.pi * d)
        bz = MU0 * (k + ((a.square() - r.square() - dz.square() - eps2) / q2) * e) / (2.0 * math.pi * d)
        br_regular = MU0 * dz * (-k + ((a.square() + r.square() + dz.square() + eps2) / q2) * e) / (2.0 * math.pi * torch.clamp(r, min=1.0e-12) * d)
        axis_d2 = a.square() + dz.square() + eps2
        axis_bz = MU0 * a.square() / (2.0 * torch.clamp(axis_d2, min=1.0e-30).pow(1.5))
        on_axis = r <= 1.0e-12
        return torch.where(on_axis, torch.zeros_like(aphi), aphi), torch.where(on_axis, torch.zeros_like(br_regular), br_regular), torch.where(on_axis, axis_bz, bz)

    def _vacuum_layout(
        self, centers: torch.Tensor, heights: torch.Tensor, sizes: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        batch = int(centers.shape[0])
        shape = (batch, self.h, self.w)
        aphi = torch.zeros(shape, dtype=torch.float32, device=self.device)
        br = torch.zeros_like(aphi)
        bz = torch.zeros_like(aphi)
        offsets = (-1.0 / 3.0, 0.0, 1.0 / 3.0)
        grid_step = min(self.dr, self.dz) * 1.0e-2
        for coil in range(centers.shape[1]):
            center_r = centers[:, coil] * 1.0e-2
            center_z = heights[:, coil] * 1.0e-2
            size_m = sizes[:, coil] * 1.0e-2
            softening = torch.maximum(0.2 * size_m, torch.full_like(size_m, 0.5 * grid_step))
            for radial_offset in offsets:
                for axial_offset in offsets:
                    ai, bri, bzi = self._loop_field(
                        center_r + radial_offset * size_m,
                        center_z + axial_offset * size_m,
                        softening=softening,
                    )
                    aphi.add_(ai / 9.0)
                    br.add_(bri / 9.0)
                    bz.add_(bzi / 9.0)
        return {
            "vacuum_aphi_unit": aphi,
            "vacuum_br_unit": br,
            "vacuum_bz_unit": bz,
            "vacuum_bmag_unit": torch.sqrt(br.square() + bz.square()),
        }

    def raw_layout_features(
        self, centers: torch.Tensor, heights: torch.Tensor, sizes: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        union, active_sdfs, mask = self._rectangle_sdf(centers, heights, sizes)
        raw: dict[str, torch.Tensor] = {
            "part_sdf_union": union,
            "part_source_mean": self.source_from_centers(
                {"llcoil": sizes.mean(dim=1)}, centers=centers, heights=heights, sizes=sizes
            ),
            **self._vacuum_layout(centers, heights, sizes),
        }
        for slot in range(6):
            raw[f"sdf_coil_{slot + 1:02d}"] = (
                active_sdfs[:, slot]
                if slot < active_sdfs.shape[1]
                else torch.full_like(union, 600.0)
            )
        return raw, mask

    def predict_layout(
        self,
        decoded: dict[str, torch.Tensor],
        centers: torch.Tensor,
        heights: torch.Tensor,
        sizes: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
        raw_features, mask = self.raw_layout_features(centers, heights, sizes)
        spatial = self.static_scaled[None].expand(centers.shape[0], -1, -1, -1).clone()
        for name, value in raw_features.items():
            self._assign_raw(spatial, name, value)
        cond = self._scaled_conditions(decoded, int(centers.shape[1]))[:, :, None, None].expand(-1, -1, self.h, self.w)
        raw_prediction = self._model_forward(torch.cat((cond, spatial), dim=1))
        fields = {
            name: self._inverse(raw_prediction[:, index], name)
            for index, name in enumerate(self.output_keys)
        }
        return fields, mask, raw_features


def _dimension_surrogate(run_dir: Path, *, wafer_layers: int) -> RepresentationSurrogate:
    return RepresentationSurrogate(
        representation="dimension",
        run_dir=run_dir,
        dataset_root=DATASET,
        protocol="interp",
        wafer_layers=wafer_layers,
    )


def _vector_bounds(representation: str, count: int) -> np.ndarray:
    dimension = 6 if representation == "dimension" else 6 + count + 3
    bounds = np.tile(np.asarray([-5.0, 5.0], dtype=np.float64), (dimension, 1))
    if representation == "e1":
        bounds[6 : 6 + count + 1] = (-3.0, 3.0)
        bounds[-2:] = (-2.5, 2.5)
    return bounds


def _decode_layout(
    vectors: torch.Tensor,
    *,
    representation: str,
    count: int,
    bounds: Bounds,
    max_height_offset: float,
    gap_fraction: float,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    decoded = _decode(vectors[:, :6], count=count, bounds=bounds)
    if representation == "dimension":
        ll = decoded["llcoil"]
        span = decoded["rrce"] - decoded["rrc"]
        centers = torch.stack(
            [decoded["rrc"] + float(index) * span / float(count) + 0.5 * ll for index in range(count)], dim=1
        )
        heights = (14.0 + decoded["zzc"] + 0.5 * ll)[:, None].expand(-1, count)
        sizes = ll[:, None].expand(-1, count)
    else:
        allocation = vectors[:, 6 : 6 + count + 1]
        height_logits = vectors[:, 6 + count + 1 : 6 + count + 2]
        size_logits = vectors[:, 6 + count + 2 : 6 + count + 3]
        sizes, _ = _coil_sizes(decoded, 0.80 * size_logits, count=count, bounds=bounds)
        centers = _independent_centers_variable_size(
            decoded,
            allocation,
            sizes,
            count=count,
            bounds=bounds,
            edge_gap_size_fraction=gap_fraction,
        )
        heights, _ = _coil_heights_variable_size(
            decoded,
            centers,
            sizes,
            height_logits,
            max_height_offset=max_height_offset,
        )
    if count > 1:
        edge_gap = centers[:, 1:] - 0.5 * sizes[:, 1:] - (centers[:, :-1] + 0.5 * sizes[:, :-1])
        required = gap_fraction * torch.maximum(sizes[:, 1:], sizes[:, :-1])
        clearance = torch.min(edge_gap - required, dim=1).values
    else:
        clearance = torch.full_like(decoded["llcoil"], 1.0)
    edge_clearance = torch.minimum(
        centers[:, 0] - 0.5 * sizes[:, 0] - decoded["rrc"],
        decoded["rrce"] - centers[:, -1] - 0.5 * sizes[:, -1],
    )
    geometry_margin = torch.minimum(clearance, edge_clearance)
    return decoded, centers, heights, sizes, geometry_margin


def _objective(
    values: dict[str, torch.Tensor], geometry_margin: torch.Tensor, *, density_threshold: float
) -> tuple[torch.Tensor, torch.Tensor]:
    density_deficit = torch.relu((density_threshold - values["mean_density"]) / density_threshold)
    geometry_deficit = torch.relu(-geometry_margin)
    feasible = (values["mean_density"] >= density_threshold) & (geometry_margin >= -1.0e-5)
    rank = torch.where(
        feasible,
        values["max_deviation"],
        1000.0 + density_deficit + 10.0 * geometry_deficit,
    )
    return rank, feasible


def _public_candidate(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in {"vector", "profile"}}


def _evaluate_vectors(
    surrogate: RepresentationSurrogate,
    metric: BohmMetrics,
    vectors: list[np.ndarray],
    *,
    representation: str,
    count: int,
    args: argparse.Namespace,
    bounds: Bounds,
) -> list[dict[str, Any]]:
    batch_size = int(args.dimension_batch_size if representation == "dimension" else args.e1_batch_size)
    rows: list[dict[str, Any]] = []
    for start in range(0, len(vectors), batch_size):
        block = np.stack(vectors[start : start + batch_size]).astype(np.float32)
        tensor = torch.from_numpy(block).to(surrogate.device)
        with torch.inference_mode():
            decoded, centers, heights, sizes, geometry_margin = _decode_layout(
                tensor,
                representation=representation,
                count=count,
                bounds=bounds,
                max_height_offset=float(args.max_height_offset_cm),
                gap_fraction=float(args.min_edge_gap_size_fraction),
            )
            if representation == "dimension":
                fields, _, _ = surrogate.predict(decoded, count=count)
            else:
                if not isinstance(surrogate, E1LayoutSurrogate):
                    raise TypeError("E1 evaluation requires E1LayoutSurrogate")
                fields, _, _ = surrogate.predict_layout(decoded, centers, heights, sizes)
            values = metric(fields)
            rank, feasible = _objective(
                values, geometry_margin, density_threshold=float(args.density_threshold)
            )
        for local in range(block.shape[0]):
            item: dict[str, Any] = {
                "representation": representation,
                "nncoil": int(count),
                "rank": float(rank[local].cpu()),
                "bohm_max_deviation": float(values["max_deviation"][local].cpu()),
                "mean_bohm_flux": float(values["mean_flux"][local].cpu()),
                "mean_density": float(values["mean_density"][local].cpu()),
                "density_feasible": bool(values["mean_density"][local].cpu() >= float(args.density_threshold)),
                "geometry_feasible": bool(geometry_margin[local].cpu() >= -1.0e-5),
                "geometry_margin_cm": float(geometry_margin[local].cpu()),
                "spacing_std_cm": float(torch.std(torch.diff(centers[local]), unbiased=False).cpu()) if count > 2 else 0.0,
                "height_span_cm": float((heights[local].max() - heights[local].min()).cpu()),
                "size_span_cm": float((sizes[local].max() - sizes[local].min()).cpu()),
                "vector": block[local].copy(),
                "profile": values["bin_flux"][local].cpu().numpy().astype(np.float64),
            }
            for key, value in decoded.items():
                item[key] = float(value[local].cpu())
            for slot in range(6):
                item[f"r_center_{slot + 1:02d}"] = float(centers[local, slot].cpu()) if slot < count else ""
                item[f"z_center_{slot + 1:02d}"] = float(heights[local, slot].cpu()) if slot < count else ""
                item[f"coil_size_{slot + 1:02d}"] = float(sizes[local, slot].cpu()) if slot < count else ""
            rows.append(item)
        del tensor, fields, values
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows


def _run_search(
    representation: str, surrogate: RepresentationSurrogate, args: argparse.Namespace
) -> dict[str, Any]:
    metric = BohmMetrics(
        surrogate,
        int(args.radial_bins),
        radial_min=0.0,
        radial_max=20.0,
        radial_binning="uniform_radius",
    )
    bounds = Bounds(min_gap_fraction=float(args.min_edge_gap_size_fraction))
    history: list[dict[str, Any]] = []
    evaluation = 0
    started = time.perf_counter()
    for count in args.coil_counts:
        limits = _vector_bounds(representation, int(count))
        engine = torch.quasirandom.SobolEngine(
            dimension=limits.shape[0],
            scramble=True,
            seed=int(args.seed) + 1009 * int(count) + (0 if representation == "dimension" else 1),
        )
        unit = engine.draw(int(args.sobol_candidates)).double().cpu().numpy()
        sobol_vectors = limits[:, 0] + unit * (limits[:, 1] - limits[:, 0])
        evaluated = _evaluate_vectors(
            surrogate,
            metric,
            list(sobol_vectors),
            representation=representation,
            count=int(count),
            args=args,
            bounds=bounds,
        )
        for row in evaluated:
            row.update(stage="sobol", restart=-1, generation=-1, evaluation=evaluation)
            evaluation += 1
            history.append(row)
        elites = sorted(evaluated, key=lambda row: float(row["rank"]))
        elite_indices = np.linspace(0, max(0, min(len(elites), 8) - 1), int(args.cma_restarts), dtype=int)
        for restart, elite_index in enumerate(elite_indices):
            mean = np.asarray(elites[int(elite_index)]["vector"], dtype=np.float64)
            population = int(args.population_size)
            optimizer = CMA(
                mean=mean,
                sigma=float(args.cma_sigma) * (1.0 if restart == 0 else 0.65),
                bounds=limits,
                population_size=population,
                seed=int(args.seed) + 100_003 * int(count) + 101 * restart + (0 if representation == "dimension" else 1),
            )
            for generation in range(int(args.cma_generations)):
                vectors = [optimizer.ask() for _ in range(population)]
                block = _evaluate_vectors(
                    surrogate,
                    metric,
                    vectors,
                    representation=representation,
                    count=int(count),
                    args=args,
                    bounds=bounds,
                )
                optimizer.tell([(vector, float(row["rank"])) for vector, row in zip(vectors, block, strict=True)])
                for row in block:
                    row.update(stage="cmaes", restart=restart, generation=generation, evaluation=evaluation)
                    evaluation += 1
                    history.append(row)
        best_count = min((row for row in history if int(row["nncoil"]) == int(count)), key=lambda row: float(row["rank"]))
        print(
            f"{LABELS[representation]} N={count}: evaluations={sum(int(row['nncoil']) == int(count) for row in history)}, "
            f"best Dmax={100.0 * float(best_count['bohm_max_deviation']):.3f}%, density={float(best_count['mean_density']):.3e}",
            flush=True,
        )
    best_by_count = [
        min((row for row in history if int(row["nncoil"]) == int(count)), key=lambda row: float(row["rank"]))
        for count in args.coil_counts
    ]
    best = min(best_by_count, key=lambda row: float(row["rank"]))
    elapsed = time.perf_counter() - started
    return {
        "representation": representation,
        "radial_centers": np.asarray(metric.radial_centers, dtype=np.float64),
        "history": history,
        "best_by_count": best_by_count,
        "best": best,
        "elapsed_seconds": elapsed,
    }


def _validate_e1_input(surrogate: E1LayoutSurrogate) -> dict[str, Any]:
    with (DATASET / "index.csv").open(encoding="utf-8-sig", newline="") as handle:
        row = next(item for item in csv.DictReader(handle) if item["case_id"] == "case_g023_op03")
    count = int(float(row["nncoil"]))
    decoded = {
        key: torch.tensor([float(row[key])], device=surrogate.device, dtype=torch.float32)
        for key in ("llcoil", "rrc", "rrce", "zzc", "pp", "pp0")
    }
    ll = decoded["llcoil"]
    span = decoded["rrce"] - decoded["rrc"]
    centers = torch.stack(
        [decoded["rrc"] + float(index) * span / float(count) + 0.5 * ll for index in range(count)], dim=1
    )
    heights = (14.0 + decoded["zzc"] + 0.5 * ll)[:, None].expand(-1, count)
    sizes = ll[:, None].expand(-1, count)
    with torch.inference_mode():
        raw, _ = surrogate.raw_layout_features(centers, heights, sizes)
    structure_path = DATASET / row["structure_npz"]
    with np.load(structure_path, allow_pickle=False) as reference:
        comparisons = {
            name: _relative_l2(raw[name][0].cpu().numpy(), np.asarray(reference[name], dtype=np.float32))
            for name in (
                "vacuum_aphi_unit",
                "vacuum_br_unit",
                "vacuum_bz_unit",
                "vacuum_bmag_unit",
                "sdf_coil_01",
                "sdf_coil_02",
                "sdf_coil_03",
            )
        }
    # Cross-check the torch vacuum implementation against the production NumPy generator.
    layout = [
        {
            "r_center": float(centers[0, slot].cpu()),
            "z_center": float(heights[0, slot].cpu()),
            "width": float(sizes[0, slot].cpu()),
            "height": float(sizes[0, slot].cpu()),
            "active": 1.0,
        }
        for slot in range(count)
    ]
    numpy_vacuum = coil_layout_vacuum_field(
        r_coords=surrogate.r_np[0], z_coords=surrogate.z_np[:, 0], coils=layout, length_unit_to_m=1.0e-2, quadrature_order=3
    )
    torch_vs_numpy = {
        name: _relative_l2(raw[name][0].cpu().numpy(), numpy_vacuum[name])
        for name in ("vacuum_aphi_unit", "vacuum_br_unit", "vacuum_bz_unit", "vacuum_bmag_unit")
    }
    return {
        "case_id": row["case_id"],
        "generated_vs_training_feature_relative_l2_pct": comparisons,
        "torch_vs_production_numpy_vacuum_relative_l2_pct": torch_vs_numpy,
        "passed": bool(
            max(torch_vs_numpy.values()) < 0.10
            and max(comparisons[name] for name in comparisons if name.startswith("vacuum_")) < 0.10
            and max(comparisons[name] for name in comparisons if "sdf" in name) < 0.50
        ),
    }


def _strip_and_save(result: dict[str, Any], out_dir: Path) -> None:
    representation = str(result["representation"])
    rows = result["history"]
    csv_rows = []
    profiles = []
    vectors = []
    for row in rows:
        public = _public_candidate(row)
        public["vector_json"] = json.dumps(np.asarray(row["vector"], dtype=float).tolist(), separators=(",", ":"))
        csv_rows.append(public)
        profiles.append(np.asarray(row["profile"], dtype=np.float64))
        vectors.append(np.asarray(row["vector"], dtype=np.float64))
    _write_csv(out_dir / f"{representation}_optimization_history.csv", csv_rows)
    _write_csv(out_dir / f"{representation}_best_by_coil_count.csv", [_public_candidate(row) for row in result["best_by_count"]])
    vector_width = max(int(vector.size) for vector in vectors)
    padded_vectors = np.full((len(vectors), vector_width), np.nan, dtype=np.float64)
    vector_lengths = np.empty(len(vectors), dtype=np.int16)
    for index, vector in enumerate(vectors):
        padded_vectors[index, : vector.size] = vector
        vector_lengths[index] = int(vector.size)
    np.savez_compressed(
        out_dir / f"{representation}_candidate_payload.npz",
        profiles=np.stack(profiles),
        radial_centers=np.asarray(result["radial_centers"], dtype=np.float64),
        counts=np.asarray([int(row["nncoil"]) for row in rows], dtype=np.int16),
        ranks=np.asarray([float(row["rank"]) for row in rows]),
        deviations=np.asarray([float(row["bohm_max_deviation"]) for row in rows]),
        densities=np.asarray([float(row["mean_density"]) for row in rows]),
        feasible=np.asarray([bool(row["density_feasible"] and row["geometry_feasible"]) for row in rows]),
        vectors=padded_vectors,
        vector_lengths=vector_lengths,
    )


def _draw_layout(axis: plt.Axes, row: dict[str, Any], representation: str, *, title: str) -> None:
    count = int(row["nncoil"])
    for slot in range(count):
        size = float(row[f"coil_size_{slot + 1:02d}"])
        r = float(row[f"r_center_{slot + 1:02d}"])
        z = float(row[f"z_center_{slot + 1:02d}"])
        axis.add_patch(
            Rectangle(
                (r - size / 2.0, z - size / 2.0),
                size,
                size,
                facecolor=COLORS[representation],
                edgecolor=INK,
                linewidth=1.0,
                alpha=0.78,
            )
        )
    axis.set(xlim=(0.0, 30.0), ylim=(14.0, 22.0), xlabel="r (cm)", ylabel="z (cm)", title=title)
    axis.set_aspect("equal", adjustable="box")
    axis.grid(color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)


def _running_best_indices(rows: list[dict[str, Any]]) -> np.ndarray:
    best = np.empty(len(rows), dtype=np.int64)
    current = -1
    current_rank = np.inf
    for index, row in enumerate(rows):
        if bool(row["density_feasible"] and row["geometry_feasible"]) and float(row["rank"]) < current_rank:
            current = index
            current_rank = float(row["rank"])
        if current < 0 and float(row["rank"]) < current_rank:
            current = index
            current_rank = float(row["rank"])
        best[index] = max(current, 0)
    return best


def _make_figures(results: dict[str, dict[str, Any]], out_dir: Path, args: argparse.Namespace) -> list[str]:
    generated: list[str] = []
    best = {key: result["best"] for key, result in results.items()}
    radial = np.asarray(results["dimension"]["radial_centers"])

    fig = plt.figure(figsize=(14.8, 8.4))
    grid = fig.add_gridspec(2, 3, height_ratios=(1.0, 1.20), hspace=0.32, wspace=0.30)
    fig.suptitle("Density-constrained Bohm-flux optimization: Dimension versus E1", fontsize=18, weight="bold", color=INK)
    fig.text(0.5, 0.94, "Frozen seed-1237 surrogates; identical derivative-free evaluation budget. Surrogate proposals, not COMSOL-validated optima.", ha="center", color=MID, fontsize=10)
    _draw_layout(fig.add_subplot(grid[0, 0]), best["dimension"], "dimension", title=f"Dimension best: N={int(best['dimension']['nncoil'])}")
    _draw_layout(fig.add_subplot(grid[0, 1]), best["e1"], "e1", title=f"E1 best: N={int(best['e1']['nncoil'])}")
    bar_axis = fig.add_subplot(grid[0, 2])
    bar_values = [100.0 * float(best[key]["bohm_max_deviation"]) for key in ("dimension", "e1")]
    bars = bar_axis.bar(["Dimension", "E1"], bar_values, color=[COLORS["dimension"], COLORS["e1"]], edgecolor=INK, linewidth=0.8, width=0.62)
    for rectangle, value in zip(bars, bar_values, strict=True):
        bar_axis.text(rectangle.get_x() + rectangle.get_width() / 2, value + 0.25, f"{value:.2f}%", ha="center", va="bottom")
    bar_axis.set(title="Selected maximum local deviation", ylabel="Dmax (%)", ylim=(0.0, 1.22 * max(bar_values)))
    bar_axis.grid(axis="y", color=GRID, linewidth=0.8)
    bar_axis.spines[["top", "right"]].set_visible(False)
    profile_axis = fig.add_subplot(grid[1, :])
    for representation in ("dimension", "e1"):
        row = best[representation]
        profile = np.asarray(row["profile"])
        normalized = profile / float(row["mean_bohm_flux"])
        profile_axis.plot(
            radial,
            normalized,
            color=COLORS[representation],
            linestyle=STYLES[representation],
            marker=MARKERS[representation],
            markevery=3,
            linewidth=2.5,
            label=f"{LABELS[representation]} — Dmax {100.0 * float(row['bohm_max_deviation']):.2f}%, N={int(row['nncoil'])}",
        )
    profile_axis.axhline(1.0, color=INK, linestyle=":", linewidth=1.3, label="Area-weighted mean")
    profile_axis.set(xlabel="Wafer radius r (cm)", ylabel=r"Normalized Bohm flux $\Gamma_B/\langle\Gamma_B\rangle$", xlim=(0.0, 20.0), title="Selected wafer profiles")
    profile_axis.grid(axis="y", color=GRID, linewidth=0.8)
    profile_axis.legend(frameon=False, ncol=3)
    profile_axis.spines[["top", "right"]].set_visible(False)
    generated.extend(_save_figure(fig, out_dir / "10_optimized_design_comparison"))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), constrained_layout=True)
    for representation in ("dimension", "e1"):
        rows = results[representation]["best_by_count"]
        counts = [int(row["nncoil"]) for row in rows]
        axes[0].plot(counts, [100.0 * float(row["bohm_max_deviation"]) for row in rows], color=COLORS[representation], linestyle=STYLES[representation], marker=MARKERS[representation], linewidth=2.3, label=LABELS[representation])
        axes[1].plot(counts, [float(row["mean_density"]) / 1.0e17 for row in rows], color=COLORS[representation], linestyle=STYLES[representation], marker=MARKERS[representation], linewidth=2.3, label=LABELS[representation])
    axes[0].set(title="Best feasible Bohm non-uniformity by coil count", xlabel="Active coil count", ylabel="Dmax (%)")
    axes[1].axhline(float(args.density_threshold) / 1.0e17, color=INK, linestyle=":", linewidth=1.3, label="Density threshold")
    axes[1].set(title="Mean wafer-near density of selected candidates", xlabel="Active coil count", ylabel=r"Mean density ($10^{17}$ m$^{-3}$)")
    for axis in axes:
        axis.set_xticks(args.coil_counts)
        axis.grid(color=GRID, linewidth=0.8)
        axis.legend(frameon=False)
        axis.spines[["top", "right"]].set_visible(False)
    generated.extend(_save_figure(fig, out_dir / "11_coil_count_comparison"))

    fig, axis = plt.subplots(figsize=(10.8, 5.4), constrained_layout=True)
    max_evaluations = max(len(results[key]["history"]) for key in results)
    for representation in ("dimension", "e1"):
        rows = results[representation]["history"]
        best_indices = _running_best_indices(rows)
        running = np.asarray([100.0 * float(rows[index]["bohm_max_deviation"]) for index in best_indices])
        axis.plot(np.arange(1, len(rows) + 1), running, color=COLORS[representation], linestyle=STYLES[representation], linewidth=2.4, label=LABELS[representation])
    axis.set(title="Optimization convergence under the same evaluation budget", xlabel="Cumulative surrogate objective evaluation", ylabel="Best feasible Dmax (%)", xlim=(1, max_evaluations))
    axis.grid(color=GRID, linewidth=0.8)
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    generated.extend(_save_figure(fig, out_dir / "12_optimization_convergence"))
    return generated


def _make_animation(results: dict[str, dict[str, Any]], out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    histories = {key: result["history"] for key, result in results.items()}
    running_indices = {key: _running_best_indices(rows) for key, rows in histories.items()}
    frame_count = max(12, int(args.animation_frames))
    fractions = np.linspace(0.0, 1.0, frame_count)
    # Hold the final selected state for about 1.5 seconds.
    hold = max(1, int(round(1.5 * float(args.animation_fps))))
    fractions = np.concatenate((fractions, np.ones(hold)))
    radial = np.asarray(results["dimension"]["radial_centers"])
    all_profiles = []
    for representation in ("dimension", "e1"):
        for index in running_indices[representation]:
            row = histories[representation][int(index)]
            all_profiles.append(np.asarray(row["profile"]) / float(row["mean_bohm_flux"]))
    profile_values = np.concatenate(all_profiles)
    profile_pad = 0.08 * float(np.ptp(profile_values))
    profile_ylim = (float(profile_values.min() - profile_pad), float(profile_values.max() + profile_pad))
    all_running = {
        representation: np.asarray(
            [100.0 * float(histories[representation][int(index)]["bohm_max_deviation"]) for index in running_indices[representation]]
        )
        for representation in ("dimension", "e1")
    }
    objective_ylim = (0.0, 1.10 * max(float(values.max()) for values in all_running.values()))

    fig, axes = plt.subplots(3, 2, figsize=(11.8, 10.0))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.89, bottom=0.07, hspace=0.42, wspace=0.25)
    fig.suptitle("ICP surrogate optimization: best-so-far design evolution", fontsize=17, weight="bold", color=INK)
    subtitle = fig.text(0.5, 0.93, "", ha="center", fontsize=10, color=MID)

    def update(frame: int):
        fraction = float(fractions[frame])
        subtitle.set_text(f"Synchronized search progress: {100.0 * fraction:5.1f}% — surrogate-only, density constrained")
        for column, representation in enumerate(("dimension", "e1")):
            history = histories[representation]
            upto = min(len(history) - 1, int(round(fraction * (len(history) - 1))))
            best_index = int(running_indices[representation][upto])
            row = history[best_index]
            layout_axis, profile_axis, convergence_axis = axes[0, column], axes[1, column], axes[2, column]
            layout_axis.clear()
            profile_axis.clear()
            convergence_axis.clear()
            _draw_layout(layout_axis, row, representation, title=f"{LABELS[representation]} — best N={int(row['nncoil'])}")
            normalized = np.asarray(row["profile"]) / float(row["mean_bohm_flux"])
            profile_axis.plot(radial, normalized, color=COLORS[representation], linestyle=STYLES[representation], marker=MARKERS[representation], markevery=4, linewidth=2.3)
            profile_axis.axhline(1.0, color=INK, linestyle=":", linewidth=1.2)
            profile_axis.set(xlabel="Wafer radius r (cm)", ylabel=r"$\Gamma_B/\langle\Gamma_B\rangle$", xlim=(0.0, 20.0), ylim=profile_ylim, title=f"Best profile: Dmax={100.0 * float(row['bohm_max_deviation']):.2f}%")
            profile_axis.grid(axis="y", color=GRID, linewidth=0.7)
            profile_axis.spines[["top", "right"]].set_visible(False)
            convergence_axis.plot(np.arange(1, upto + 2), all_running[representation][: upto + 1], color=COLORS[representation], linestyle=STYLES[representation], linewidth=2.2)
            convergence_axis.scatter([upto + 1], [all_running[representation][upto]], color=COLORS[representation], s=30, zorder=3)
            convergence_axis.set(xlabel="Objective evaluation", ylabel="Best Dmax (%)", xlim=(1, len(history)), ylim=objective_ylim, title="Running best")
            convergence_axis.grid(color=GRID, linewidth=0.7)
            convergence_axis.spines[["top", "right"]].set_visible(False)
        return [subtitle, *axes.ravel()]

    animation = FuncAnimation(fig, update, frames=len(fractions), interval=1000.0 / float(args.animation_fps), blit=False)
    gif = out_dir / "13_e1_dimension_optimization_animation.gif"
    animation.save(gif, writer=PillowWriter(fps=float(args.animation_fps)), dpi=82)
    encoded = Image.open(gif)
    durations_ms: list[int] = []
    for encoded_index in range(int(getattr(encoded, "n_frames", 1))):
        encoded.seek(encoded_index)
        durations_ms.append(int(encoded.info.get("duration", 0)))
    encoded_frame_count = int(getattr(encoded, "n_frames", 1))
    encoded.close()
    update(len(fractions) - 1)
    final_png = out_dir / "13_e1_dimension_optimization_animation_final.png"
    fig.savefig(final_png, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "gif": gif.relative_to(ROOT).as_posix(),
        "final_png": final_png.relative_to(ROOT).as_posix(),
        "render_steps": int(len(fractions)),
        "frame_count": encoded_frame_count,
        "fps": float(args.animation_fps),
        "final_hold_frames": int(hold),
        "encoded_duration_seconds": float(sum(durations_ms) / 1000.0),
        "final_frame_duration_seconds": float(durations_ms[-1] / 1000.0),
    }


def _summary_payload(results: dict[str, dict[str, Any]], args: argparse.Namespace, input_validation: dict[str, Any], generated: list[str], animation: dict[str, Any]) -> dict[str, Any]:
    best = {key: _public_candidate(result["best"]) for key, result in results.items()}
    improvement = 100.0 * (
        float(best["dimension"]["bohm_max_deviation"]) - float(best["e1"]["bohm_max_deviation"])
    ) / max(float(best["dimension"]["bohm_max_deviation"]), 1.0e-30)
    evaluations = {key: len(result["history"]) for key, result in results.items()}
    return {
        "schema": "icp-uno-e1-dimension-conference-optimization-v49",
        "seed": int(args.seed),
        "dataset": str(DATASET),
        "dataset_case_count": 957,
        "checkpoint_sha256": {
            key: _sha256(run / "models/u_no/eval_protocol/interp/checkpoints/meta.json") for key, run in RUNS.items()
        },
        "objective": {
            "metric": "maximum absolute local deviation of uniform-radius-binned wafer-near Bohm flux",
            "radial_range_cm": [0.0, 20.0],
            "radial_bins": int(args.radial_bins),
            "radial_binning": "uniform_radius",
            "wafer_layers": int(args.wafer_layers),
            "density_threshold_m3": float(args.density_threshold),
        },
        "search": {
            "optimizer": "scrambled Sobol screening plus bounded CMA-ES; no gradient polish",
            "coil_counts": list(args.coil_counts),
            "sobol_candidates_per_count": int(args.sobol_candidates),
            "cma_restarts_per_count": int(args.cma_restarts),
            "cma_generations_per_restart": int(args.cma_generations),
            "population_size": int(args.population_size),
            "evaluations": evaluations,
            "equal_budget": len(set(evaluations.values())) == 1,
        },
        "layout_contract": {
            "dimension": "regular spacing, common height, common size encoded by seven scalars",
            "e1": "ordered unequal spacing plus bounded linear height and size trends",
            "height_offset_limit_cm": float(args.max_height_offset_cm),
            "minimum_edge_gap_fraction_of_larger_adjacent_size": float(args.min_edge_gap_size_fraction),
            "all_scalar_and_size_bounds": "inside observed training bounds",
        },
        "input_validation": input_validation,
        "best": best,
        "predicted_e1_dmax_improvement_pct": improvement,
        "elapsed_seconds": {key: float(result["elapsed_seconds"]) for key, result in results.items()},
        "generated_files": generated,
        "animation": animation,
        "validation_status": "surrogate_only_pending_COMSOL_validation",
        "validation_passed": bool(
            input_validation["passed"]
            and len(set(evaluations.values())) == 1
            and all(bool(best[key]["density_feasible"] and best[key]["geometry_feasible"]) for key in best)
            and all(np.all(np.diff([float(results[key]["history"][int(index)]["rank"]) for index in _running_best_indices(results[key]["history"])]) <= 1.0e-12) for key in results)
        ),
    }


def _write_report(out_dir: Path, payload: dict[str, Any]) -> None:
    dim, e1 = payload["best"]["dimension"], payload["best"]["e1"]
    text = f"""# ICP UNO E1 versus Dimension conference optimization

Overall assessment: **{'Share with caveats' if payload['validation_passed'] else 'Needs revision'}**.

Both frozen seed-1237, 200-epoch models use the same 957-case dataset and the same derivative-free evaluation budget. The optimization minimizes the maximum local deviation of the wafer-near Bohm-flux profile subject to mean density >= 1e17 m^-3.

| Model | Selected coils | Dmax | Mean density [m^-3] | Spacing std [cm] | Height span [cm] | Size span [cm] |
|---|---:|---:|---:|---:|---:|---:|
| Formal Dimension | {int(dim['nncoil'])} | {100.0 * float(dim['bohm_max_deviation']):.3f}% | {float(dim['mean_density']):.4e} | {float(dim['spacing_std_cm']):.3f} | {float(dim['height_span_cm']):.3f} | {float(dim['size_span_cm']):.3f} |
| E1 causal EM | {int(e1['nncoil'])} | {100.0 * float(e1['bohm_max_deviation']):.3f}% | {float(e1['mean_density']):.4e} | {float(e1['spacing_std_cm']):.3f} | {float(e1['height_span_cm']):.3f} | {float(e1['size_span_cm']):.3f} |

Predicted E1 Dmax improvement relative to Dimension: **{float(payload['predicted_e1_dmax_improvement_pct']):.2f}%**.

## Interpretation

- Dimension searches only layouts that its seven scalar inputs can distinguish: regular spacing, one height, and one size.
- E1 searches unequal ordered spacing and bounded height/size trends because those structures are explicitly supplied through union/per-coil SDF and quadrature-order-3 vacuum-field channels.
- Equal objective-evaluation counts make the numerical search budget comparable, although E1 has a higher-dimensional design space.
- This is a surrogate-stage optimization. The selected E1 design must be recalculated in COMSOL before making a physical-superiority or realized-regret claim.

## Validation

- E1 generated input versus training feature check passed: {payload['input_validation']['passed']}.
- Equal search budget: {payload['search']['equal_budget']} ({payload['search']['evaluations']['dimension']} evaluations/model).
- Selected candidates satisfy density and geometry constraints: {bool(dim['density_feasible'] and dim['geometry_feasible'] and e1['density_feasible'] and e1['geometry_feasible'])}.
- Running-best histories are monotone by construction and independently checked: {payload['validation_passed']}.

## Assets

- [Optimized design comparison](10_optimized_design_comparison.png)
- [Coil-count comparison](11_coil_count_comparison.png)
- [Optimization convergence](12_optimization_convergence.png)
- [Optimization animation](13_e1_dimension_optimization_animation.gif)
- [Machine-readable summary](summary.json)
- [Dimension history](dimension_optimization_history.csv)
- [E1 history](e1_optimization_history.csv)
"""
    (out_dir / "VALIDATION_REPORT.md").write_text(text, encoding="utf-8")


def main() -> int:
    args = _args()
    if args.smoke:
        args.coil_counts = [3]
        args.sobol_candidates = 4
        args.cma_restarts = 1
        args.cma_generations = 1
        args.population_size = 4
        args.animation_frames = 12
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the v49 conference optimization")
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, run in RUNS.items():
        checkpoint = run / "models/u_no/eval_protocol/interp/checkpoints/meta.json"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"incomplete {name} run: {run}")

    dimension = _dimension_surrogate(RUNS["dimension"], wafer_layers=int(args.wafer_layers))
    dimension_result = _run_search("dimension", dimension, args)
    _strip_and_save(dimension_result, out_dir)
    del dimension
    gc.collect()
    torch.cuda.empty_cache()

    e1 = E1LayoutSurrogate(RUNS["e1"], wafer_layers=int(args.wafer_layers))
    input_validation = _validate_e1_input(e1)
    (out_dir / "e1_input_validation.json").write_text(json.dumps(input_validation, indent=2), encoding="utf-8")
    if not input_validation["passed"]:
        raise RuntimeError(f"E1 generated-input validation failed: {input_validation}")
    e1_result = _run_search("e1", e1, args)
    _strip_and_save(e1_result, out_dir)

    results = {"dimension": dimension_result, "e1": e1_result}
    generated = _make_figures(results, out_dir, args)
    animation = _make_animation(results, out_dir, args)
    generated.extend([animation["gif"], animation["final_png"]])
    payload = _summary_payload(results, args, input_validation, generated, animation)
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_report(out_dir, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False), flush=True)
    return 0 if payload["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
