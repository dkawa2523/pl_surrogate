from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = (
    ROOT / "experiments/icp_stage4/scripts/"
    "plot_icp_axisymmetric_bohm_model_case_v1_sdf_components.py"
)


def _module():
    spec = importlib.util.spec_from_file_location("plot_model_case_v1_sdf", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def plot_module():
    return _module()


def _write_summary(path: Path, *, representation: str = "union_sdf") -> Path:
    best = {
        "representation": representation,
        "nncoil": 2,
        "source_seed": 823.0,
        "candidate_id": 1,
        "density_feasible": True,
        "bohm_max_deviation": 0.0528,
        "mean_density": 1.9e17,
        "r_center_01": 5.0,
        "z_center_01": 17.0,
        "coil_size_01": 4.0,
        "r_center_02": 12.0,
        "z_center_02": 17.0,
        "coil_size_02": 4.0,
        "r_center_03": "",
        "z_center_03": "",
        "coil_size_03": "",
    }
    path.write_text(
        json.dumps(
            {
                "representation": representation,
                "aggregation": "synthetic",
                "best": best,
                "icp_validation_status": "pending_external_solver",
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_grid(path: Path) -> Path:
    np.savez_compressed(
        path,
        r_coords=np.arange(0.5, 30.0, 1.0, dtype=np.float32),
        z_coords=np.arange(0.5, 22.0, 1.0, dtype=np.float32),
    )
    return path


def test_candidate_grid_and_component_partition_are_valid(
    plot_module, tmp_path: Path
) -> None:
    candidate = plot_module.load_candidate(_write_summary(tmp_path / "summary.json"))
    grid = plot_module.load_grid(_write_grid(tmp_path / "grid.npz"))
    geometry = plot_module.build_component_geometry(candidate, grid)

    assert candidate.coil_count == 2
    assert candidate.source_seed == 823
    assert candidate.candidate_id == 1
    assert grid.spacing_cm == pytest.approx(1.0)
    assert geometry.masks["coil_01"].sum() == 16
    assert geometry.masks["coil_02"].sum() == 16
    assert geometry.partition_cell_counts["uncovered"] == 0
    assert geometry.partition_cell_counts["multiply_covered"] == 0
    assert (
        sum(
            geometry.partition_cell_counts[name]
            for name in (
                "substrate",
                "dielectric_block",
                "plasma_domain",
                "dielectric_window",
                "upper_em_domain",
                "coil_union",
            )
        )
        == 22 * 30
    )
    assert np.min(geometry.derived_sdf_px["coil_01"]) < 0.0


def test_optimizer_union_sdf_matches_rectangle_equation(
    plot_module, tmp_path: Path
) -> None:
    candidate = plot_module.load_candidate(_write_summary(tmp_path / "summary.json"))
    grid = plot_module.load_grid(_write_grid(tmp_path / "grid.npz"))
    values = plot_module.optimizer_union_sdf_px(grid, candidate)

    r_index = int(np.where(grid.r_coords_cm == 4.5)[0][0])
    z_index = int(np.where(grid.z_coords_cm == 16.5)[0][0])
    assert values[z_index, r_index] == pytest.approx(-0.5)
    assert np.min(values) == pytest.approx(-0.5)


def test_generate_writes_conference_figures_metadata_and_manifest(
    plot_module, tmp_path: Path
) -> None:
    summary = _write_summary(tmp_path / "summary.json")
    grid = _write_grid(tmp_path / "grid.npz")
    out_dir = tmp_path / "conference" / "sdf_component_distributions"

    manifest = plot_module.generate(
        summary_path=summary,
        grid_npz=grid,
        out_dir=out_dir,
        formats=("png",),
        dpi=50,
    )

    assert manifest["artifact_id"] == plot_module.ARTIFACT_ID
    assert len(manifest["artifacts"]) == 6
    assert manifest["optimization_packs"]["formal_primary"] == {
        "role": "formal_best_known_multiseed",
        "entry": plot_module._repo_path(
            out_dir.parent / "formal_multiseed_optimization" / "index.md"
        ),
        "manifest": plot_module._repo_path(
            out_dir.parent / "formal_multiseed_optimization" / "manifest.json"
        ),
        "dimension_cma_evaluations": 67200,
        "flexible_sdf_cma_evaluations": 350160,
        "budget_comparability": "unequal_count_scaled",
    }
    assert (
        manifest["optimization_packs"]["equal_budget_fair_reference"]
        ["cma_evaluations_per_representation"]
        == 33600
    )
    assert manifest["partition_validation"]["exactly_one_component_per_grid_cell"]
    assert (
        manifest["distance_contracts"]["individual_component_and_region_sdfs"][
            "metric"
        ]
        == "four-neighbor Manhattan distance in grid-cell units"
    )
    for prefix in (
        plot_module.PHYSICAL_PREFIX,
        plot_module.NONCOIL_PREFIX,
        plot_module.EXPLAINER_PREFIX,
        plot_module.RANGE_PREFIX,
        plot_module.REGION_PREFIX,
        plot_module.UNION_PREFIX,
    ):
        assert (out_dir / f"{prefix}.png").is_file()
        metadata_path = out_dir / f"{prefix}_metadata.json"
        assert metadata_path.is_file()
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert len(metadata["outputs"]) == 1
        assert len(metadata["output_sha256"]) == 1
        assert "distance_contract" in metadata
    assert (out_dir.parent / "manifest.json").is_file()
    plt.close("all")


def test_rejects_non_union_sdf_summary(plot_module, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="representation='union_sdf'"):
        plot_module.load_candidate(
            _write_summary(tmp_path / "summary.json", representation="dimension")
        )
