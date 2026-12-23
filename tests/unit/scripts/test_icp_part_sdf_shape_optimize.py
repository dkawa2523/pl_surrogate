from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from experiments.icp_stage4.scripts.run_icp_part_sdf_shape_optimize import (
    _canonical_series_signature,
    _parse_args,
    _resolve_checkpoint_dir,
    _series_structure_descriptor,
    _sobol_unit,
    _write_structure_diversity_candidates,
)
from tests._runtime_requirements import require_torch_runtime


def test_series_backend_cannot_silently_replace_another_sampler() -> None:
    common = ["--run-dir", "run", "--out-dir", "out"]
    series = [*common, "--space-mode", "coil_series"]
    assert _parse_args(common).backend == "two_stage"
    assert _parse_args(series).backend == "structure_diversity"
    assert _parse_args([*series, "--backend", "csv", "--candidate-csv", "set.csv"]).backend == "csv"
    for args in (
        common + ["--backend", "structure_diversity"],
        series + ["--backend", "random"],
        series + ["--backend", "csv"],
        series + ["--candidate-csv", "set.csv"],
    ):
        with pytest.raises(SystemExit):
            _parse_args(args)


def test_descriptor_scaling_and_canonical_signature_ignore_inactive_geometry() -> None:
    descriptor, _, rows = _series_structure_descriptor(
        geom_param={"series.nncoil": 3.0, "series.llcoil": 1.0, "series.rrc": 3.0,
                    "series.rrce": 24.0, "series.zzc": 2.0},
        min_gap_frac=0.2,
    )
    assert descriptor.shape == (36,)
    assert np.all(np.isfinite(descriptor))
    assert np.all((descriptor >= 0.0) & (descriptor <= 1.0))
    modified = [dict(row) for row in reversed(rows)]
    for row in modified:
        if int(row["active"]) == 0:
            row["r_center"] = 12345.0

    assert _canonical_series_signature(rows) == _canonical_series_signature(modified)


@pytest.mark.torch_runtime
def test_scrambled_sobol_is_seeded_and_bounded() -> None:
    require_torch_runtime()
    first = _sobol_unit(n=16, d=4, seed=17)
    second = _sobol_unit(n=16, d=4, seed=17)

    np.testing.assert_array_equal(first, second)
    assert np.all((first >= 0.0) & (first < 1.0))
    assert np.unique(first, axis=0).shape[0] == 16


@pytest.mark.torch_runtime
def test_structure_sampler_writes_unique_geometry_candidates(tmp_path: Path) -> None:
    require_torch_runtime()
    path = tmp_path / "candidates.csv"
    args = _parse_args([
        "--run-dir", "run", "--out-dir", str(tmp_path), "--space-mode", "coil_series",
        "--n-trials", "4", "--feature-pool-size", "16",
    ])
    summary = _write_structure_diversity_candidates(
        path,
        space={"pp": (1000.0, 1000.0), "pp0": (0.02, 0.02)},
        series_space={
            "series.nncoil": (2.0, 2.0),
            "series.llcoil": (0.7, 1.1),
            "series.rrc": (2.0, 4.0),
            "series.rrce": (22.0, 26.0),
            "series.zzc": (0.5, 3.0),
        },
        args=args,
    )
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 4
    assert len({row["sampler_structure_signature"] for row in rows}) == 4
    assert summary["sampler"] == "scrambled_sobol"
    assert summary["descriptor_scaling"] == "fixed_physical"
    assert summary["condition_features_in_descriptor"] is False


def test_checkpoint_resolver_prefers_structure_holdout(tmp_path: Path) -> None:
    for protocol in ("extrap", "structure_holdout"):
        checkpoint = tmp_path / "models" / "u_no" / "eval_protocol" / protocol / "checkpoints"
        checkpoint.mkdir(parents=True)
        (checkpoint / "meta.json").write_text("{}", encoding="utf-8")

    checkpoint, protocol = _resolve_checkpoint_dir(tmp_path, "u_no", "auto")

    assert protocol == "structure_holdout"
    assert checkpoint.name == "checkpoints"
