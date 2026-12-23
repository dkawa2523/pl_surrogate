from __future__ import annotations

import csv
from types import SimpleNamespace

import numpy as np
import pytest

import plasma_surrogate.benchmark.runner as runner_module
from plasma_surrogate.benchmark.eval_geometry import materialize_evaluation_spatial_geometry
from plasma_surrogate.benchmark.runner import BenchmarkRunner, _PreparedBenchmark
from plasma_surrogate.core.contracts import EvaluationProtocol


def _geometry_inputs(*, dataset, h, w, **packs):
    dataset.shape = (h, w)
    return SimpleNamespace(dataset=dataset, bundle=SimpleNamespace(schemas=packs))


def _case_context(*, masks: np.ndarray, distances: np.ndarray) -> SimpleNamespace:
    n_cases, h, w = masks.shape
    case_data = np.stack([masks, distances], axis=1).astype(np.float32)
    static_data = np.stack(
        [
            np.ones((h, w), dtype=np.float32),
            np.full((h, w), 99.0, dtype=np.float32),
        ],
        axis=0,
    )
    return _geometry_inputs(
        h=h,
        w=w,
        dataset=SimpleNamespace(cases=[{"case_id": f"case-{i}"} for i in range(n_cases)]),
        case_structure_feature_pack={
            "data": case_data,
            "channels": np.asarray(["mask_plasma", "distance_any"]),
            "case_ids": np.asarray([f"case-{i}" for i in range(n_cases)]),
        },
        static_spatial_feature_pack={
            "data": static_data,
            "channels": np.asarray(["mask_plasma", "distance_any"]),
        },
        coord_feature_pack=None,
    )


def test_materialize_evaluation_geometry_prefers_case_raw_channels_in_test_order() -> None:
    masks = np.asarray(
        [
            [[1, 1], [1, 0]],
            [[1, 0], [0, 0]],
            [[0, 1], [1, 1]],
        ],
        dtype=np.float32,
    )
    distances = np.asarray(
        [
            [[0, 1], [2, 3]],
            [[4, 5], [6, 7]],
            [[8, 9], [10, 11]],
        ],
        dtype=np.float32,
    )
    context = _case_context(masks=masks, distances=distances)
    geometry = materialize_evaluation_spatial_geometry(
        context=context,
        geom_ctx=SimpleNamespace(mask_plasma=np.ones((2, 2)), distance_any=np.zeros((2, 2))),
        eval_indices=np.asarray([2, 0], dtype=np.int64),
        metric_mask_enabled=True,
        expected_eval_count=2,
    )

    assert geometry.source == "case_structure_feature_pack"
    assert geometry.mask_plasma.shape == (2, 2, 2)
    assert geometry.distance_any.shape == (2, 2, 2)
    np.testing.assert_array_equal(geometry.mask_plasma, masks[[2, 0]])
    np.testing.assert_array_equal(geometry.metric_mask, masks[[2, 0]])
    np.testing.assert_array_equal(geometry.distance_any, distances[[2, 0]])
    np.testing.assert_array_equal(
        geometry.distance_signed,
        np.where(masks[[2, 0]] > 0.5, distances[[2, 0]], -distances[[2, 0]]),
    )


def test_materialize_evaluation_geometry_broadcasts_static_fallback() -> None:
    context = _geometry_inputs(
        h=2,
        w=2,
        dataset=SimpleNamespace(cases=[{"case_id": "a"}, {"case_id": "b"}]),
        case_structure_feature_pack={
            "data": np.zeros((2, 1, 2, 2), dtype=np.float32),
            "channels": np.asarray(["mask_coil"]),
            "case_ids": np.asarray(["a", "b"]),
        },
        static_spatial_feature_pack=None,
        coord_feature_pack=None,
    )
    mask = np.asarray([[1, 1], [1, 0]], dtype=np.float32)
    distance = np.asarray([[0, 1], [2, 3]], dtype=np.float32)
    geometry = materialize_evaluation_spatial_geometry(
        context=context,
        geom_ctx=SimpleNamespace(mask_plasma=mask, distance_any=distance),
        eval_indices=np.asarray([1, 0], dtype=np.int64),
        metric_mask_enabled=False,
        expected_eval_count=2,
    )

    assert geometry.source == "geometry_context"
    assert geometry.metric_mask is None
    np.testing.assert_array_equal(geometry.mask_plasma, np.repeat(mask[None, ...], 2, axis=0))
    np.testing.assert_array_equal(geometry.distance_any, np.repeat(distance[None, ...], 2, axis=0))


def test_evaluation_geometry_composes_static_wall_and_case_part_distance() -> None:
    part_sdf = np.asarray(
        [
            [[9.0, 2.0], [-1.0, 8.0]],
            [[4.0, -3.0], [7.0, 0.5]],
        ],
        dtype=np.float32,
    )
    context = _geometry_inputs(
        h=2,
        w=2,
        dataset=SimpleNamespace(cases=[{"case_id": "a"}, {"case_id": "b"}]),
        case_structure_feature_pack={
            "data": part_sdf[:, None],
            "channels": np.asarray(["part_sdf_nearest"]),
            "case_ids": np.asarray(["a", "b"]),
        },
        static_spatial_feature_pack={
            "data": np.stack(
                [np.ones((2, 2), dtype=np.float32), np.full((2, 2), 5.0, dtype=np.float32)]
            ),
            "channels": np.asarray(["mask_plasma", "distance_any"]),
        },
        coord_feature_pack=None,
    )

    geometry = materialize_evaluation_spatial_geometry(
        context=context,
        geom_ctx=None,
        eval_indices=np.asarray([1, 0], dtype=np.int64),
        metric_mask_enabled=True,
        expected_eval_count=2,
        boundary_distance_channels=["distance_any", "part_sdf_nearest"],
    )

    assert geometry.source == "static_spatial_feature_pack+case_structure_feature_pack"
    np.testing.assert_array_equal(
        geometry.distance_any,
        np.asarray(
            [
                [[4.0, 3.0], [5.0, 0.5]],
                [[5.0, 2.0], [1.0, 5.0]],
            ],
            dtype=np.float32,
        ),
    )


def test_evaluation_geometry_rejects_missing_configured_boundary_channel() -> None:
    context = _case_context(
        masks=np.ones((1, 2, 2), dtype=np.float32),
        distances=np.zeros((1, 2, 2), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="missing configured raw channel"):
        materialize_evaluation_spatial_geometry(
            context=context,
            geom_ctx=None,
            eval_indices=np.asarray([0], dtype=np.int64),
            metric_mask_enabled=True,
            boundary_distance_channels=["distance_any", "unknown_part_sdf"],
        )


def test_materialize_evaluation_geometry_rejects_partial_case_raw_contract() -> None:
    context = _geometry_inputs(
        h=2,
        w=2,
        dataset=SimpleNamespace(cases=[{"case_id": "a"}]),
        case_structure_feature_pack={
            "data": np.ones((1, 1, 2, 2), dtype=np.float32),
            "channels": np.asarray(["mask_plasma"]),
            "case_ids": np.asarray(["a"]),
        },
        static_spatial_feature_pack=None,
        coord_feature_pack=None,
    )
    with pytest.raises(ValueError, match="missing required raw channels"):
        materialize_evaluation_spatial_geometry(
            context=context,
            geom_ctx=SimpleNamespace(mask_plasma=np.ones((2, 2)), distance_any=np.zeros((2, 2))),
            eval_indices=np.asarray([0], dtype=np.int64),
            metric_mask_enabled=True,
            expected_eval_count=1,
        )


def test_materialize_evaluation_geometry_rejects_case_id_misalignment() -> None:
    context = _case_context(
        masks=np.ones((2, 2, 2), dtype=np.float32),
        distances=np.zeros((2, 2, 2), dtype=np.float32),
    )
    context.bundle.schemas["case_structure_feature_pack"]["case_ids"] = np.asarray(["case-1", "case-0"])
    with pytest.raises(ValueError, match="exactly match dataset order"):
        materialize_evaluation_spatial_geometry(
            context=context,
            geom_ctx=None,
            eval_indices=np.asarray([1], dtype=np.int64),
            metric_mask_enabled=True,
            expected_eval_count=1,
        )


@pytest.mark.parametrize("lane", ["random", "interp", "extrap"])
def test_single_and_dual_axis_lanes_pass_case_aligned_geometry_to_eval_row(
    tmp_path,
    monkeypatch,
    lane: str,
) -> None:
    masks = np.asarray(
        [
            [[1, 1], [1, 0]],
            [[1, 0], [1, 0]],
            [[0, 1], [1, 0]],
        ],
        dtype=np.float32,
    )
    distances = np.asarray(
        [
            [[0, 1], [2, 3]],
            [[4, 5], [6, 7]],
            [[8, 9], [10, 11]],
        ],
        dtype=np.float32,
    )
    case_varying_domain = lane == "random"
    provider_matches_domain = lane == "extrap"
    if not case_varying_domain:
        masks[:] = masks[0]
        distances[:] = distances[0]
    context = _case_context(masks=masks, distances=distances)
    if case_varying_domain:
        context.bundle.schemas["case_structure_feature_pack"]["case_varying_domain"] = True
    else:
        context.bundle.schemas["case_structure_feature_pack"] = None
        context.bundle.schemas["static_spatial_feature_pack"]["data"] = np.stack([masks[0], distances[0]])
    context.cfg = {"seed": 7}
    context.bundle.schemas.update(output_layout={"vars": ["density"]}, target_role_schema={})
    context.bundle.transform_bundle = lambda _split: SimpleNamespace(to_dict=dict)
    geom_ctx = SimpleNamespace(
        mask_plasma=masks[0] if provider_matches_domain else np.ones((2, 2), dtype=np.float32),
        distance_any=np.full((2, 2), 99.0, dtype=np.float32),
        distance_signed=np.full((2, 2), 99.0, dtype=np.float32),
        bc_dir_mask=np.array([[1, 0], [0, 0]], dtype=np.float32),
        regions={"wafer_mask": np.array([[0, 1], [0, 0]], dtype=np.float32)},
    )
    dispatch = {
        "model": object(),
        "history": [],
        "pred_eval": {"density": np.zeros((2, 1, 2, 2), dtype=np.float32)},
        "true_eval": {"density": np.zeros((2, 1, 2, 2), dtype=np.float32)},
        "metrics": {"density": 0.0},
        "r2_scores": {"density": 1.0},
        "extra_artifacts": {"effective_steps": 1},
    }
    captured: dict[str, object] = {}

    dispatch.update(
        checkpoint_meta={}, prediction_config={"phi_mode": "direct", "phi_hybrid_steps": 1, "input_features": {}},
        test_case_ids=("case-2", "case-0"), held_out_path=None,
        evaluation_geometry=materialize_evaluation_spatial_geometry(
            context=context, geom_ctx=geom_ctx, eval_indices=np.asarray([2, 0]),
            metric_mask_enabled=not case_varying_domain, expected_eval_count=2,
        ),
    )
    monkeypatch.setattr(runner_module, "train_split", lambda **_kwargs: SimpleNamespace(**dispatch))
    monkeypatch.setattr(runner_module, "_inject_input_mode_metadata_into_row", lambda **_kwargs: None)
    monkeypatch.setattr(runner_module, "_attach_primary_metric_status", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(runner_module, "validation_selection_from_history", lambda _history: {})

    def _capture_eval_row(**kwargs):
        captured.update(kwargs)
        return {"model_id": "global_mlp"}

    monkeypatch.setattr(runner_module, "build_benchmark_eval_row", _capture_eval_row)
    runner = object.__new__(BenchmarkRunner)
    runner.benchmark_cfg = {
        "models": {"global_mlp": {}},
        "eval": {
            "diagnostics": {
                "spatial": {"enabled": True, "boundary_type_breakdown": True},
                "distribution": {"enabled": case_varying_domain},
            },
        },
        "inference": {},
    }
    runner.output_root = tmp_path
    runner._plot_training_history = lambda **_kwargs: object()
    context.geom_provider = SimpleNamespace(get=lambda: geom_ctx)
    prepared = _PreparedBenchmark(
        context=context, plan=EvaluationProtocol(target_vars=("density",), primary_metric="test_rmse_density"),
        active_splits={}, metric_region="all_domain" if case_varying_domain else "plasma_only",
        quality_score_cfg={}, case_pairs=None, provenance={},
        lock_hash="lock", resolved={"diagnostics_effective": {"enabled": True}},
    )
    result = runner._run_single_split_model(prepared, "global_mlp", lane)
    directory = runner._model_dir("global_mlp", lane)

    assert result.row["model_id"] == "global_mlp"
    if case_varying_domain:
        assert captured["mask_plasma"] is None
        assert captured["boundary_type_breakdown"] is False
        assert captured["bc_dir_mask"] is None
        assert result.row["evaluation_boundary_type_unavailable_reason"] == "case_varying_domain_without_case_boundary_masks"
        with (directory / "eval" / "spatial_distribution_by_case.csv").open(newline="") as f:
            distribution = list(csv.DictReader(f))
        assert [(r["case_id"], r["target_region"], float(r["n_points"])) for r in distribution] == [
            ("case-2", "plasma_only", 2.0),
            ("case-0", "plasma_only", 3.0),
        ]
        with (directory / "eval" / "spatial_error_by_case.csv").open(newline="") as f:
            spatial = list(csv.DictReader(f))
        assert any(r["region"] == "boundary_in" for r in spatial)
        assert all(r["boundary_type"] == "na" for r in spatial)
    else:
        np.testing.assert_array_equal(captured["mask_plasma"], masks[[2, 0]])
        assert result.row["evaluation_geometry_source"] == "static_spatial_feature_pack"
        with (directory / "eval" / "spatial_error_by_case.csv").open(newline="") as f:
            spatial = list(csv.DictReader(f))
        if provider_matches_domain:
            assert captured["boundary_type_breakdown"] is True
            np.testing.assert_array_equal(captured["bc_dir_mask"], geom_ctx.bc_dir_mask)
            np.testing.assert_array_equal(captured["wafer_mask"], geom_ctx.regions["wafer_mask"])
            assert "evaluation_boundary_type_unavailable_reason" not in result.row
            assert {"bc_dir", "wafer"} <= {row["boundary_type"] for row in spatial}
        else:
            assert captured["boundary_type_breakdown"] is False
            assert captured["bc_dir_mask"] is None
            assert captured["wafer_mask"] is None
            assert result.row["evaluation_boundary_type_unavailable_reason"] == "provider_domain_mismatch"
            assert any(row["region"] == "boundary_in" for row in spatial)
            assert all(row["boundary_type"] == "na" for row in spatial)
    np.testing.assert_array_equal(captured["region_mask_plasma"], masks[[2, 0]])
    np.testing.assert_array_equal(captured["distance_any"], distances[[2, 0]])
    np.testing.assert_array_equal(
        captured["distance_signed"],
        np.where(masks[[2, 0]] > 0.5, distances[[2, 0]], -distances[[2, 0]]),
    )
