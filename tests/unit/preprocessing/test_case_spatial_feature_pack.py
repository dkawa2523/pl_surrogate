from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import yaml

from plasma_surrogate.pipeline.workflows import execute
from plasma_surrogate.data.geometry_context import GeometryContext, build_signed_distance_fields
from plasma_surrogate.features.structure_feature_registry import (
    resolve_spatial_channels_for_feature_profile,
)
from plasma_surrogate.infer.features import InferenceFeatureBuilder
from plasma_surrogate.preprocessing.case_structure import load_case_structure_npz
from plasma_surrogate.preprocessing.runner import PreprocessRunner, _build_split_spatial_feature_packs
from plasma_surrogate.preprocessing.spatial_features import (
    apply_distance_transform,
    build_case_spatial_features,
    resolve_distance_transform_cfg,
    resolve_distance_transform_effective,
)
from tests._config_presets import runtime_table_only


_SHARED = ["x", "y", "mask_plasma", "distance_signed", "distance_any"]
_PART_STATIC = [*_SHARED, "normal_x", "normal_y", "curvature_proxy", "boundary_band"]
_COIL = ["mask_coil", "distance_coil", "coil_proximity"]
_VACUUM = ["vacuum_aphi_unit", "vacuum_br_unit", "vacuum_bz_unit", "vacuum_bmag_unit"]


def _read_pack(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _pack_data(path: Path, channels: list[str], shape: tuple[int, ...]) -> np.ndarray:
    pack = _read_pack(path)
    assert pack["channels"].tolist() == channels
    assert pack["data"].shape == shape
    assert np.isfinite(pack["data"]).all()
    return pack["data"]


def _write_geometry(root: Path, shape: tuple[int, int]) -> Path:
    geom = root / "geometry"
    geom.mkdir(parents=True)
    mask = np.ones(shape, dtype=np.float32)
    mask[0, :] = 0.0
    np.save(geom / "mask_plasma.npy", mask)
    np.save(geom / "eps.npy", np.ones(shape, dtype=np.float32))
    np.save(geom / "wafer_mask.npy", mask)
    return root


def _write_structure(path: Path, shape: tuple[int, int], *, coil_col: int) -> None:
    mask_plasma = np.ones(shape, dtype=np.float32)
    mask_plasma[0, :] = 0.0
    mask_coil = np.zeros(shape, dtype=np.float32)
    mask_coil[1:, coil_col] = 1.0
    np.savez_compressed(
        path,
        mask_plasma=mask_plasma,
        mask_coil=mask_coil,
        valid_field_mask=np.ones(shape, dtype=np.float32),
        outside_mask=1.0 - mask_plasma,
    )


@pytest.mark.parametrize("coord_source", ["normalized", "rz_linear"])
def test_explicit_material_channels_preserve_order_units_and_train_only_fit(tmp_path: Path, coord_source: str) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    if coord_source == "rz_linear":
        (dataset / "geometry").mkdir()
        np.save(dataset / "geometry/r_coords.npy", np.linspace(0.01, 0.04, 4, dtype=np.float32))
        np.save(dataset / "geometry/z_coords.npy", np.linspace(0.2, 0.5, 4, dtype=np.float32))
    case_ids = [f"case_{index}" for index in range(6)]
    rows = ["case_id,axis,power,fields_npz,structure_npz"]
    material = []
    for index, case_id in enumerate(case_ids):
        values = np.full((4, 4), 1.0 + index, dtype=np.float32)
        material.append(values)
        np.savez(dataset / f"{case_id}.npz", temperature=300.0 + values)
        # A fixed-domain material field needs no duplicate plasma/part masks.
        np.savez(dataset / f"{case_id}-inputs.npz", conductivity=values)
        rows.append(f"{case_id},0,{100 + index},{case_id}.npz,{case_id}-inputs.npz")
    (dataset / "index.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    config = tmp_path / "preprocess.yaml"
    config.write_text(yaml.safe_dump({
        "run_dir": str(run_dir),
        "runtime": {"input_mode": "table_plus_structure", "structure": {
            "feature_profile": "none", "adapter_mode": "grid_pack", "provider_mode": "fixed",
        }},
        "models": {"fno": {"kind": "fno"}},
        "dataset": {"type": "csv_npz", "root": str(dataset), "cond_columns": ["power"],
            "structure_npz_column": "structure_npz", "targets": [{"id": "temperature", "units": "K"}]},
        "preprocessing": {
            "coord_grid_source": coord_source,
            "split": {"fixed_interp": {"only": True, "membership": {
                "train": case_ids[:2], "val": case_ids[2:4], "test": case_ids[4:],
            }}},
            "scalers": {"target_transforms": {"temperature": {
                "value_transform": "identity", "scaler": "zscore", "fit_scope": "all",
            }}},
            "coord_features": {"enabled": True, "channels": ["conductivity", "y", "x"],
                "case_input_fields": {"conductivity": "S/m"},
                "scaling": {"enabled": True, "mode": "zscore", "fit_scope": "train_split", "mask_scope": "all"}},
        },
    }), encoding="utf-8")
    execute("prepare", config)
    assert not (dataset / "geometry/mask_plasma.npy").exists()
    grid = json.loads((run_dir / "preprocessing/schema.json").read_text())["grid_spec"]
    assert grid["domain_kind"] == "all_domain"
    assert grid["coord_source"] == coord_source
    if coord_source == "rz_linear":
        raw = np.load(run_dir / "featurization/geometry_cache/default/x_grid.npy")
        np.testing.assert_allclose(raw[0, 0], np.linspace(0.01, 0.04, 4), rtol=2e-6)
    meta = json.loads((run_dir / "preprocessing/features/case_structure_feature_pack_meta.json").read_text())
    assert meta["logical_channels"] == ["conductivity", "y", "x"]
    assert meta["case_input_fields"] == {"conductivity": "S/m"}
    with np.load(run_dir / "preprocessing/features/case_structure_feature_pack.npz") as pack:
        channel = list(pack["channels"]).index("conductivity")
        np.testing.assert_array_equal(pack["data"][:, channel], np.stack(material))
    scaler = json.loads((run_dir / "preprocessing/scalers/by_split/interp/coord_feature_scaler.json").read_text())
    assert scaler["channels"]["conductivity"]["mean"] == pytest.approx([1.5])


def test_table_only_scaler_and_evaluation_use_the_same_reference_mask(tmp_path: Path) -> None:
    dataset = _write_geometry(tmp_path / "dataset", (8, 8))
    reference_mask = np.zeros((8, 8), dtype=np.float32)
    reference_mask[:, 4:] = 1
    np.save(dataset / "geometry" / "mask_plasma.npy", 1 - reference_mask)
    variant = dataset / "variant"
    variant.mkdir()
    np.save(variant / "mask_plasma.npy", reference_mask)
    np.savez(dataset / "structure.npz", mask_plasma=1 - reference_mask)
    truth = np.where(reference_mask > 0.5, 101.0, 1.0).astype(np.float32)
    np.savez(dataset / "fields.npz", temperature=truth)
    rows = ["case_id,axis,power,fields_npz,structure_npz"]
    rows.extend(f"case_{i:03d},0,{i},fields.npz,structure.npz" for i in range(8))
    (dataset / "index.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    run_dir = tmp_path / "run"
    path = tmp_path / "run.yaml"
    config = {
        "run_dir": str(run_dir),
        "runtime": runtime_table_only(),
        "dataset": {
            "type": "csv_npz",
            "root": str(dataset),
            "geometry_root": "variant",
            "cond_columns": ["power"],
            "structure_npz_column": "structure_npz",
            "targets": [{"id": "temperature", "units": "eV"}],
        },
        "preprocessing": {
            "scalers": {"target_transforms": {
                "temperature": {"value_transform": "identity", "scaler": "zscore", "fit_scope": "plasma_only"},
            }},
        },
        "models": {"global_mlp": {"kind": "global_mlp", "phi_mode": "direct", "epochs": 1}},
    }
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    execute("prepare", path)
    execute("fit", path)
    scalers = run_dir / "preprocessing" / "scalers" / "by_split" / "random" / "y_scalers.json"
    fitted = json.loads(scalers.read_text(encoding="utf-8"))["temperature"]
    with np.load(run_dir / "eval" / "test_predictions.npz") as retained:
        evaluation_mask = retained["mask_plasma"]
        np.testing.assert_array_equal(evaluation_mask, np.broadcast_to(reference_mask, evaluation_mask.shape))
        expected_mean = float(retained["true_0"][:, 0][evaluation_mask > 0.5].mean())
    assert expected_mean == 101.0
    assert fitted["mean"] == [expected_mean]


def test_unseen_npz_grid_features_match_training_materialization(tmp_path: Path) -> None:
    shape = (6, 9)
    train_path = tmp_path / "train.npz"
    unseen_path = tmp_path / "unseen.npz"
    _write_structure(train_path, shape, coil_col=1)
    _write_structure(unseen_path, shape, coil_col=7)
    train_case = {"case_id": "train", "structure_npz": str(train_path)}
    unseen_case = {"case_id": "unseen", "structure_npz": str(unseen_path)}
    yy, xx = np.indices(shape, dtype=np.float32)
    xx *= 0.01
    yy *= 0.02
    channels = list(resolve_spatial_channels_for_feature_profile("icp_struct_spatial_v1"))
    kwargs = dict(
        channels=channels,
        coord_rows=np.column_stack((xx.ravel(), yy.ravel())),
        shape=shape,
        coil_tau=4.0,
    )
    static_data, _, saved = _build_split_spatial_feature_packs(cases=[train_case], **kwargs)
    _, expected_data, expected_meta = _build_split_spatial_feature_packs(cases=[train_case, unseen_case], **kwargs)
    assert expected_meta["coil_proximity_tau"] == saved["coil_proximity_tau"] == 4.0
    static_pack = {"data": static_data, "channels": saved["static_channels"]}
    distance_transform = {"mode": "bounded", "signed_tanh_tau": 2.5, "proximity_tau": 3.0}
    scaler = {
        "contract_version": 3,
        "input_space": "post_distance_transform",
        "distance_transform_effective": distance_transform,
        "mode": "zscore",
        "enabled": True,
        "channels": {"x": {"type": "zscore", "mean": [0.035], "std": [0.025]}},
    }
    training_source, _ = build_case_spatial_features(
        channels=channels,
        static_pack=static_pack,
        case_pack={"data": expected_data, "channels": saved["case_channels"]},
        h=shape[0],
        w=shape[1],
        distance_transform_cfg=distance_transform,
        coord_feature_scaler_artifact=scaler,
    )
    assert training_source is not None

    structure = load_case_structure_npz(BytesIO(unseen_path.read_bytes()), shape=shape, path_label=unseen_path)
    geom = GeometryContext(
        mask_plasma=structure["mask_plasma"],
        distance_any=np.zeros(shape, dtype=np.float32),
        dist0=np.zeros(shape, dtype=np.float32),
        eps=np.ones(shape, dtype=np.float32),
        coord_grid=np.stack([xx, yy]),
    )
    builder = InferenceFeatureBuilder(
        geometry_provider=object(),
        coord_feature_scaler=scaler,
        coord_feature_pack={},
        coord_distance_transform_stats={},
        grid_input_features_cfg={"distance_transform": distance_transform},
        static_spatial_feature_pack=static_pack,
        case_structure_feature_pack_meta=saved,
    )
    actual = builder.build_grid_feature_rows(geom, channels, case_structure=structure)
    expected = training_source.batch(np.asarray([1])).reshape(-1, len(channels))
    np.testing.assert_array_equal(actual, expected)
    assert actual[7 + shape[1], channels.index("coil_proximity")] == 1.0
    assert actual[1 + shape[1], channels.index("coil_proximity")] < 1.0

    with pytest.raises(ValueError, match=r"requires geom\.structure_npz"):
        builder.build_grid_feature_rows(geom, channels)
    changed_chamber = structure["mask_plasma"].copy()
    changed_chamber[1, 1] = 0.0
    with pytest.raises(ValueError, match="requires fixed static geometry features"):
        builder.build_grid_feature_rows(geom, channels, case_structure={**structure, "mask_plasma": changed_chamber})
    with pytest.raises(ValueError, match="requires structure npz keys=.*mask_coil"):
        builder.build_grid_feature_rows(
            geom, channels, case_structure={key: value for key, value in structure.items() if key != "mask_coil"}
        )


def test_case_varying_domain_fits_each_split_and_replays_grid_features(tmp_path: Path) -> None:
    shape = (9, 11)
    dataset_root = _write_geometry(tmp_path / "dataset", shape)
    cases = []
    masks = []
    for index in range(5):
        mask = np.zeros(shape, dtype=np.float32)
        mask[1 : index + 4, index : index + 5] = 1
        masks.append(mask)
        path = tmp_path / f"struct_{index}.npz"
        np.savez(path, mask_plasma=mask, valid_field_mask=mask, outside_mask=1 - mask)
        cases.append({
            "case_id": f"case_{index}",
            "split_group": f"group_{index}",
            "cond": {"power": float(index)},
            "axis": 0,
            "structure_npz": str(path),
            "y": {"phi": np.where(mask > 0.5, float(index + 1), 1000.0).astype(np.float32)},
        })
    cfg, runtime = _profile_config("geom_v1_mainline")
    cfg["cond_order"] = ["power"]
    cfg["split"].update(ratios=[0.6, 0.2, 0.2], fixed_interp={
        "membership": {"train": ["case_0", "case_2", "case_3"], "val": ["case_1"], "test": ["case_4"]},
    })
    cfg["scalers"]["fit_split"] = "interp"
    features = cfg["coord_features"]
    features["case_varying_domain"] = True
    features["scaling"]["mask_scope"] = "plasma_only"
    features["distance_transform_stats"].update(mask_scope="plasma_only", signed_quantile=0.9, proximity_quantile=0.8)
    distance_cfg = {"mode": "bounded_auto"}
    out = tmp_path / "preprocessed"
    PreprocessRunner(cfg, out, runtime_cfg=runtime, coord_distance_transform_cfg=distance_cfg).run(
        cases=cases, geometry_root=dataset_root, split_names=("interp", "extrap"),
    )
    metadata = json.loads((out / "features" / "case_structure_feature_pack_meta.json").read_text(encoding="utf-8"))
    assert metadata["case_varying_domain"] is True
    static_pack = _read_pack(out / "features/static_spatial_feature_pack.npz")
    case_pack = _read_pack(out / "features/case_structure_feature_pack.npz")
    assert static_pack["channels"].tolist() == ["x", "y"]
    signed = np.stack([build_signed_distance_fields(mask) for mask in masks])
    np.testing.assert_array_equal(case_pack["data"][:, metadata["case_channels"].index("mask_plasma")], masks)
    np.testing.assert_array_equal(case_pack["data"][:, metadata["case_channels"].index("distance_signed")], signed)
    np.testing.assert_array_equal(case_pack["data"][:, metadata["case_channels"].index("distance_any")], np.abs(signed))

    def fitted_artifacts(split: str) -> tuple[dict, dict]:
        path = out / "scalers" / "by_split" / split
        stats = json.loads((path / "distance_transform_stats.json").read_text(encoding="utf-8"))
        scaler = json.loads((path / "coord_feature_scaler.json").read_text(encoding="utf-8"))
        return stats, scaler

    for split in ("interp", "extrap"):
        plan = json.loads((out / "split" / f"split_{split}_v1.json").read_text(encoding="utf-8"))
        train = [int(case_id.rsplit("_", 1)[1]) for case_id in plan["train"]]
        active = np.asarray(masks)[train] > 0.5
        stats, scaler = fitted_artifacts(split)
        assert stats["signed_tanh_tau_auto"] == pytest.approx(max(np.percentile(signed[train][active], 90), 1e-3))
        x = np.broadcast_to(static_pack["data"][0], active.shape)
        assert scaler["channels"]["x"]["mean"] == pytest.approx([float(np.mean(x[active], dtype=np.float64))])
        effective, _ = resolve_distance_transform_effective(resolve_distance_transform_cfg(distance_cfg), stats=stats)
        transformed, _ = apply_distance_transform(signed[train][active, None], channels=["distance_signed"], cfg=effective)
        assert scaler["channels"]["distance_signed"]["mean"] == pytest.approx([float(np.mean(transformed, dtype=np.float64))])
        targets = np.stack([cases[index]["y"]["phi"] for index in train])
        target_scalers = json.loads(
            (out / "scalers" / "by_split" / split / "y_scalers.json").read_text(encoding="utf-8")
        )
        assert target_scalers["phi"]["mean"] == pytest.approx([float(np.mean(targets[active], dtype=np.float64))])

    stats, scaler = fitted_artifacts("interp")
    report = json.loads((out / "validation" / "report.json").read_text(encoding="utf-8"))
    assert report["distance_transform_tau_auto"] == {
        "signed_tanh_tau_auto": stats["signed_tanh_tau_auto"],
        "proximity_tau_auto": stats["proximity_tau_auto"],
    }
    effective, _ = resolve_distance_transform_effective(resolve_distance_transform_cfg(distance_cfg), stats=stats)
    channels = metadata["logical_channels"]
    source, _ = build_case_spatial_features(
        channels=channels, static_pack=static_pack, case_pack=case_pack, h=shape[0], w=shape[1],
        distance_transform_cfg=effective, coord_feature_scaler_artifact=scaler,
    )
    assert source is not None
    test_index = 4
    structure = load_case_structure_npz(cases[test_index]["structure_npz"], shape=shape)
    geom = GeometryContext(
        mask_plasma=masks[0],
        distance_any=np.abs(signed[0]),
        dist0=np.zeros(shape, dtype=np.float32),
        eps=np.ones(shape, dtype=np.float32),
        coord_grid=static_pack["data"],
    )
    builder = InferenceFeatureBuilder(
        geometry_provider=object(),
        coord_feature_scaler=scaler,
        coord_feature_pack={},
        coord_distance_transform_stats=stats,
        grid_input_features_cfg={"distance_transform": distance_cfg},
        static_spatial_feature_pack=static_pack,
        case_structure_feature_pack_meta=metadata,
    )
    np.testing.assert_array_equal(
        builder.build_grid_feature_rows(geom, channels, case_structure=structure),
        source.batch(np.asarray([test_index])).reshape(-1, len(channels)),
    )


def _vacuum_fields(shape, scale):
    y, x = np.indices(shape, dtype=np.float32)
    x /= shape[1] - 1
    y = 2 * y / (shape[0] - 1) - 1
    br = scale * y
    bz = scale * (1.0 - x)
    return {
        "vacuum_aphi_unit": scale * x,
        "vacuum_br_unit": br,
        "vacuum_bz_unit": bz,
        "vacuum_bmag_unit": np.sqrt(br * br + bz * bz),
    }


def _write_part_sdf_structure(path: Path, shape: tuple[int, int], *, coil_col: int, active_slots: int = 2) -> None:
    mask_plasma = np.ones(shape, dtype=np.float32)
    mask_plasma[0, :] = 0.0
    mask_coil = np.zeros(shape, dtype=np.float32)
    mask_coil[1:, coil_col] = 1.0
    payload = {
        "mask_plasma": mask_plasma,
        "mask_coil": mask_coil,
        "valid_field_mask": np.ones(shape, dtype=np.float32),
        "outside_mask": 1.0 - mask_plasma,
    }
    for idx in range(1, 7):
        sdf = np.full(shape, float(max(shape)), dtype=np.float32)
        if idx <= active_slots:
            sdf[:, :] = np.abs(np.arange(shape[1], dtype=np.float32).reshape(1, -1) - float(coil_col + idx - 1))
            sdf[1:, min(coil_col + idx - 1, shape[1] - 1)] *= -1.0
        payload[f"sdf_coil_{idx:02d}"] = sdf
    np.savez_compressed(path, **payload)


def _part_features(root: Path, profile: str, inputs: list[dict]) -> np.ndarray:
    shape = (7, 9)
    yy, xx = np.indices(shape, dtype=np.float32)
    mask = (yy > 0).astype(np.float32)
    cases = []
    for i, arrays in enumerate(inputs):
        path = root / f"case_{i}.npz"
        np.savez(path, mask_plasma=mask, **arrays)
        cases.append({"case_id": f"case_{i}", "structure_npz": str(path)})
    channels = list(resolve_spatial_channels_for_feature_profile(profile))
    _, data, metadata = _build_split_spatial_feature_packs(
        cases=cases, channels=channels, coord_rows=np.column_stack((xx.ravel(), yy.ravel())),
        shape=shape, coil_tau=4.0,
    )
    assert metadata["feature_profile"] == profile
    assert metadata["case_channels"] == channels[5:]
    assert data.shape == (len(cases), len(channels) - 5, *shape)
    assert np.isfinite(data).all()
    return data


def test_count_neutral_source_profile_builds_mean_case_pack(tmp_path: Path) -> None:
    base = np.zeros((1, 7, 9), dtype=np.float32)
    base[0, 1:3, 3:5] = 1.0
    profile = "icp_coil_sdf_source_mean_v3"
    assert list(resolve_spatial_channels_for_feature_profile(profile))[5:] == ["part_sdf_union", "part_source_mean"]
    data = _part_features(tmp_path, profile, [
        {"part_mask_stack": np.repeat(base, count, axis=0)} for count in (1, 4)
    ])
    np.testing.assert_allclose(data[0], data[1])


def test_sdf_vacuum_structure_profile_builds_order_invariant_case_pack(tmp_path: Path) -> None:
    parts = np.zeros((2, 7, 9), dtype=np.float32)
    parts[0, 1:3, 2] = 1.0
    parts[1, 1:3, 6] = 1.0
    fields = _vacuum_fields((7, 9), 1.0)
    data = _part_features(tmp_path, "icp_coil_sdf_source_mean_vacuum_structure_v1", [
        {"part_mask_stack": parts, **fields},
        {"part_mask_stack": parts[::-1], **fields},
        {"part_mask_stack": np.roll(parts, 1, axis=2), **_vacuum_fields((7, 9), 2.0)},
    ])
    np.testing.assert_array_equal(data[0], data[1])
    assert not np.array_equal(data[0], data[2])


def _structure_cases(root: Path, shape: tuple[int, int]) -> list[dict]:
    """Four process conditions with one field and an input archive per case."""
    return [
        {
            "case_id": f"case_{i}",
            "split_group": f"group_{i}",
            "cond": {"pp": float(i + 1), "pp0": float(i + 0.5)},
            "axis": 0.0,
            "structure_npz": str(root / f"case_{i}.npz"),
            "y": {"phi": np.full(shape, float(i), dtype=np.float32)},
        }
        for i in range(4)
    ]


def _profile_config(profile: str) -> tuple[dict, dict]:
    runtime = {"input_mode": "table_plus_structure", "structure": {"feature_profile": profile}}
    cfg = {
        "split": {"seed": 1, "ratios": [0.5, 0.25, 0.25]},
        "cond_order": ["pp", "pp0"],
        "scalers": {"target_transforms": {"phi": {"scaler": "zscore", "fit_scope": "plasma_only"}}},
        "coord_features": {
            "enabled": True,
            "channels_from_profile": profile,
            "distance_transform_stats": {"enabled": True, "fit_scope": "train_split"},
            "scaling": {"enabled": True, "mode": "zscore", "fit_scope": "train_split"},
        },
    }
    return cfg, runtime


def test_preprocess_writes_case_spatial_pack_and_process_only_cond(tmp_path: Path) -> None:
    shape = (5, 6)
    dataset_root = _write_geometry(tmp_path / "dataset", shape)
    cases = _structure_cases(tmp_path, shape)
    for i, case in enumerate(cases):
        _write_structure(Path(case["structure_npz"]), shape, coil_col=1 + (i % 3))

    cfg, runtime = _profile_config("icp_struct_spatial_v1")
    cfg["scalers"].update(fit_split="extrap", cond="robust")
    cfg["coord_features"]["scaling"]["mask_scope"] = "plasma_plus_band"
    out = tmp_path / "preprocess"
    PreprocessRunner(cfg, out, runtime_cfg=runtime).run(
        cases=cases, geometry_root=dataset_root, split_names=("random", "interp", "extrap"),
    )

    static = _pack_data(out / "features/static_spatial_feature_pack.npz", _SHARED, (5, *shape))
    _pack_data(out / "features/case_structure_feature_pack.npz", _COIL, (4, 3, *shape))

    report = json.loads((out / "validation" / "report.json").read_text(encoding="utf-8"))
    assert report["case_spatial_pack_used"] is True
    assert report["scaler_fit_split"] == "extrap"
    assert report["case_spatial_feature_shape"] == [4, 8, *shape]
    assert report["static_spatial_feature_shape"] == [5, *shape]
    assert report["case_structure_feature_shape"] == [4, 3, *shape]
    assert report["coord_feature_pack_path"] == ""

    cond_schema = json.loads((out / "schema.json").read_text(encoding="utf-8"))["cond_schema"]
    assert cond_schema["order"] == ["pp", "pp0"]
    cond_scaler = json.loads((out / "scalers" / "by_split" / "extrap" / "cond_scaler.json").read_text(encoding="utf-8"))
    assert cond_scaler["cond_dim"] == 2
    assert cond_scaler["fit_split"] == "extrap"
    assert cond_scaler["type"] == "robust"

    assert set(report["protocol_scaler_fit_splits"]) == {"random", "interp", "extrap"}
    assert not (out / "split" / "split_structure_holdout_v1.json").exists()

    coord_scalers = {}
    for split_name in ("random", "interp", "extrap"):
        lane_root = out / "scalers" / "by_split" / split_name
        lane_coord_scaler = json.loads((lane_root / "coord_feature_scaler.json").read_text(encoding="utf-8"))
        lane_distance_stats = json.loads(
            (lane_root / "distance_transform_stats.json").read_text(encoding="utf-8")
        )
        assert lane_coord_scaler["contract_version"] == 3
        assert lane_coord_scaler["fit_split"] == split_name
        assert lane_coord_scaler["train_only"] is True
        assert lane_distance_stats["fit_split"] == split_name
        assert lane_distance_stats["train_only"] is True
        coord_scalers[split_name] = lane_coord_scaler
    coord_scaler = coord_scalers["extrap"]
    assert coord_scaler["input_space"] == "post_distance_transform"
    assert coord_scaler["distance_transform_effective"]["mode"] == "raw"
    assert coord_scaler["channels"]["distance_coil"]["type"] == "zscore"
    assert coord_scaler["channels"]["mask_coil"]["type"] == "none"
    assert coord_scaler["channels"]["coil_proximity"]["type"] == "none"
    signed_raw = static[_SHARED.index("distance_signed")]
    raw_fit_mask = signed_raw >= -2.0
    np.testing.assert_allclose(
        coord_scaler["channels"]["distance_signed"]["mean"],
        [float(np.mean(signed_raw[raw_fit_mask], dtype=np.float64))],
        rtol=0.0,
        atol=1.0e-7,
    )


@pytest.mark.parametrize(
    ("profile", "static_channels", "case_channels"),
    [
        ("icp_coil_source_v1", _SHARED, ["mask_coil"]),
        ("part_source_v1", ["x", "y", "distance_signed", "mask_plasma", "distance_any"], ["part_sdf_union", "part_source_sum"]),
    ],
)
def test_preprocess_writes_minimal_compact_structure_pack(
    tmp_path: Path, profile: str, static_channels: list[str], case_channels: list[str]
) -> None:
    shape = (5, 6)
    dataset_root = _write_geometry(tmp_path / "dataset", shape)
    mask = np.zeros(shape, dtype=np.float32)
    mask[1:, :3] = 1.0
    truth = np.where(mask > 0.5, 101.0, 1.0).astype(np.float32)
    cases = _structure_cases(tmp_path, shape)
    for i, case in enumerate(cases):
        coil = np.zeros(shape, dtype=np.float32)
        coil[1:, 1 + (i % 3)] = 1.0
        np.savez(case["structure_npz"], mask_plasma=mask, mask_coil=coil, part_mask_stack=coil[None])
        case["y"]["phi"] = truth

    cfg, runtime = _profile_config(profile)
    cfg["scalers"]["fit_split"] = "extrap"
    out = tmp_path / "preprocess"
    PreprocessRunner(cfg, out, runtime_cfg=runtime).run(cases=cases, geometry_root=dataset_root)
    static = _pack_data(out / "features/static_spatial_feature_pack.npz", static_channels, (len(static_channels), *shape))
    np.testing.assert_array_equal(static[static_channels.index("mask_plasma")], mask)
    _pack_data(out / "features/case_structure_feature_pack.npz", case_channels, (4, len(case_channels), *shape))
    scaler = json.loads((out / "scalers" / "by_split" / "extrap" / "y_scalers.json").read_text(encoding="utf-8"))
    assert scaler["phi"]["mean"] == [101.0]


def test_preprocess_writes_structure_only_vacuum_field_pack(tmp_path: Path) -> None:
    shape = (5, 6)
    dataset_root = _write_geometry(tmp_path / "dataset", shape)
    cases = _structure_cases(tmp_path, shape)
    mask = np.load(dataset_root / "geometry/mask_plasma.npy")
    for i, case in enumerate(cases):
        np.savez(case["structure_npz"], mask_plasma=mask, **_vacuum_fields(shape, i + 1))
    cfg, runtime = _profile_config("icp_vacuum_field_v1")
    out = tmp_path / "preprocess"
    PreprocessRunner(cfg, out, runtime_cfg=runtime).run(cases=cases, geometry_root=dataset_root)
    data = _pack_data(out / "features/case_structure_feature_pack.npz", _VACUUM, (4, 4, *shape))
    np.testing.assert_allclose(data[0, 3], np.hypot(data[0, 1], data[0, 2]), rtol=1e-6)


@pytest.mark.parametrize("mask_scope", ["plasma_plus_band", "plasma_only"])
def test_bounded_auto_zscore_fits_and_applies_scaler_after_distance_transform(
    tmp_path: Path, mask_scope: str
) -> None:
    shape = (5, 6)
    dataset_root = _write_geometry(tmp_path / "dataset", shape)
    np.save(dataset_root / "geometry" / "mask_plasma.npy", np.ones(shape, dtype=np.float32))
    cases = _structure_cases(tmp_path, shape)
    for i, case in enumerate(cases):
        _write_structure(Path(case["structure_npz"]), shape, coil_col=1 + (i % 3))

    cfg, runtime = _profile_config("icp_struct_spatial_v1")
    for name in ("distance_transform_stats", "scaling"):
        cfg["coord_features"][name].update(mask_scope=mask_scope, chamber_band_px=2.0)
    cfg["coord_features"]["distance_transform_stats"].update(signed_quantile=0.75, proximity_quantile=0.50)
    requested_transform = {
        "mode": "bounded_auto",
        "signed_tanh_tau": 8.0,
        "proximity_tau": 6.0,
        "replace_distance_any": True,
    }
    out = tmp_path / "preprocess"
    PreprocessRunner(
        cfg,
        out,
        runtime_cfg=runtime,
        coord_distance_transform_cfg=requested_transform,
    ).run(cases=cases, geometry_root=dataset_root)

    lane = out / "scalers" / "by_split" / cfg["scalers"].get("fit_split", "random")
    coord_scaler = json.loads((lane / "coord_feature_scaler.json").read_text(encoding="utf-8"))
    distance_stats = json.loads(
        (lane / "distance_transform_stats.json").read_text(encoding="utf-8")
    )
    effective_transform, source = resolve_distance_transform_effective(
        resolve_distance_transform_cfg(requested_transform),
        stats=distance_stats,
    )
    assert coord_scaler["input_space"] == "post_distance_transform"
    assert coord_scaler["distance_transform_source"] == source == "artifact"
    assert coord_scaler["distance_transform_effective"] == effective_transform

    static_pack = _read_pack(out / "features/static_spatial_feature_pack.npz")
    case_pack = _read_pack(out / "features/case_structure_feature_pack.npz")
    static_channels = static_pack["channels"].tolist()
    signed_raw = static_pack["data"][static_channels.index("distance_signed")]
    any_raw = static_pack["data"][static_channels.index("distance_any")]
    fit_mask = signed_raw >= (0.0 if mask_scope == "plasma_only" else -2.0)
    raw_distance_rows = np.stack([signed_raw[fit_mask], any_raw[fit_mask]], axis=1).astype(np.float32)
    transformed_fit_rows, _ = apply_distance_transform(
        raw_distance_rows,
        channels=["distance_signed", "distance_any"],
        cfg=effective_transform,
    )
    for index, channel in enumerate(("distance_signed", "distance_any")):
        np.testing.assert_allclose(
            coord_scaler["channels"][channel]["mean"],
            [float(np.mean(transformed_fit_rows[:, index], dtype=np.float64))],
            rtol=0.0,
            atol=1.0e-7,
        )

    source_obj, status = build_case_spatial_features(
        channels=static_channels,
        static_pack=static_pack,
        case_pack=case_pack,
        h=shape[0],
        w=shape[1],
        distance_transform_cfg=effective_transform,
        coord_feature_scaler_artifact=coord_scaler,
        expected_case_ids=[str(case["case_id"]) for case in cases],
    )
    assert status == "compact_case_spatial_pack"
    assert source_obj is not None
    transformed_scaled = source_obj.batch(np.asarray([0], dtype=np.int64))[0]
    for channel in ("distance_signed", "distance_any"):
        values = transformed_scaled[..., static_channels.index(channel)][fit_mask]
        assert abs(float(np.mean(values, dtype=np.float64))) < 1.0e-6
        assert abs(float(np.std(values, dtype=np.float64)) - 1.0) < 1.0e-6


def test_preprocess_writes_part_sdf_lite_case_pack(tmp_path: Path) -> None:
    shape = (5, 6)
    dataset_root = _write_geometry(tmp_path / "dataset", shape)
    cases = _structure_cases(tmp_path, shape)
    for i, case in enumerate(cases):
        _write_part_sdf_structure(
            Path(case["structure_npz"]), shape, coil_col=1 + (i % 2), active_slots=1 + (i % 3),
        )
    cfg, runtime = _profile_config("icp_part_sdf_lite_v1")
    cfg["scalers"]["fit_split"] = "extrap"
    cfg["coord_features"]["scaling"]["mask_scope"] = "plasma_plus_band"
    runtime["structure"]["provider_mode"] = "parametric_parts"
    out = tmp_path / "preprocess"
    PreprocessRunner(cfg, out, runtime_cfg=runtime).run(cases=cases, geometry_root=dataset_root)

    channels = [*_COIL, *(f"sdf_coil_{i:02d}" for i in range(1, 7))]
    _pack_data(out / "features/case_structure_feature_pack.npz", channels, (4, 9, *shape))

    report = json.loads((out / "validation" / "report.json").read_text(encoding="utf-8"))
    assert report["case_spatial_feature_shape"] == [4, 14, *shape]
    assert report["case_structure_feature_shape"] == [4, 9, *shape]

    lane = out / "scalers" / "by_split" / cfg["scalers"].get("fit_split", "random")
    coord_scaler = json.loads((lane / "coord_feature_scaler.json").read_text(encoding="utf-8"))
    assert coord_scaler["channels"]["sdf_coil_01"]["type"] == "zscore"
    assert coord_scaler["channels"]["coil_proximity"]["type"] == "none"
    distance_stats = json.loads((lane / "distance_transform_stats.json").read_text(encoding="utf-8"))
    assert float(distance_stats["coil_proximity_tau"]) > 0.0


@pytest.mark.parametrize(
    ("input_mode", "coord_usage", "scaling", "error"),
    [
        ("table_plus_structure", "model_input", {}, None),
        ("table_only", "supervision_only", {}, None),
        ("table_plus_structure", "model_input", {"channel_modes": {"solid_proximity": "zscore", "x": "none"}}, None),
        ("table_plus_structure", "model_input", {"mode": "none", "channel_modes": {"solid_proximity": "zscore"}}, None),
        (
            "table_plus_structure",
            "model_input",
            {"channel_modes": {"coil_proximity": "zscore"}},
            "unused channel 'coil_proximity'",
        ),
        (
            "table_plus_structure",
            "model_input",
            {"channel_modes": {"solid_proximity": "robust"}},
            "must be none, zscore, or minmax",
        ),
    ],
)
def test_preprocess_writes_part_lite_case_pack(
    tmp_path: Path,
    input_mode: str,
    coord_usage: str,
    scaling: dict,
    error: str | None,
) -> None:
    shape = (5, 6)
    dataset_root = _write_geometry(tmp_path / "dataset", shape)
    cases = _structure_cases(tmp_path, shape)
    mask_plasma = np.ones(shape, dtype=np.float32)
    mask_plasma[0, :] = 0.0
    for i, case in enumerate(cases):
        structure_path = case["structure_npz"]
        part_col = 1 + (i % 3)
        part_stack = np.zeros((2, *shape), dtype=np.float32)
        part_stack[0, 1:, part_col] = 1.0
        part_stack[1, 2:4, min(part_col + 2, shape[1] - 1)] = 1.0
        np.savez_compressed(
            structure_path,
            mask_plasma=mask_plasma,
            valid_field_mask=np.ones(shape, dtype=np.float32),
            outside_mask=1.0 - mask_plasma,
            part_mask_stack=part_stack,
        )

    cfg, runtime = _profile_config("part_lite_v1")
    cfg["scalers"]["fit_split"] = "extrap"
    cfg["coord_features"].update(usage=coord_usage, require_case_variation=True)
    cfg["coord_features"]["scaling"].update({"mask_scope": "plasma_plus_band", **scaling})
    if input_mode == "table_only":
        runtime = runtime_table_only()
    else:
        runtime["structure"]["provider_mode"] = "parametric_parts"
    out = tmp_path / "preprocess"
    runner = PreprocessRunner(cfg, out, runtime_cfg=runtime)
    if error is not None:
        with pytest.raises(ValueError, match=error):
            runner.run(cases=cases, geometry_root=dataset_root)
        return
    runner.run(cases=cases, geometry_root=dataset_root)

    static = _pack_data(out / "features/static_spatial_feature_pack.npz", _PART_STATIC, (9, *shape))
    fit_mask = static[_PART_STATIC.index("distance_signed")] >= -2.0
    case_pack = _read_pack(out / "features/case_structure_feature_pack.npz")
    assert case_pack["channels"].tolist() == [
        "part_sdf_nearest", "part_sdf_second", "part_gap_proxy", "solid_proximity",
    ]
    assert case_pack["data"].shape == (4, 4, *shape)
    assert np.isfinite(case_pack["data"]).all()
    case_ids = list(case_pack["case_ids"])
    solid_proximity = case_pack["data"][:, -1]

    report = json.loads((out / "validation" / "report.json").read_text(encoding="utf-8"))
    assert report["case_spatial_feature_shape"] == [4, 13, *shape]
    assert report["static_spatial_feature_shape"] == [9, *shape]
    assert report["case_structure_feature_shape"] == [4, 4, *shape]
    case_meta = json.loads(
        (out / "features" / "case_structure_feature_pack_meta.json").read_text(encoding="utf-8")
    )
    assert case_meta["case_feature_varies"] is True
    assert case_meta["channel_stats"]["solid_proximity"]["min"] >= 0.0
    assert case_meta["channel_stats"]["solid_proximity"]["max"] <= 1.0
    assert case_meta["channel_stats"]["solid_proximity"]["case_varying"] is True

    lane = out / "scalers" / "by_split" / cfg["scalers"].get("fit_split", "random")
    coord_scaler = json.loads((lane / "coord_feature_scaler.json").read_text(encoding="utf-8"))
    default_mode = scaling.get("mode", "zscore")
    channel_modes = scaling.get("channel_modes", {})
    assert coord_scaler["mode"] == ("custom" if default_mode == "none" else default_mode)
    assert coord_scaler["channels"]["boundary_band"]["type"] == default_mode
    assert coord_scaler["channels"]["part_sdf_nearest"]["type"] == default_mode
    assert coord_scaler["channels"]["solid_proximity"]["type"] == channel_modes.get("solid_proximity", "none")
    assert coord_scaler["channels"]["x"]["type"] == channel_modes.get("x", default_mode)
    if "solid_proximity" in channel_modes:
        split = json.loads((out / "split" / "split_extrap_v1.json").read_text(encoding="utf-8"))
        train_rows = [case_ids.index(case_id) for case_id in split["train"]]
        fitted_values = solid_proximity[train_rows][:, fit_mask].astype(np.float64)
        expected = {"type": "zscore", "mean": [fitted_values.mean()], "std": [fitted_values.std()]}
        assert coord_scaler["channels"]["solid_proximity"] == expected


def test_preprocess_writes_static_part_lite_pack_without_case_structure_npz(tmp_path: Path) -> None:
    shape = (5, 6)
    dataset_root = _write_geometry(tmp_path / "dataset", shape)
    cases = _structure_cases(tmp_path, shape)
    for case in cases:
        del case["structure_npz"]
        case["base_case_id"] = case["split_group"]
    cfg, runtime = _profile_config("part_lite_static_v1")
    cfg["split"].update(seed=7, structure_holdout={
        "enabled": True, "required": True, "group_key": "base_case_id",
    })
    cfg["scalers"].update(fit_split="structure_holdout", cond="robust")
    cfg["coord_features"]["output"] = "features/coord_feature_pack.npz"
    cfg["coord_features"]["scaling"]["mask_scope"] = "plasma_plus_band"
    out = tmp_path / "preprocess"
    PreprocessRunner(cfg, out, runtime_cfg=runtime).run(cases=cases, geometry_root=dataset_root)

    _pack_data(out / "features/coord_feature_pack.npz", _PART_STATIC, (9, *shape))
    assert not (out / "features" / "static_spatial_feature_pack.npz").exists()
    assert not (out / "features" / "case_structure_feature_pack.npz").exists()
    report = json.loads((out / "validation" / "report.json").read_text(encoding="utf-8"))
    assert report["case_spatial_pack_used"] is False
    assert report["coord_feature_pack_path"] == "features/coord_feature_pack.npz"
    assert report["scaler_fit_split"] == "structure_holdout"
