from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = (
    ROOT
    / "experiments"
    / "icp_stage4"
    / "scripts"
    / "plot_icp_stage4_part_sdf_distributions.py"
)
SPEC = importlib.util.spec_from_file_location(
    "plot_icp_stage4_part_sdf_distributions", SCRIPT
)
assert SPEC is not None and SPEC.loader is not None
PLOT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PLOT
SPEC.loader.exec_module(PLOT)


CASE_ID = "case_synthetic"
PART_IDS = tuple(f"coil_{index:02d}" for index in range(1, 7))
ACTIVE_PART_IDS = PART_IDS[:4]
GRID_SHAPE = (22, 30)
ACTIVE_COIL_SLICES = (
    (slice(15, 18), slice(2, 5)),
    (slice(15, 18), slice(8, 11)),
    (slice(18, 21), slice(16, 19)),
    (slice(18, 21), slice(23, 26)),
)


def _write_dataset(
    tmp_path: Path,
    *,
    index_file: str = "index.csv",
    include_part_ids: bool = True,
    include_active_part_ids: bool = True,
    legacy_stack_slots: int | None = None,
    active_part_ids: tuple[str, ...] = ACTIVE_PART_IDS,
    mask_active_part_ids: tuple[str, ...] = ACTIVE_PART_IDS,
    nncoil: int = 4,
    mask_corruption: float | None = None,
    inactive_sentinel: float = 30.0,
    active_sdf_corruption: float | None = None,
    aggregate_mask_corruption: bool = False,
    partition_corruption: bool = False,
) -> Path:
    dataset_root = tmp_path / "dataset"
    structure_dir = dataset_root / "structure_features"
    structure_dir.mkdir(parents=True)

    r_coords = np.arange(GRID_SHAPE[1], dtype=np.float32) + 0.5
    z_coords = np.arange(GRID_SHAPE[0], dtype=np.float32) + 0.5
    shape = (z_coords.size, r_coords.size)
    part_mask_stack = np.zeros((len(PART_IDS), *shape), dtype=np.float32)
    for index, part_id in enumerate(PART_IDS):
        if part_id in mask_active_part_ids:
            part_mask_stack[index][ACTIVE_COIL_SLICES[index]] = 1.0
    if partition_corruption:
        part_mask_stack[0, 5, 5] = 1.0
    if mask_corruption is not None:
        part_mask_stack[-1, 0, 1] = mask_corruption

    r_grid, z_grid = np.meshgrid(r_coords, z_coords)
    outside_mask = (r_grid < 20.0) & (z_grid < 2.0)
    valid_field_mask = ~outside_mask
    mask_plasma = (z_grid < 12.0) & valid_field_mask
    mask_coil = np.any(part_mask_stack > 0.5, axis=0)
    if aggregate_mask_corruption:
        mask_coil[20, 0] = True

    payload: dict[str, np.ndarray] = {
        "r_coords": r_coords,
        "z_coords": z_coords,
        "mask_plasma": mask_plasma.astype(np.float32),
        "mask_coil": mask_coil.astype(np.float32),
        "valid_field_mask": valid_field_mask.astype(np.float32),
        "outside_mask": outside_mask.astype(np.float32),
        "part_mask_stack": (
            part_mask_stack
            if legacy_stack_slots is None
            else part_mask_stack[:legacy_stack_slots]
        ),
    }
    if include_part_ids:
        payload["part_ids"] = np.asarray(PART_IDS)
    if include_active_part_ids:
        payload["active_part_ids"] = np.asarray(active_part_ids)
    for index, part_id in enumerate(PART_IDS):
        mask = part_mask_stack[index] > 0.5
        payload[f"sdf_{part_id}"] = (
            PLOT.signed_manhattan_sdf_px(mask)
            if np.any(mask)
            else np.full(shape, inactive_sentinel, dtype=np.float32)
        )
    if active_sdf_corruption is not None:
        payload["sdf_coil_01"][0, 1] = active_sdf_corruption
    np.savez_compressed(structure_dir / f"{CASE_ID}.npz", **payload)

    with (dataset_root / index_file).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "base_case_id",
                "nncoil",
                "pp",
                "structure_npz",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "case_id": CASE_ID,
                "base_case_id": "case_base",
                "nncoil": nncoil,
                "pp": 12.5,
                "structure_npz": f"structure_features/{CASE_ID}.npz",
            }
        )
    return dataset_root


def test_load_case_sdf_loads_four_active_and_two_inactive_slots(
    tmp_path: Path,
) -> None:
    dataset_root = _write_dataset(tmp_path)

    case = PLOT.load_case_sdf(dataset_root=dataset_root, case_id=CASE_ID)

    assert case.part_ids == PART_IDS
    assert case.active_part_ids == ACTIVE_PART_IDS
    assert case.inactive_part_ids == PART_IDS[4:]
    assert case.part_mask_stack.shape == (6, 22, 30)
    assert case.shape == GRID_SHAPE
    assert case.grid_spacing_cm == pytest.approx(1.0)
    assert np.min(case.sdf_cm("coil_01")) == pytest.approx(-1.0)
    assert np.max(case.sdf_cm("coil_01")) > 1.0
    assert np.unique(case.sdf_px["coil_05"]).tolist() == [30.0]


def test_load_case_sdf_infers_legacy_ids_from_selected_ignited_index(
    tmp_path: Path,
) -> None:
    dataset_root = _write_dataset(
        tmp_path,
        index_file="index_ignited.csv",
        include_part_ids=False,
        include_active_part_ids=False,
    )

    case = PLOT.load_case_sdf(
        dataset_root=dataset_root,
        case_id=CASE_ID,
        index_file="index_ignited.csv",
    )

    assert case.index_path == dataset_root / "index_ignited.csv"
    assert case.part_ids == PART_IDS
    assert case.active_part_ids == ACTIVE_PART_IDS
    assert case.inactive_part_ids == PART_IDS[4:]
    assert case.part_ids_source == "inferred_from_canonical_six_slot_contract"
    assert case.active_part_ids_source == "inferred_from_nonempty_part_masks"
    assert np.unique(case.sdf_px["coil_05"]).tolist() == [30.0]


def test_load_case_sdf_does_not_guess_ids_for_noncanonical_legacy_stack(
    tmp_path: Path,
) -> None:
    dataset_root = _write_dataset(
        tmp_path,
        include_part_ids=False,
        include_active_part_ids=False,
        legacy_stack_slots=5,
    )

    with pytest.raises(ValueError, match="exactly 6 canonical coil slots"):
        PLOT.load_case_sdf(dataset_root=dataset_root, case_id=CASE_ID)


def test_figure_has_one_axis_per_active_part_and_complete_metadata(
    tmp_path: Path,
) -> None:
    case = PLOT.load_case_sdf(dataset_root=_write_dataset(tmp_path), case_id=CASE_ID)

    figure, metadata = PLOT.create_part_sdf_figure(case, clip_max_cm=2.0)
    try:
        panel_axes = figure.axes[:4]
        assert len(figure.axes) == 5  # four SDF panels and one shared colorbar
        assert [len(axis.images) for axis in panel_axes] == [1, 1, 1, 1]
        assert [axis.get_title(loc="left").split()[0] for axis in panel_axes] == list(
            ACTIVE_PART_IDS
        )
        assert all(axis.get_xlabel() == "$r$ (cm)" for axis in panel_axes)
        assert all(axis.get_ylabel() == "$z$ (cm)" for axis in panel_axes)
        assert figure.axes[-1].get_ylabel().startswith("Signed Manhattan distance (cm)")
        assert panel_axes[0].images[0].norm.vcenter == pytest.approx(0.0)

        assert metadata["case_id"] == CASE_ID
        assert metadata["grid_shape"] == [22, 30]
        assert metadata["grid_spacing_cm"] == pytest.approx(1.0)
        assert metadata["stored_sdf_unit"] == "grid cells"
        assert metadata["display_sdf_unit"] == "cm"
        assert metadata["active_part_ids"] == list(ACTIVE_PART_IDS)
        assert metadata["inactive_part_ids"] == list(PART_IDS[4:])
        assert metadata["display"]["inactive_constant_sentinel_slots_rendered"] is False
        assert metadata["part_statistics"]["coil_01"]["physical_range_cm"][0] == -1.0
        assert metadata["part_statistics"]["coil_01"]["component_mask_cells"] == 9
        assert metadata["part_statistics"]["coil_05"]["constant_sentinel"] is True
    finally:
        PLOT.plt.close(figure)


def test_load_case_sdf_rejects_active_ids_that_disagree_with_masks(
    tmp_path: Path,
) -> None:
    dataset_root = _write_dataset(
        tmp_path,
        active_part_ids=ACTIVE_PART_IDS,
        mask_active_part_ids=ACTIVE_PART_IDS[:3],
    )

    with pytest.raises(
        ValueError, match="active_part_ids disagree with part_mask_stack"
    ):
        PLOT.load_case_sdf(dataset_root=dataset_root, case_id=CASE_ID)


def test_load_case_sdf_rejects_nncoil_that_disagrees_with_active_ids(
    tmp_path: Path,
) -> None:
    dataset_root = _write_dataset(tmp_path, nncoil=3)

    with pytest.raises(ValueError, match="index.nncoil disagrees with active_part_ids"):
        PLOT.load_case_sdf(dataset_root=dataset_root, case_id=CASE_ID)


@pytest.mark.parametrize("invalid_value", [np.nan, 0.25])
def test_load_case_sdf_rejects_nonfinite_or_nonbinary_part_masks(
    tmp_path: Path,
    invalid_value: float,
) -> None:
    dataset_root = _write_dataset(tmp_path, mask_corruption=invalid_value)

    with pytest.raises(ValueError, match="part_mask_stack"):
        PLOT.load_case_sdf(dataset_root=dataset_root, case_id=CASE_ID)


@pytest.mark.parametrize("invalid_sentinel", [-30.0, 29.0])
def test_load_case_sdf_rejects_invalid_inactive_sdf_sentinel(
    tmp_path: Path,
    invalid_sentinel: float,
) -> None:
    dataset_root = _write_dataset(tmp_path, inactive_sentinel=invalid_sentinel)

    with pytest.raises(ValueError, match="inactive sdf_coil_05"):
        PLOT.load_case_sdf(dataset_root=dataset_root, case_id=CASE_ID)


def test_load_case_sdf_rejects_noninteger_stored_sdf_values(tmp_path: Path) -> None:
    dataset_root = _write_dataset(tmp_path, active_sdf_corruption=1.25)

    with pytest.raises(ValueError, match="sdf_coil_01.*integer"):
        PLOT.load_case_sdf(dataset_root=dataset_root, case_id=CASE_ID)


def test_load_case_sdf_derives_five_component_masks_as_exact_partition(
    tmp_path: Path,
) -> None:
    case = PLOT.load_case_sdf(dataset_root=_write_dataset(tmp_path), case_id=CASE_ID)

    expected_counts = {
        "substrate": 30,
        "dielectric_block": 10,
        "dielectric_window": 60,
        "plasma_domain": 320,
        "upper_em_domain": 204,
    }
    assert set(case.noncoil_masks) == set(PLOT.NONCOIL_COMPONENT_IDS)
    assert {
        component_id: int(np.count_nonzero(case.noncoil_masks[component_id]))
        for component_id in PLOT.NONCOIL_COMPONENT_IDS
    } == expected_counts
    assert case.partition_cell_counts == {
        "substrate": 30,
        "dielectric_block": 10,
        "plasma_domain": 320,
        "dielectric_window": 60,
        "upper_em_domain": 204,
        "active_coil_union": 36,
        "uncovered": 0,
        "multiply_covered": 0,
    }

    active_coil_union = np.any(case.part_mask_stack > 0.5, axis=0)
    partition_count = np.sum(
        np.stack([*case.noncoil_masks.values(), active_coil_union], axis=0),
        axis=0,
    )
    assert np.all(partition_count == 1)
    for component_id in PLOT.NONCOIL_COMPONENT_IDS:
        assert np.array_equal(
            case.noncoil_sdf_px[component_id],
            PLOT.signed_manhattan_sdf_px(case.noncoil_masks[component_id]),
        )


def test_physical_scope_renders_seven_visible_component_panels(
    tmp_path: Path,
) -> None:
    case = PLOT.load_case_sdf(dataset_root=_write_dataset(tmp_path), case_id=CASE_ID)
    expected_ids = (*PLOT.SOLID_COMPONENT_IDS, *ACTIVE_PART_IDS)

    figure, metadata = PLOT.create_part_sdf_figure(
        case,
        component_scope="physical",
        clip_max_cm=5.0,
    )
    try:
        panel_axes = [axis for axis in figure.axes if axis.images]
        assert len(panel_axes) == 7
        assert all(axis.get_visible() for axis in panel_axes)
        assert [axis.get_title(loc="left").split()[0] for axis in panel_axes] == list(
            expected_ids
        )
        assert metadata["component_scope"] == "physical"
        assert metadata["plotted_component_ids"] == list(expected_ids)
        assert metadata["component_statistics"]["substrate"]["category"] == (
            "physical_solid"
        )
        assert metadata["component_statistics"]["coil_01"]["category"] == (
            "physical_solid_coil"
        )
    finally:
        PLOT.plt.close(figure)


def test_regions_scope_renders_two_panels_and_records_region_metadata(
    tmp_path: Path,
) -> None:
    case = PLOT.load_case_sdf(dataset_root=_write_dataset(tmp_path), case_id=CASE_ID)

    figure, metadata = PLOT.create_part_sdf_figure(
        case,
        component_scope="regions",
        clip_max_cm=5.0,
    )
    try:
        panel_axes = [axis for axis in figure.axes if axis.images]
        assert len(panel_axes) == 2
        assert [axis.get_title(loc="left").split()[0] for axis in panel_axes] == list(
            PLOT.REGION_COMPONENT_IDS
        )
        assert metadata["component_scope"] == "regions"
        assert metadata["plotted_component_ids"] == list(PLOT.REGION_COMPONENT_IDS)
        assert metadata["computational_region_ids"] == list(PLOT.REGION_COMPONENT_IDS)
        for component_id in PLOT.REGION_COMPONENT_IDS:
            stats = metadata["component_statistics"][component_id]
            assert stats["category"] == "computational_region"
            assert stats["sdf_source"] == "derived_from_verified_component_mask"
        assert (
            metadata["partition_validation"]["exactly_one_component_per_grid_cell"]
            is True
        )
    finally:
        PLOT.plt.close(figure)


@pytest.mark.parametrize(
    ("corruption_kwargs", "message"),
    [
        ({"aggregate_mask_corruption": True}, "mask_coil disagrees"),
        ({"partition_corruption": True}, "exact partition"),
    ],
)
def test_load_case_sdf_rejects_aggregate_mask_or_partition_mismatch(
    tmp_path: Path,
    corruption_kwargs: dict[str, bool],
    message: str,
) -> None:
    dataset_root = _write_dataset(tmp_path, **corruption_kwargs)

    with pytest.raises(ValueError, match=message):
        PLOT.load_case_sdf(dataset_root=dataset_root, case_id=CASE_ID)


def test_main_writes_png_and_json_metadata(tmp_path: Path) -> None:
    dataset_root = _write_dataset(tmp_path, index_file="index_ignited.csv")
    out_dir = tmp_path / "figures"

    result = PLOT.main(
        [
            "--dataset-root",
            str(dataset_root),
            "--index-file",
            "index_ignited.csv",
            "--case-id",
            CASE_ID,
            "--out-dir",
            str(out_dir),
            "--prefix",
            "synthetic_sdf",
            "--clip-max-cm",
            "2.0",
            "--dpi",
            "40",
            "--formats",
            "png",
        ]
    )

    png_path = out_dir / "synthetic_sdf.png"
    metadata_path = out_dir / "synthetic_sdf_metadata.json"
    assert result == 0
    assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["case_id"] == CASE_ID
    assert metadata["sources"]["dataset_index"] == str(
        dataset_root / "index_ignited.csv"
    )
    assert metadata["active_part_ids"] == list(ACTIVE_PART_IDS)
    assert metadata["outputs"] == [str(png_path)]
