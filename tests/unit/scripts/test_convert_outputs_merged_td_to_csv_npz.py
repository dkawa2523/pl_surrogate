from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]


def _load_script(name: str, relative_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


FIELD_CONVERTER = _load_script(
    "convert_outputs_merged_td_to_csv_npz",
    "scripts/convert_outputs_merged_td_to_csv_npz.py",
)
STRUCTURE_CONVERTER = _load_script(
    "convert_mphtxt_to_parametric_parts",
    "external_tools/structure_converter/convert_mphtxt_to_parametric_parts.py",
)


def _write_export(path: Path, *, offset: float, times: tuple[str, ...] = ()) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [f"value @ t={time}" for time in times] or ["value"]
    rows = ["% R,Z," + ",".join(names)]
    for index, point in enumerate(("0.0,0.0", "1.0,0.0", "0.0,1.0", "1.0,1.0")):
        values = ",".join(str(1.0 + index + offset + 10.0 * step) for step in range(len(names)))
        rows.append(f"{point},{values}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_outputs_source(root: Path, *, times: tuple[str, ...] = ()) -> None:
    cases = (
        ("case_a", 0.05, 0.30, "base2"),
        ("case_b", 0.10, 0.16, "base3"),
    )
    with (root / "conditions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "PA", "PP0", "Td", "gamma"])
        writer.writeheader()
        for case_id, pa, td, _ in cases:
            writer.writerow({"case_id": case_id, "PA": pa, "PP0": 1.0, "Td": td, "gamma": 0.04})
    with (root / "conditions_with_structure.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case_id", "base_name", "structure_output_key", "structure_relative_path"],
        )
        writer.writeheader()
        for case_id, _, _, base_name in cases:
            rel = f"structure/{base_name}/model.mphtxt"
            structure = root / rel
            structure.parent.mkdir(parents=True, exist_ok=True)
            structure.write_text("fixture", encoding="utf-8")
            writer.writerow(
                {
                    "case_id": case_id,
                    "base_name": base_name,
                    "structure_output_key": "structure:model_mphtxt",
                    "structure_relative_path": rel,
                }
            )
    index_rows: list[dict[str, str]] = []
    output_keys = {"Ne": "Ne", "Ni": "Ni", "Te": "Te", "phi": "Phi"}
    for case_idx, (case_id, _, _, _) in enumerate(cases):
        for var_idx, (var, key) in enumerate(output_keys.items()):
            group = "transient" if times else "periodic"
            output_key = f"tp_to_td:{key} 1" if times else f"time_periodic:{key}"
            rel = f"{group}/{case_id}_{var}.csv"
            _write_export(root / rel, offset=float(case_idx * 10 + var_idx), times=times)
            index_rows.append({"case_id": case_id, "output_key": output_key, "relative_path": rel})
    with (root / "export_file_index.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "output_key", "relative_path"])
        writer.writeheader()
        writer.writerows(index_rows)


def test_field_converter_requires_pa_and_emits_case_structure_references(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _write_outputs_source(source)

    with pytest.raises(ValueError, match="omit required condition 'PA'"):
        FIELD_CONVERTER.convert_outputs_merged_td(
            source,
            tmp_path / "bad",
            mode="periodic",
            cond_columns=["PP0", "Td", "gamma"],
            fill_value=0.0,
        )

    destination = tmp_path / "converted"
    summary = FIELD_CONVERTER.convert_outputs_merged_td(
        source,
        destination,
        mode="periodic",
        cond_columns=list(FIELD_CONVERTER.DEFAULT_COND_COLUMNS),
        fill_value=0.0,
        subset_sizes=(1, 2),
    )
    with (destination / "index.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    assert summary["cond_columns"] == ["PP0", "Td", "gamma", "PA"]
    assert summary["structure_bases"] == ["base2", "base3"]
    assert set(summary["subset_indexes"]) == {"1", "2"}
    assert rows[0]["base_name"] == "base2"
    assert rows[0]["structure_relative_path"] == "structure/base2/model.mphtxt"
    assert rows[0]["structure_npz"] == "structure_features/base2.npz"
    assert float(rows[1]["PA"]) == 0.10
    with (destination / "index_1.csv").open("r", encoding="utf-8", newline="") as f:
        subset_rows = list(csv.DictReader(f))
    assert len(subset_rows) == 1
    assert "PA" in subset_rows[0] and "structure_npz" in subset_rows[0]
    for base_name in ("base2", "base3"):
        with np.load(destination / "structure_features" / f"{base_name}.npz", allow_pickle=True) as pack:
            assert pack["mask_plasma"].shape == (2, 2)
            assert np.array_equal(pack["valid_field_mask"], pack["mask_plasma"])
            assert pack["part_mask_stack"].shape == (1, 2, 2)
            assert str(pack["structure_source"].item()) == "simulation_export_four_field_valid_mask"


def test_transient_converter_preserves_source_time_and_snapshot_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _write_outputs_source(source, times=("2.5", "2.5005", "2.502"))
    destination = tmp_path / "physical"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(FIELD_CONVERTER.__file__),
            "--src-root", str(source),
            "--dst-root", str(destination),
            "--mode", "transient",
            "--time-unit", "s",
        ],
    )
    assert FIELD_CONVERTER.main() == 0
    with (destination / "index.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [float(row["axis"]) for row in rows] == [2.5, 2.5005, 2.502] * 2
    assert [row["base_case_id"] for row in rows] == ["case_a"] * 3 + ["case_b"] * 3
    with np.load(destination / rows[1]["fields_npz"]) as fields:
        np.testing.assert_array_equal(fields["phi"], [[14.0, 15.0], [16.0, 17.0]])
    summary = json.loads((destination / "conversion_summary.json").read_text(encoding="utf-8"))
    assert summary["axis_unit"] == "s"
    assert summary["axis_source"] == "source_export_headers"

    normalized = FIELD_CONVERTER.convert_outputs_merged_td(
        source,
        destination,
        mode="transient",
        cond_columns=list(FIELD_CONVERTER.DEFAULT_COND_COLUMNS),
        fill_value=0.0,
    )
    with (destination / "index.csv").open("r", encoding="utf-8", newline="") as f:
        axes = [float(row["axis"]) for row in csv.DictReader(f)]
    np.testing.assert_allclose(axes, [0.0, 0.25, 1.0] * 2)
    assert normalized["axis_unit"] is None
    assert json.loads((destination / "conversion_summary.json").read_text(encoding="utf-8")) == normalized


@pytest.mark.parametrize(
    ("header", "error"),
    [
        ("value", "explicit @ t="),
        ("value @ t=2.501", "differ from"),
        ("value @ t=2.5", "strictly increasing"),
    ],
)
def test_transient_converter_rejects_unreliable_physical_time(tmp_path: Path, header: str, error: str) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _write_outputs_source(source, times=("2.5", "2.5005", "2.502"))
    field = source / "transient" / "case_a_Ne.csv"
    field.write_text(field.read_text(encoding="utf-8").replace("value @ t=2.5005", header), encoding="utf-8")
    destination = tmp_path / "physical"
    with pytest.raises(ValueError, match=error):
        FIELD_CONVERTER.convert_outputs_merged_td(
            source,
            destination,
            mode="transient",
            cond_columns=list(FIELD_CONVERTER.DEFAULT_COND_COLUMNS),
            fill_value=0.0,
            time_unit="s",
        )
    assert not (destination / "index.csv").exists()


def _write_mphtxt(path: Path, *, x_shift: float) -> None:
    vertices = [
        (0.0 + x_shift, 0.0),
        (0.75 + x_shift, 0.0),
        (0.75 + x_shift, 0.75),
        (0.0 + x_shift, 0.75),
    ]
    lines = [
        "4 # number of mesh vertices",
        "# Mesh vertex coordinates",
        *(f"{r} {z}" for r, z in vertices),
        "# Type #1",
        "3 edg # type name",
        "2 # number of vertices per element",
        "4 # number of elements",
        "# Elements",
        "0 1",
        "1 2",
        "2 3",
        "3 0",
        "4 # number of geometric entity indices",
        "# Geometric entity indices",
        "0",
        "1",
        "2",
        "3",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_structure_converter_rasterizes_exact_edge_entity_slots_as_alternatives(tmp_path: Path) -> None:
    source = tmp_path / "source"
    dataset = tmp_path / "dataset"
    geometry = dataset / "geometry"
    structure_features = dataset / "structure_features"
    geometry.mkdir(parents=True)
    structure_features.mkdir(parents=True)
    np.save(geometry / "mask_plasma.npy", np.ones((5, 5), dtype=np.float32))
    np.save(geometry / "r_coords.npy", np.linspace(0.0, 1.0, 5, dtype=np.float32))
    np.save(geometry / "z_coords.npy", np.linspace(0.0, 1.0, 5, dtype=np.float32))
    for base_name in ("base2", "base3"):
        mask = np.ones((5, 5), dtype=np.float32)
        np.savez_compressed(
            structure_features / f"{base_name}.npz",
            mask_plasma=mask,
            valid_field_mask=mask,
            outside_mask=np.zeros_like(mask),
            part_mask_stack=np.zeros((1, 5, 5), dtype=np.float32),
        )
    _write_mphtxt(source / "structure/base2/model.mphtxt", x_shift=0.0)
    _write_mphtxt(source / "structure/base3/model.mphtxt", x_shift=0.25)
    structure_index = source / "structure_file_index.csv"
    structure_index.parent.mkdir(parents=True, exist_ok=True)
    structure_index.write_text(
        "base_name,td_value,model_mphtxt_relative_path\n"
        "base2,0.30,structure/base2/model.mphtxt\n"
        "base3,0.16,structure/base3/model.mphtxt\n",
        encoding="utf-8",
    )
    conditions = source / "conditions_with_structure.csv"
    conditions.write_text("case_id,base_name\ncase_a,base2\ncase_b,base3\n", encoding="utf-8")

    summary = STRUCTURE_CONVERTER.convert_mphtxt_to_parametric_parts(
        source_root=source,
        structure_index_csv=structure_index,
        conditions_with_structure_csv=conditions,
        dataset_root=dataset,
    )

    manifest = json.loads((geometry / "parts_manifest.json").read_text(encoding="utf-8"))
    assert manifest["part_semantics"] == "alternatives"
    assert manifest["plasma_mode"] == "preserve"
    assert manifest["geometry_fidelity"] == "mphtxt_edg_connectivity"
    assert manifest["approximate"] is False
    assert manifest["geometric_entity_ids"] == [0, 1, 2, 3]
    assert summary["entity_slot_ids"] == ["boundary_00", "boundary_01", "boundary_02", "boundary_03"]
    stacks = []
    for base_name in ("base2", "base3"):
        with np.load(structure_features / f"{base_name}.npz", allow_pickle=True) as pack:
            assert pack["part_mask_stack"].shape == (4, 5, 5)
            assert pack["part_ids"].tolist() == [
                "boundary_00",
                "boundary_01",
                "boundary_02",
                "boundary_03",
            ]
            assert str(pack["structure_source"].item()) == "simulation_export_mask+mphtxt_edg_connectivity"
            stacks.append(np.asarray(pack["part_mask_stack"]))
    assert not np.array_equal(stacks[0], stacks[1])
