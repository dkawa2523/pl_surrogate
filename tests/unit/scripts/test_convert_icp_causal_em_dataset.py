from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from scripts.convert_outputs_icp_stage4_enriched_to_multifield_structure_npz import (
    _complex_to_float,
    _electron_power_absorption_from_phasors,
    convert,
    resolve_target_specs,
)


def test_causal_em_profile_preserves_aphi_phasor_components() -> None:
    specs = resolve_target_specs(
        target_profile="causal_em_v1",
        default_complex_mode="magnitude",
    )
    assert list(specs) == ["ne", "ni", "Te", "phi", "Aphi_real", "Aphi_imag"]
    assert specs["Aphi_real"]["complex_mode"] == "real"
    assert specs["Aphi_imag"]["complex_mode"] == "imag"
    assert specs["Aphi_real"]["usecol"] == specs["Aphi_imag"]["usecol"] == 3
    assert _complex_to_float("3+4i", complex_mode="real") == pytest.approx(3.0)
    assert _complex_to_float("3+4i", complex_mode="imag") == pytest.approx(4.0)
    assert _complex_to_float("3+4i", complex_mode="magnitude") == pytest.approx(5.0)


def test_causal_em_profile_adds_optional_nonnegative_power_absorption() -> None:
    specs = resolve_target_specs(
        target_profile="causal_em_v1",
        default_complex_mode="magnitude",
        pabs_manifest_column="path_data_electron_power_absorption",
        pabs_usecol=4,
    )
    assert specs["P_abs"] == {
        "path_col": "path_data_electron_power_absorption",
        "usecol": 4,
        "complex_mode": "real",
        "scope": "plasma_only",
        "floor": 0.0,
        "source_field": "electron_power_absorption",
        "source_expr": "time_averaged_electron_power_absorption",
        "units": "W/m^3",
    }


def test_unknown_target_profile_is_rejected() -> None:
    with pytest.raises(ValueError, match="target_profile"):
        resolve_target_specs(target_profile="unknown", default_complex_mode="real")


def test_derived_power_absorption_preserves_signed_phasor_power(tmp_path: Path) -> None:
    e_path = tmp_path / "electric.csv"
    j_path = tmp_path / "current.csv"
    e_path.write_text("% r,z,Er,Ephi,Ez\n0,0,1+2i,0,3-1i\n", encoding="utf-8")
    j_path.write_text("% r,z,Jr,Jphi,Jz\n0,0,2-1i,0,-1+4i\n", encoding="utf-8")
    actual = _electron_power_absorption_from_phasors(
        electric_field_path=e_path,
        electron_current_path=j_path,
    )
    expected = -0.5 * np.real((2 - 1j) * np.conjugate(1 + 2j) + (-1 + 4j) * np.conjugate(3 - 1j))
    np.testing.assert_allclose(actual, [expected], rtol=0.0, atol=1.0e-6)


def test_derived_and_exported_power_absorption_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="either"):
        resolve_target_specs(
            target_profile="causal_em_v1",
            default_complex_mode="magnitude",
            pabs_manifest_column="path_pabs",
            derive_pabs_from_phasors=True,
        )


def _raw_target_fixture(root: Path) -> tuple[Path, dict[str, np.ndarray]]:
    """Small solver-shaped exports with explicit valid and outside points."""
    root.mkdir()
    rr, zz = np.meshgrid(np.arange(4) + 0.5, np.arange(4) + 0.5)
    active = zz < 2.0
    expected = {
        "ne": np.asarray([-2, 0, 1, 4, 10, 1000, 1e7, 2e8], dtype=np.float32),
        "ni": np.asarray([-3, 0, 2, 5, 20, 2000, 2e7, 3e8], dtype=np.float32),
        "Te": np.asarray([-0.5, 0, 0.2, 0.5, 1, 2, 3, 4], dtype=np.float32),
        "phi": np.asarray([-7, -1, 0, 1, 2, 3, 4, 5], dtype=np.float32),
    }
    paths = {}
    for target, values in expected.items():
        path = root / f"{target}.csv"
        full = np.full(rr.shape, 9999.0)
        full[active] = values
        np.savetxt(path, np.column_stack([rr.ravel(), zz.ravel(), full.ravel()]), delimiter=",")
        paths[target] = path.name
    for stem, components in {
        "vector": (1.0, 2.0, 3.0), "electric": (1.0, 0.0, 2.0),
        "current": (-2.0, 0.0, -4.0), "magnetic": (0.1, 0.2, 0.3),
    }.items():
        np.savetxt(root / f"{stem}.csv", np.column_stack([
            rr.ravel(), zz.ravel(), *[np.full(rr.size, value) for value in components],
        ]), delimiter=",")
    np.savetxt(root / "masks.csv", np.column_stack([
        rr.ravel(), zz.ravel(), active.ravel().astype(int), np.ones(rr.size, dtype=int),
        (zz >= 3.0).ravel().astype(int), (~active).ravel().astype(int),
    ]), delimiter=",", header="r,z,plasma_mask,valid_field_mask,coil_mask,outside_mask", comments="")
    coil_fields = ["coil_index", "active", "r_min", "r_max", "z_min", "z_max",
                   "r_center", "z_center", "width", "height"]
    with (root / "coils.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=coil_fields)
        writer.writeheader()
        for i, center in enumerate((0.5, 3.5), start=1):
            writer.writerow({"coil_index": i, "active": 1, "r_min": center - 0.25, "r_max": center + 0.25,
                             "z_min": 3.25, "z_max": 3.75, "r_center": center, "z_center": 3.5,
                             "width": 0.5, "height": 0.5})
    row = {
        "case_id": "example", "case_group_id": "layout", "operation_id": "center", "split": "train",
        "layout_id": "layout", "design_family_id": "family", "stage": "external",
        "layout_kind": "explicit", "legacy_dimension_representable": "false",
        "llcoil": 0.5, "rrc": 0.5, "nncoil": 2, "rrce": 3.5, "zzc": 0.5, "pp": 1000, "pp0": 0.02,
        "path_masks_domain_masks": "masks.csv", "path_structure_coil_layout": "coils.csv",
        "path_data_electron_density": paths["ne"], "path_data_ion_density": paths["ni"],
        "path_data_electron_temperature": paths["Te"], "path_data_electric_potential": paths["phi"],
        "path_data_vector_potential": "vector.csv", "path_data_electric_field": "electric.csv",
        "path_data_electron_current": "current.csv", "path_data_magnetic_field": "magnetic.csv",
    }
    with (root / "learning_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return root, expected


@pytest.mark.parametrize("preserve", [True, False], ids=["preserve-source", "existing-default"])
def test_conversion_preserves_declared_raw_targets_and_invalid_fill_is_masked(tmp_path, preserve):
    source, raw = _raw_target_fixture(tmp_path / "raw")
    destination = tmp_path / "compact"
    options = {"preserve_target_values": True} if preserve else {}
    summary = convert(
        src_root=source, dst_root=destination, fill_value=-12345.0,
        smoke_groups=0, limit_cases=0, complex_mode="real", target_profile="causal_em_v1", **options,
    )
    assert summary["preserve_target_values"] is preserve
    saved = json.loads((destination / "conversion_summary.json").read_text())
    assert saved["preserve_target_values"] is preserve
    with np.load(destination / "fields/example.npz") as fields:
        for name, values in raw.items():
            active = fields[f"valid_{name}"] > 0
            assert active.sum() == len(values)
            floor = None if preserve else {"ne": 1e8, "ni": 1e8, "Te": 0.0, "phi": None}[name]
            expected = values if floor is None else np.maximum(values, floor)
            np.testing.assert_array_equal(fields[name][active], expected)
            np.testing.assert_array_equal(fields[name][~active], -12345.0)
            assert saved["targets"][name]["floor"] == floor
        assert fields["ne"][0, 0] == (-2 if preserve else 1e8)
        assert fields["Te"][0, 0] == (-0.5 if preserve else 0)


def test_v43_public_builder_propagates_preservation_and_saves_effective_metadata(tmp_path):
    source, raw = _raw_target_fixture(tmp_path / "raw")
    destination = tmp_path / "compact"
    script = Path(__file__).resolve().parents[3] / "experiments/icp_stage4/comsol_v43/build_learning_dataset.py"
    process = subprocess.run([
        sys.executable, str(script), "--src-root", str(source), "--dst-root", str(destination),
        "--preserve-target-values",
    ], capture_output=True, text=True)
    assert process.returncode == 0, process.stdout + process.stderr
    summary = json.loads((destination / "dataset_summary.json").read_text())
    assert summary["preserve_target_values"] is True
    assert all(spec["floor"] is None for spec in summary["targets"].values())
    with np.load(destination / "fields/example.npz") as fields:
        for name, expected in raw.items():
            valid = fields[f"valid_{name}"] > 0
            np.testing.assert_array_equal(fields[name][valid], expected)
            np.testing.assert_array_equal(fields[name][~valid], 0.0)
        np.testing.assert_array_equal(fields["P_abs"][fields["valid_P_abs"] > 0], 5.0)
        assert {"Br_mag", "Bz_mag"}.issubset(fields.files)


def test_preservation_option_requires_boolean_before_writing(tmp_path):
    with pytest.raises(ValueError, match="preserve_target_values must be a boolean"):
        convert(src_root=tmp_path / "absent", dst_root=tmp_path / "compact", fill_value=0,
                smoke_groups=0, limit_cases=0, complex_mode="real", preserve_target_values="false")
    assert not (tmp_path / "compact").exists()
