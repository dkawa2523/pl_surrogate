from __future__ import annotations

from pathlib import Path

import pytest

from plasma_surrogate.data.geometry_provider import FixedGeometryProvider
from plasma_surrogate.infer import Predictor
from plasma_surrogate.models.mlp.global_mlp import GlobalMLP
from plasma_surrogate.preprocessing.schema import AxisSchema, CondSchema


@pytest.fixture
def engine(tmp_path: Path, geometry_root: Path) -> Predictor:
    return Predictor(
        model=GlobalMLP(input_dim=3, grid_shape=(8, 8), output_keys=["ne", "Te", "phi"], seed=0),
        cond_schema=CondSchema(order=["c0", "c1", "c2"]),
        axis_schema=AxisSchema(),
        geometry_provider=FixedGeometryProvider(geometry_root),
        output_dir=tmp_path / "infer",
        ood_cfg={"qoi": {"uniformity": {"target": "ne"}}},
    )


def test_reordered_conditions_reuse_the_saved_case(engine):
    first = engine.predict({"c1": 0.2, "c0": 0.1, "c2": 0.3}, save_outputs=True)
    second = engine.predict({"c2": 0.3, "c0": 0.1, "c1": 0.2}, save_outputs=True)
    assert first.case_key == second.case_key
    assert [p.name for p in (engine.store.root / "single").iterdir()] == [first.case_key]
    for key in ("fields_model", "fields_phys"):
        assert (engine.store.root / first.artifacts[key]).is_file()


def test_fixed_provider_accepts_labels_but_rejects_geometry_changes(engine):
    cond = {"c0": 1.2, "c1": 0.2, "c2": 0.3}
    for geom in ({"geom_param": {"radius": 0.2}}, {"geom_param": "invalid"}, {"alternative_id": "invalid"}):
        with pytest.raises(ValueError, match="provider_mode=parametric_parts"):
            engine.predict(cond, geom=geom)
    result = engine.predict(cond, geom={"geom_id": "example_label"})
    assert result.diagnostics["coord_grid_source_applied"] == "normalized"
    assert result.diagnostics["physics_diagnostics_available"] is False
    assert result.diagnostics["finite_ratio_ne"] == 1.0
    assert not (engine.store.root / "single").exists()
