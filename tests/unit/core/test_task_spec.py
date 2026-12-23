import pytest

from plasma_surrogate.core.task_spec import GridSpec, TaskSpec, write_run_metadata


def test_task_spec_derives_order_and_units_from_declared_targets():
    grid = GridSpec(("y", "x"), ("x", "y"), (4, 8), "normalized", "grid")
    targets = [{"id": "power", "units": "W"}, {"id": "temperature", "units": "K"}]
    task = TaskSpec(grid, "geometry", targets)
    assert task.units == {"power": "W", "temperature": "K"}
    assert task.output_layout == {"order": "C", "shape": [2, 4, 8], "vars": ["power", "temperature"]}
    with pytest.raises(ValueError, match="unique"):
        TaskSpec(grid, "geometry", targets * 2)


def test_task_metadata_cannot_override_declared_units(tmp_path):
    with pytest.raises(ValueError, match="declare targets in dataset.targets"):
        write_run_metadata(tmp_path, {"task_spec": {"units": {"ne": "m^-3"}}})
