from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "experiments"
    / "icp_stage4"
    / "scripts"
    / "generate_independent_coil_layout_pilot.py"
)
SPEC = importlib.util.spec_from_file_location("generate_independent_coil_layout_pilot", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_build_layouts_is_balanced_valid_and_reproducible() -> None:
    first = MODULE.build_layouts(seed=411)
    second = MODULE.build_layouts(seed=411)

    assert len(first) == 50
    assert [item[0] for item in first] == [item[0] for item in second]
    for count in range(2, 7):
        group = [item for item in first if item[2].coil_count == count]
        assert len(group) == 10
        assert sum(item[1] == "regular_anchor" for item in group) == 2
        assert sum(item[1] == "independent_irregular" for item in group) == 8
        for _, _, layout in group:
            assert np.min(np.diff(layout.r_centers)) >= 1.2 * layout.width - 1.0e-10
