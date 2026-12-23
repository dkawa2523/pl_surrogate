from __future__ import annotations

import pytest

from plasma_surrogate.preprocessing.split_plan import SplitPlanBuilder


def _cases():
    return [
        {"case_id": f"c{i}", "split_group": f"g{i}", "cond": {"p": float(i), "q": float(i % 2)}}
        for i in range(10)
    ]


def test_split_plan_builder_builds_real_structure_holdout_from_base_name():
    cases = [
        {
            "case_id": f"{base}_{i}",
            "split_group": f"{base}_{i}",
            "base_case_id": f"operating_case_{base}_{i}",
            "base_name": base,
            "cond": {"p": float(i), "q": float(i % 2)},
        }
        for base in ("base2", "base3", "base4")
        for i in range(4)
    ]
    plan = SplitPlanBuilder(
        {
            "seed": 0,
            "ratios": [0.5, 0.25, 0.25],
            "structure_holdout": {"required": True},
        }
    ).build(cases=cases, cond_order=["p", "q"], split_names=("structure_holdout",))
    membership = {
        cid: split_name
        for split_name in ("train", "val", "test")
        for cid in plan.memberships["structure_holdout"][split_name]
    }
    assert plan.structure_holdout_meta["group_disjoint"] is True
    assert plan.structure_holdout_meta["group_keys"] == ["base_name"]
    for base in ("base2", "base3", "base4"):
        assert len({membership[c["case_id"]] for c in cases if c["base_name"] == base}) == 1


def test_split_plan_builder_fails_fast_when_structure_holdout_is_required_but_missing():
    with pytest.raises(ValueError, match="Structure-group holdout requested but unavailable"):
        SplitPlanBuilder({"structure_holdout": {"required": True}}).build(
            cases=_cases(),
            cond_order=["p", "q"], split_names=("structure_holdout",),
        )


def test_split_plan_builder_rejects_removed_pressure_extrap_keys():
    with pytest.raises(ValueError, match="pressure_extrap"):
        SplitPlanBuilder({"pressure_extrap_key": "p"}).build(cases=_cases(), cond_order=["p"], split_names=("extrap",))


def test_split_plan_builder_rejects_disabling_condition_tie_grouping():
    with pytest.raises(ValueError, match="condition_group_ties=false"):
        SplitPlanBuilder({"condition_group_ties": False}).build(cases=_cases(), cond_order=["p", "q"], split_names=("interp",))


def test_split_plan_builder_accepts_fixed_interp_with_deliberately_unassigned_train_cases():
    membership = {
        "train": ["c0", "c3", "c6"],
        "val": ["c1", "c4"],
        "test": ["c2", "c5"],
    }
    plan = SplitPlanBuilder(
        {
            "seed": 0,
            "ratios": [0.6, 0.2, 0.2],
            "fixed_interp": {"membership": membership, "allow_unassigned": True},
        }
    ).build(cases=_cases(), cond_order=["p", "q"], split_names=("interp",))

    assert plan.memberships == {"interp": membership}


def test_split_plan_builder_rejects_fixed_interp_overlap():
    membership = {
        "train": ["c0", "c1"],
        "val": ["c1", "c2"],
        "test": ["c3"],
    }
    with pytest.raises(ValueError, match="repeats case ID 'c1' in partitions 'train' and 'val'"):
        SplitPlanBuilder(
            {"fixed_interp": {"membership": membership, "allow_unassigned": True}}
        ).build(cases=_cases(), cond_order=["p", "q"], split_names=("interp",))


def test_declared_structure_split_does_not_require_an_unused_random_partition():
    cases = [
        {"case_id": f"g{group}_p{power}", "split_group": f"g{group}", "cond": {"power": float(power)}}
        for group in range(3) for power in range(3)
    ]
    builder = SplitPlanBuilder({"structure_holdout": {"group_key": "split_group", "required": True}})
    with pytest.raises(ValueError, match="At least 3 case IDs"):
        builder.build(cases=cases, cond_order=["power"], split_names=("random",))
    plan = builder.build(cases=cases, cond_order=["power"], split_names=("structure_holdout",))
    assert set(plan.memberships) == {"structure_holdout"}
    assert plan.structure_holdout_meta["group_disjoint"] is True
    assert sorted(map(len, plan.memberships["structure_holdout"].values())) == [3, 3, 3]
    groups = [{case_id.split("_")[0] for case_id in values} for values in plan.memberships["structure_holdout"].values()]
    assert len(set.union(*groups)) == 3
    assert all(not left & right for i, left in enumerate(groups) for right in groups[i + 1:])


@pytest.mark.parametrize("structure_cfg", [{}, {"enabled": False}])
def test_explicit_structure_split_cannot_fall_back_to_another_partition(structure_cfg):
    with pytest.raises(ValueError, match="Structure-group holdout requested|Requested split.structure_holdout"):
        SplitPlanBuilder({"structure_holdout": structure_cfg}).build(
            cases=_cases(), cond_order=["p", "q"], split_names=("structure_holdout",),
        )


def test_fixed_interp_rejects_string_instead_of_case_list():
    membership = {"train": "c0", "val": ["c1"], "test": ["c2"]}
    with pytest.raises(ValueError, match="split.fixed_interp partition 'train'"):
        SplitPlanBuilder({"fixed_interp": {"membership": membership}}).build(
            cases=_cases(), cond_order=["p", "q"], split_names=("interp",),
        )


def test_overlap_requires_held_out_levels_to_be_represented_in_train():
    with pytest.raises(ValueError, match="overlap is not feasible.*missing_train_marginal_levels"):
        SplitPlanBuilder({"interp_mode": "overlap"}).build(
            cases=_cases(), cond_order=["p", "q"], split_names=("interp",),
        )
