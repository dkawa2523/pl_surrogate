"""Preprocessing split-plan builder."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from plasma_surrogate.features.geometry_feature_store import hash_json
from plasma_surrogate.preprocessing.split import (
    build_condition_grouped_splits,
    build_extrapolation_split,
    build_interpolation_split,
    build_structure_holdout_split,
)


SPLIT_NAMES = ("random", "structure_holdout", "interp", "extrap")


@dataclass(frozen=True)
class SplitPlan:
    memberships: dict[str, dict[str, list[str]]]
    structure_holdout_meta: dict[str, Any]
    extrapolation_cfg: dict[str, Any]

    def digest(self, fit_split: str) -> str:
        payload = {
            "splits": self.memberships,
            "scaler_fit_split": fit_split,
            "protocol_scaler_fit_splits": sorted(self.memberships),
        }
        if self.extrapolation_cfg:
            payload["split_extrapolation_cfg"] = self.extrapolation_cfg
        if self.structure_holdout_meta:
            payload["split_structure_holdout_meta"] = self.structure_holdout_meta
        return hash_json(payload)


def extrapolation_settings(split_cfg: dict, cond_order: list[str]) -> dict:
    cfg = split_cfg.get("extrapolation") or {}
    return {
        "key": str(cfg.get("key", cond_order[0])),
        "direction": str(cfg.get("direction", "high")).strip().lower(),
        "holdout_ratio": float(cfg.get("holdout_ratio", 0.2)),
        "val_ratio": float(cfg.get("val_ratio", 0.2)),
    }


def validate_membership(raw: Any, *, context: str) -> dict[str, list[str]]:
    """Read fixed or saved membership in its original case order."""
    if not isinstance(raw, dict):
        raise ValueError(f"{context} must contain train, val, and test partitions")
    partitions: dict[str, list[str]] = {}
    seen: dict[str, str] = {}
    for partition in ("train", "val", "test"):
        values = raw.get(partition)
        if not isinstance(values, list) or not values:
            raise ValueError(f"{context} partition {partition!r} must be a nonempty list of case IDs")
        case_ids = [str(value) for value in values]
        for case_id in case_ids:
            if case_id in seen:
                raise ValueError(
                    f"{context} repeats case ID {case_id!r} in partitions {seen[case_id]!r} and {partition!r}"
                )
            seen[case_id] = partition
        partitions[partition] = case_ids
    return partitions


def default_fit_split(split_cfg: dict[str, Any]) -> str:
    fixed = split_cfg.get("fixed_interp")
    only = fixed.get("only", False) if isinstance(fixed, dict) else False
    if not isinstance(only, bool):
        raise ValueError("split.fixed_interp.only must be a boolean")
    return "interp" if only else "random"


def resolve_fit_split(preprocessing_cfg: dict[str, Any]) -> str:
    """Resolve the split consumed by standalone fitting and training."""
    split_name = str(dict(preprocessing_cfg.get("scalers", {})).get(
        "fit_split", default_fit_split(preprocessing_cfg.get("split", {}))
    )).strip().lower()
    if split_name not in SPLIT_NAMES:
        raise ValueError("preprocessing.scalers.fit_split must be one of: random, interp, extrap, structure_holdout")
    return split_name


class SplitPlanBuilder:
    def __init__(self, split_cfg: dict[str, Any]):
        self.cfg = dict(split_cfg or {})

    @staticmethod
    def _case_value(case: dict[str, Any], key: str) -> Any:
        if key in case:
            return case[key]
        cond = dict(case.get("cond", {}) or {})
        if key in cond:
            return cond[key]
        raise KeyError(key)

    def _fixed_interp(self, *, case_ids: list[str]) -> dict[str, list[str]] | None:
        """Load an explicitly frozen interpolation membership when configured.

        This is intended for controlled training-size ablations where validation and
        test memberships must remain unchanged while some original training cases are
        deliberately left unused.
        """

        raw_cfg = self.cfg.get("fixed_interp")
        if raw_cfg is None:
            return None
        if not isinstance(raw_cfg, dict):
            raise TypeError("split.fixed_interp must be a mapping")
        cfg = dict(raw_cfg)
        path_raw = str(cfg.get("path", "")).strip()
        inline = cfg.get("membership")
        if bool(path_raw) == bool(inline is not None):
            raise ValueError("split.fixed_interp requires exactly one of path or membership")
        if path_raw:
            path = Path(path_raw)
            if not path.exists():
                raise FileNotFoundError(f"split.fixed_interp.path does not exist: {path}")
            with path.open("r", encoding="utf-8") as stream:
                payload = json.load(stream)
        else:
            payload = inline
        membership = validate_membership(payload, context="split.fixed_interp")
        known = set(case_ids)
        used = set().union(*membership.values())
        unknown = sorted(used - known)
        if unknown:
            raise ValueError(f"split.fixed_interp references unknown case IDs: {unknown}")
        unassigned = sorted(known - used)
        if unassigned and not bool(cfg.get("allow_unassigned", False)):
            raise ValueError(
                "split.fixed_interp leaves dataset cases unassigned; set allow_unassigned=true "
                f"for a deliberate training-size ablation. unassigned={unassigned}"
            )
        return membership

    def _structure_holdout(
        self,
        *,
        cases: list[dict[str, Any]],
        case_ids: list[str],
        ratios: tuple[float, float, float],
    ) -> tuple[dict[str, list[str]], dict[str, Any]]:
        raw_cfg = self.cfg.get("structure_holdout", {})
        if raw_cfg is None:
            raw_cfg = {}
        if not isinstance(raw_cfg, dict):
            raise TypeError("split.structure_holdout must be a mapping")
        cfg = dict(raw_cfg)
        enabled_raw = cfg.get("enabled", "auto")
        if isinstance(enabled_raw, str):
            enabled = enabled_raw.strip().lower()
            if enabled not in {"auto", "true", "false"}:
                raise ValueError("split.structure_holdout.enabled must be one of: auto, true, false")
        else:
            enabled = "true" if bool(enabled_raw) else "false"
        if enabled == "false":
            raise ValueError("Requested split.structure_holdout conflicts with enabled=false")

        group_keys_raw = cfg.get("group_keys", [])
        if isinstance(group_keys_raw, str):
            group_keys = [group_keys_raw]
        else:
            group_keys = [str(value) for value in list(group_keys_raw or [])]
        group_key = str(cfg.get("group_key", "")).strip()
        group_source = ""
        groups: list[Any] | None = None

        if group_keys:
            try:
                groups = [tuple(self._case_value(case, key) for key in group_keys) for case in cases]
            except KeyError as exc:
                raise ValueError(
                    f"split.structure_holdout.group_keys references missing case/condition key: {exc.args[0]!r}"
                ) from exc
            group_source = "configured_group_keys"
        elif group_key:
            try:
                groups = [self._case_value(case, group_key) for case in cases]
            except KeyError as exc:
                raise ValueError(
                    f"split.structure_holdout.group_key references missing case/condition key: {group_key!r}"
                ) from exc
            group_keys = [group_key]
            group_source = "configured_group_key"
        else:
            # Prefer explicit geometry identities.  A structure_npz path is deliberately not
            # accepted here: ICP stores one pack per operating case, so using that path would
            # silently turn a structure holdout back into a case-wise split.
            for candidate in ("base_name", "structure_group", "geom_id"):
                if all(str(case.get(candidate, "")).strip() for case in cases):
                    groups = [str(case[candidate]) for case in cases]
                    group_keys = [candidate]
                    group_source = f"auto:{candidate}"
                    break

        distinct = len(set(groups or []))
        if groups is None or distinct < 3:
            reason = "missing_structure_group" if groups is None else f"insufficient_structure_groups:{distinct}"
            raise ValueError(
                "Structure-group holdout requested but unavailable; provide at least 3 groups via "
                "case.base_name/structure_group/geom_id or split.structure_holdout.group_key(s). "
                f"reason={reason}"
            )

        structure_split = build_structure_holdout_split(
            case_ids,
            structure_groups=groups,
            seed=int(cfg.get("seed", self.cfg.get("seed", 0))),
            ratios=tuple(cfg.get("ratios", ratios)),
        )
        group_by_case = {cid: str(group) for cid, group in zip(case_ids, groups)}
        memberships = {
            split_name: {group_by_case[cid] for cid in structure_split[split_name]}
            for split_name in ("train", "val", "test")
        }
        if (
            memberships["train"] & memberships["val"]
            or memberships["train"] & memberships["test"]
            or memberships["val"] & memberships["test"]
        ):
            raise RuntimeError("Structure holdout group leakage detected after split construction")
        return structure_split, {
            "group_disjoint": True,
            "structure_content_identity": "unverified",
            "group_source": group_source,
            "group_keys": group_keys,
            "n_structure_groups": distinct,
            "fallback_reason": "",
            "group_by_case": group_by_case,
        }

    def build(
        self, *, cases: list[dict[str, Any]], cond_order: list[str],
        split_names: tuple[str, ...],
    ) -> SplitPlan:
        if not split_names or len(set(split_names)) != len(split_names) or set(split_names) - set(SPLIT_NAMES):
            raise ValueError(f"Unknown or empty requested splits: {split_names!r}")
        if default_fit_split(self.cfg) == "interp":
            if split_names != ("interp",):
                raise ValueError("split.fixed_interp.only conflicts with the requested evaluation splits")
            if (self.cfg.get("structure_holdout") or {}).get("required"):
                raise ValueError("split.structure_holdout.required conflicts with split.fixed_interp.only")
        ratios = tuple(self.cfg.get("ratios", [0.7, 0.15, 0.15]))
        case_ids = [str(c["case_id"]) for c in cases]
        split_groups = [str(c.get("split_group", c["case_id"])) for c in cases]
        cond_by_case = {str(c["case_id"]): c["cond"] for c in cases}
        condition_group_ties = bool(self.cfg.get("condition_group_ties", True))
        if not condition_group_ties:
            raise ValueError(
                "split.condition_group_ties=false is unsafe and unsupported; "
                "complete condition tuples must remain in one partition"
            )
        removed_extrap_keys = [
            key
            for key in ("pressure_extrap_key", "pressure_extrap_holdout_ratio", "pressure_extrap_val_ratio")
            if key in self.cfg
        ]
        if removed_extrap_keys:
            raise ValueError(
                "split.pressure_extrap_* keys are removed; use split.extrapolation."
                f" Removed keys: {removed_extrap_keys}"
            )
        interp_mode = str(self.cfg.get("interp_mode", "marginal")).strip().lower()
        if interp_mode not in {"marginal", "overlap"}:
            raise ValueError("split.interp_mode must be one of: marginal, overlap")

        splits = {}
        structure_meta = {}
        extrapolation = {}
        if "random" in split_names:
            splits["random"] = build_condition_grouped_splits(
                case_ids, cond_values=cond_by_case, keys=cond_order, split_groups=split_groups,
                seed=int(self.cfg.get("seed", 0)), ratios=ratios,
            )
        if "structure_holdout" in split_names:
            splits["structure_holdout"], structure_meta = self._structure_holdout(
                cases=cases, case_ids=case_ids, ratios=ratios,
            )
        if "interp" in split_names:
            splits["interp"] = self._fixed_interp(case_ids=case_ids) or build_interpolation_split(
                case_ids, cond_values=cond_by_case, keys=cond_order, split_groups=split_groups,
                seed=int(self.cfg.get("seed", 0)), ratios=ratios, mode=interp_mode,
            )
        if "extrap" in split_names:
            extrapolation = extrapolation_settings(self.cfg, cond_order)
            splits["extrap"] = build_extrapolation_split(
                case_ids, cond_values=cond_by_case, key=extrapolation["key"],
                direction=extrapolation["direction"], holdout_ratio=extrapolation["holdout_ratio"],
                val_ratio_within_remain=extrapolation["val_ratio"],
            )
        return SplitPlan(splits, structure_meta, extrapolation)


__all__ = ["SPLIT_NAMES", "validate_membership", "extrapolation_settings", "SplitPlan", "SplitPlanBuilder", "default_fit_split", "resolve_fit_split"]
