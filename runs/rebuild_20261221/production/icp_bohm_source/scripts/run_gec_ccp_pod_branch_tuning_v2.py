#!/usr/bin/env python3
"""Validation-only branch tuning for the GEC-CCP POD-DeepONet.

This experiment changes only the coefficient-prediction branch.  The checked-
in ``gec_ccp_nn_operator_comparison_v1`` configuration remains the source of
truth for the dataset, split, POD basis controls, optimizer, field loss, and
validation objective.  Candidate selection reads only the interpolation
validation objective; test metrics are first consumed by ``summarize`` after
the candidate has been locked.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT))
from scripts.run_benchmarkrun_ext0520 import run_config
from experiments.foundation.run_frozen_task import execution_seconds
from scripts.summarize_gec_ccp_nn_operator_comparison_v1 import validation_version
from plasma_surrogate.core.config import read_config, write_config


MODEL = "deeponet_pod"
MODEL_FAMILY = "pod_operator"
SIZE = 78
TUNING_SEED = 412
FINAL_SEEDS = (411, 412, 413)
TARGETS = ("ne", "ni", "Te", "phi")
DEFAULT_ROOT = Path("runs/gec_ccp_pod_branch_tuning_current")
BASE_CONFIG_ROOT = Path("configs/experimental/gec_ccp_nn_operator_comparison_v1")
BASELINE_ROOT = Path("runs/gec_ccp_nn_operator_comparison_v1")
CONFIG_NAME = f"{MODEL}.yaml"


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    hidden: tuple[int, ...]
    descriptor_normalization: str
    preference: int


CANDIDATES = (
    Candidate("raw_act_h192x2", (192, 192), "none", 2),
    Candidate("zscore_act_h128x2", (128, 128), "train_zscore", 1),
    Candidate("zscore_act_h64x3", (64, 64, 64), "train_zscore", 0),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("prepare", "tune", "select", "final", "summarize", "all"),
        default="all",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--base-config-root", type=Path, default=BASE_CONFIG_ROOT)
    parser.add_argument("--baseline-root", type=Path, default=BASELINE_ROOT)
    return parser.parse_args()


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = read_config(path)
    if not isinstance(payload, dict):
        raise ValueError(f"expected YAML mapping: {path}")
    return dict(payload)


def _write_yaml(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_config(temporary, dict(payload), base_dir=REPOSITORY_ROOT)
    temporary.replace(path)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fields = list(rows[0])
    for index, row in enumerate(rows):
        unexpected = sorted(set(row) - set(fields))
        if unexpected:
            raise ValueError(f"CSV row {index} has unexpected fields: {unexpected}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{field: row.get(field, "") for field in fields} for row in rows])
    temporary.replace(path)


def _read_csv(path: Path, *, exactly_one: bool = False) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    if exactly_one and len(rows) != 1:
        raise ValueError(f"expected exactly one CSV row: {path}, rows={len(rows)}")
    return rows


def _finite_float(row: Mapping[str, Any], key: str, *, context: str) -> float:
    try:
        value = float(row.get(key, float("nan")))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be numeric: {context}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite: {context}")
    return value


def _base_config(base_config_root: Path, seed: int) -> dict[str, Any]:
    return _read_yaml(
        Path(base_config_root) / f"seed_{seed}" / f"n{SIZE}" / CONFIG_NAME
    )


def _branch_payload(candidate: Candidate) -> dict[str, Any]:
    return {
        "activation": "gelu",
        "activate_last_hidden": True,
        "descriptor": {
            "mode": "raw",
            "dim": 114,
            "condition_dim": 4,
            "normalization": candidate.descriptor_normalization,
        },
    }


def _apply_candidate(
    base: dict[str, Any],
    candidate: Candidate,
    *,
    seed: int,
    output_dir: Path,
    phase: str,
) -> dict[str, Any]:
    """Apply one branch candidate while retaining the frozen benchmark contract."""

    if phase not in {"validation_screen", "final_three_seed"}:
        raise ValueError(f"unsupported phase: {phase!r}")
    out = copy.deepcopy(base)
    out["seed"] = int(seed)
    out["run_dir"] = output_dir.as_posix()
    out["eval"]["protocol_variant"] = f"pod_branch_tuned_v2_{phase}_n{SIZE}_seed{seed}"
    dataset = out["dataset"]
    split = out["preprocessing"]["split"]
    section = out["models"][MODEL]
    runtime = out["runtime"]
    structure = runtime["structure"]
    if dataset["index_csv"] != "index_78.csv" or dataset["cond_columns"] != ["PP0", "Td", "gamma", "PA"]:
        raise ValueError("POD branch tuning requires index_78.csv with the four original conditions")
    if out["eval_protocol"] != {"mode": "primary_axis", "primary_split": "interp"}:
        raise ValueError("POD branch tuning must remain primary-axis interpolation")
    if split["interp_mode"] != "marginal" or split["seed"] != 7:
        raise ValueError("POD branch tuning requires marginal interpolation with split seed 7")
    if out["train"]["loss"]["protocol"] != "plasma_surrogate_v3":
        raise ValueError("POD branch tuning field-loss protocol changed")
    if section["selection"]["mode"] != "best_val_spatial_objective":
        raise ValueError("POD branch tuning selection objective changed")
    if not (
        runtime["input_mode"] == "table_plus_structure"
        and structure["adapter_mode"] == "descriptor_branch"
        and structure["descriptor_profile"] == "struct_desc_v2"
    ):
        raise ValueError("POD descriptor runtime contract changed")
    section["model_cfg"].update(hidden=list(candidate.hidden), branch=_branch_payload(candidate))
    return out


def prepare_tuning(root: Path, *, base_config_root: Path = BASE_CONFIG_ROOT) -> None:
    base = _base_config(base_config_root, TUNING_SEED)
    manifest: list[dict[str, Any]] = []
    for candidate in CANDIDATES:
        candidate_root = Path(root) / "tuning" / candidate.candidate_id
        run_root = candidate_root / "run"
        config_path = candidate_root / "configs" / f"seed_{TUNING_SEED}" / f"n{SIZE}" / CONFIG_NAME
        payload = _apply_candidate(
            base,
            candidate,
            seed=TUNING_SEED,
            output_dir=run_root / f"n{SIZE}" / MODEL,
            phase="validation_screen",
        )
        _write_yaml(config_path, payload)
        manifest.append(
            {
                **asdict(candidate),
                "hidden": list(candidate.hidden),
                "seed": TUNING_SEED,
                "selection_data": "interpolation_validation_only",
                "test_metrics_used_for_selection": False,
                "eval_protocol": "primary_axis:interp:marginal",
                "config": config_path.as_posix(),
                "run_root": run_root.as_posix(),
            }
        )
    _write_json(Path(root) / "tuning" / "candidate_manifest.json", manifest)


def run_tuning(
    root: Path,
    *,
    base_config_root: Path = BASE_CONFIG_ROOT,
) -> None:
    prepare_tuning(root, base_config_root=base_config_root)
    for candidate in CANDIDATES:
        candidate_root = Path(root) / "tuning" / candidate.candidate_id
        print(f"[POD BRANCH TUNING] {candidate.candidate_id}", flush=True)
        run_config(candidate_root / "configs" / f"seed_{TUNING_SEED}" / f"n{SIZE}" / CONFIG_NAME, MODEL, TUNING_SEED)


def _leaderboard_path(root: Path, candidate: Candidate) -> Path:
    return (
        Path(root)
        / "tuning"
        / candidate.candidate_id
        / "run"
        / f"n{SIZE}"
        / MODEL
        / "leaderboard.csv"
    )


def collect_tuning(root: Path) -> list[dict[str, Any]]:
    """Collect validation fields only; test columns cannot influence selection."""

    leaderboards = [_read_csv(_leaderboard_path(root, candidate), exactly_one=True)[0] for candidate in CANDIDATES]
    version = validation_version(leaderboards, split="interp")
    rows = []
    for candidate, leaderboard in zip(CANDIDATES, leaderboards):
        context = f"candidate={candidate.candidate_id}"
        rows.append(
            {
                "candidate_id": candidate.candidate_id,
                "validation_spatial_objective": _finite_float(
                    leaderboard,
                    "validation_selection_value",
                    context=context,
                ),
                "selected_epoch": int(
                    _finite_float(leaderboard, "validation_selected_epoch", context=context)
                ),
                "validation_metric": leaderboard["validation_selection_metric"],
                "validation_objective_version": version,
                "hidden": "x".join(str(value) for value in candidate.hidden),
                "descriptor_normalization": candidate.descriptor_normalization,
                "preference": candidate.preference,
            }
        )
    return rows


def select_candidate(root: Path) -> Candidate:
    rows = collect_tuning(root)
    selected_row = min(
        rows,
        key=lambda row: (
            float(row["validation_spatial_objective"]),
            int(row["preference"]),
        ),
    )
    selected_id = str(selected_row["candidate_id"])
    selected = next(item for item in CANDIDATES if item.candidate_id == selected_id)
    for row in rows:
        row["selected"] = str(row["candidate_id"]) == selected_id
    _write_csv(Path(root) / "tuning" / "validation_results.csv", rows)
    _write_json(
        Path(root) / "tuning" / "selection.json",
        {
            "selected_candidate": selected_id,
            "selection_source": "interpolation validation only",
            "selection_metric": "best_val_spatial_objective",
            "objective_mode": "min",
            "test_metrics_consulted": False,
            "selected_validation_value": float(
                selected_row["validation_spatial_objective"]
            ),
            "candidate": {**asdict(selected), "hidden": list(selected.hidden)},
        },
    )
    return selected


def _load_selected(root: Path) -> Candidate:
    path = Path(root) / "tuning" / "selection.json"
    if not path.exists():
        return select_candidate(root)
    payload = json.loads(path.read_text(encoding="utf-8"))
    selected_id = str(payload["selected_candidate"])
    matches = [item for item in CANDIDATES if item.candidate_id == selected_id]
    if len(matches) != 1:
        raise ValueError(f"unknown selected POD branch candidate: {selected_id!r}")
    return matches[0]


def prepare_final(
    root: Path,
    selected: Candidate,
    *,
    base_config_root: Path = BASE_CONFIG_ROOT,
) -> None:
    for seed in FINAL_SEEDS:
        run_root = Path(root) / "final" / f"seed_{seed}"
        payload = _apply_candidate(
            _base_config(base_config_root, seed),
            selected,
            seed=seed,
            output_dir=run_root / f"n{SIZE}" / MODEL,
            phase="final_three_seed",
        )
        path = (
            Path(root)
            / "final"
            / "configs"
            / f"seed_{seed}"
            / f"n{SIZE}"
            / CONFIG_NAME
        )
        _write_yaml(path, payload)


def run_final(
    root: Path,
    *,
    base_config_root: Path = BASE_CONFIG_ROOT,
) -> None:
    selected = _load_selected(root)
    prepare_final(root, selected, base_config_root=base_config_root)
    for seed in FINAL_SEEDS:
        run_config(root / "final" / "configs" / f"seed_{seed}" / f"n{SIZE}" / CONFIG_NAME, MODEL, seed)


def _model_leaderboard(run_root: Path, seed: int, model: str) -> tuple[Path, dict[str, str]]:
    path = Path(run_root) / f"seed_{seed}" / f"n{SIZE}" / model / "leaderboard.csv"
    return path, _read_csv(path, exactly_one=True)[0]


def _status_seconds(run_root: Path, seed: int, model: str) -> float:
    return execution_seconds(run_root / f"seed_{seed}" / f"n{SIZE}" / model)


def _mean_std(values: Iterable[float]) -> tuple[float, float]:
    sequence = [float(value) for value in values]
    if not sequence:
        raise ValueError("cannot aggregate an empty metric sequence")
    return statistics.fmean(sequence), statistics.stdev(sequence) if len(sequence) > 1 else 0.0


def _summary_metrics(row: Mapping[str, Any], *, context: str) -> dict[str, float]:
    target_r2 = {
        target: _finite_float(row, f"test_r2_{target}_plasma", context=context)
        for target in TARGETS
    }
    return {
        "validation_selection_value": _finite_float(
            row, "validation_selection_value", context=context
        ),
        "surrogate_quality_score": _finite_float(
            row, "surrogate_quality_score", context=context
        ),
        "test_r2_plasma_mean": statistics.fmean(target_r2.values()),
        **{f"test_r2_{target}_plasma": value for target, value in target_r2.items()},
    }


def _aggregate_model(
    *,
    label: str,
    run_root: Path,
    model: str,
    seeds: Iterable[int] = FINAL_SEEDS,
) -> dict[str, Any]:
    seed_metrics: list[dict[str, float]] = []
    seconds: list[float] = []
    leaders = {seed: _model_leaderboard(run_root, int(seed), model)[1] for seed in seeds}
    version = validation_version(list(leaders.values()), split="interp")
    for seed, leaderboard in leaders.items():
        seed_metrics.append(
            _summary_metrics(leaderboard, context=f"{label}, seed={seed}")
        )
        seconds.append(_status_seconds(run_root, int(seed), model))
    out: dict[str, Any] = {
        "model": label,
        "source_root": Path(run_root).as_posix(),
        "n_seeds": len(seed_metrics),
        "validation_selection_objective_version": version,
    }
    for key in seed_metrics[0]:
        mean, std = _mean_std(row[key] for row in seed_metrics)
        out[f"{key}_mean"] = mean
        out[f"{key}_std"] = std
    mean_seconds, std_seconds = _mean_std(seconds)
    out["seconds_mean"] = mean_seconds
    out["seconds_std"] = std_seconds
    return out


def _manifest_row(
    *,
    root: Path,
    selected: Candidate,
    selected_seed: int,
    leaderboard_path: Path,
    leaderboard: Mapping[str, Any],
) -> dict[str, Any]:
    model_root = Path(root) / "final" / f"seed_{selected_seed}" / f"n{SIZE}" / MODEL
    loss_hash = str(leaderboard.get("loss_protocol_definition_hash", "")).strip()
    run_manifest_path = model_root / "manifest.json"
    if run_manifest_path.exists():
        run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        loss_hash = str(
            dict(run_manifest.get("training", {}) or {}).get(
                "loss_protocol_definition_hash", loss_hash
            )
        ).strip()
    if not loss_hash:
        raise ValueError(
            f"selected final run is missing loss_protocol_definition_hash: {model_root}"
        )
    return {
        "dataset_size": SIZE,
        "model_id": MODEL,
        "family": MODEL_FAMILY,
        "validation_selection_objective_version": leaderboard["validation_selection_objective_version"],
        "seed": selected_seed,
        "validation_selection_metric": str(
            leaderboard.get("validation_selection_metric", "selected_epoch_score")
        ),
        "validation_selection_value": _finite_float(
            leaderboard,
            "validation_selection_value",
            context=f"selected final seed={selected_seed}",
        ),
        "validation_selection_mode": str(
            leaderboard.get("validation_selection_mode", "min")
        ),
        "validation_selection_reliable": str(
            leaderboard.get("validation_selection_reliable", "True")
        ),
        "leaderboard": leaderboard_path.as_posix(),
        "run_root": model_root.as_posix(),
        "selection_split": "interp",
        "protocol_variant": str(leaderboard.get("protocol_variant", "")),
        "scaler_fit_split": str(leaderboard.get("scaler_fit_split", "interp")),
        "selection_source": "minimum_finite_training_validation_objective_across_final_seeds",
        "test_metrics_used_for_selection": False,
        "loss_protocol_definition_hash": loss_hash,
        "quality_score_definition_hash": str(
            leaderboard.get("quality_score_definition_hash", "")
        ),
        "target_schema_hash": str(leaderboard.get("target_schema_hash", "")),
        "candidate_id": selected.candidate_id,
        "branch_hidden": "x".join(str(value) for value in selected.hidden),
        "descriptor_normalization": selected.descriptor_normalization,
    }


def summarize_final(
    root: Path,
    *,
    baseline_root: Path = BASELINE_ROOT,
) -> None:
    """Read test metrics only after the validation-selected candidate is locked."""

    root = Path(root)
    selected = _load_selected(root)
    tuning_rows = collect_tuning(root)
    final_rows: list[dict[str, Any]] = []
    final_leaderboards: dict[int, tuple[Path, dict[str, str]]] = {}
    for seed in FINAL_SEEDS:
        path, leaderboard = _model_leaderboard(root / "final", seed, MODEL)
        metrics = _summary_metrics(leaderboard, context=f"tuned final seed={seed}")
        final_leaderboards[seed] = (path, leaderboard)
        final_rows.append(
            {
                "seed": seed,
                "candidate_id": selected.candidate_id,
                "seconds": _status_seconds(root / "final", seed, MODEL),
                **metrics,
            }
        )
    validation_version([row for _, row in final_leaderboards.values()], split="interp")
    _write_csv(root / "final" / "seed_metrics.csv", final_rows)

    selected_seed = min(
        FINAL_SEEDS,
        key=lambda seed: _finite_float(
            final_leaderboards[seed][1],
            "validation_selection_value",
            context=f"final seed={seed}",
        ),
    )
    selected_path, selected_leaderboard = final_leaderboards[selected_seed]
    _write_csv(
        root / "validation_selected" / "best_by_model.csv",
        [
            _manifest_row(
                root=root,
                selected=selected,
                selected_seed=selected_seed,
                leaderboard_path=selected_path,
                leaderboard=selected_leaderboard,
            )
        ],
    )

    comparison_specs = (
        ("Global-MLP (comparison v1)", Path(baseline_root), "global_mlp"),
        ("FNO (comparison v1)", Path(baseline_root), "fno"),
        ("POD-DeepONet (before)", Path(baseline_root), MODEL),
        ("POD-DeepONet branch tuned v2", root / "final", MODEL),
    )
    comparisons = [
        _aggregate_model(label=label, run_root=source, model=model)
        for label, source, model in comparison_specs
    ]
    versions = {row["validation_selection_objective_version"] for row in comparisons}
    if len(versions) != 1:
        raise ValueError(f"Different validation_selection_objective_version values in comparison: {versions}")
    _write_csv(root / "final" / "model_comparison.csv", comparisons)

    tuning_seconds = sum(
        execution_seconds(root / "tuning" / candidate.candidate_id / "run" / f"n{SIZE}" / MODEL)
        for candidate in CANDIDATES
    )
    final_seconds = sum(float(row["seconds"]) for row in final_rows)
    lines = [
        "# GEC-CCP POD-DeepONet branch tuning v2",
        "",
        f"Selected candidate: `{selected.candidate_id}` using interpolation validation only.",
        "Test metrics were not used for candidate or representative-seed selection.",
        "",
        "## Frozen contract",
        "",
        "- dataset/split: n78, split seed 7, primary interpolation only",
        "- POD basis, coefficient-loss weight, optimizer, target transforms, and spatial loss: unchanged",
        "- changed branch fields only: hidden layout, final hidden GELU, descriptor normalization",
        "",
        "## Validation screen",
        "",
        "| candidate | hidden | descriptor normalization | validation spatial objective | epoch | selected |",
        "|---|---:|---|---:|---:|---|",
    ]
    selected_id = selected.candidate_id
    for row in sorted(tuning_rows, key=lambda item: float(item["validation_spatial_objective"])):
        lines.append(
            f"| {row['candidate_id']} | {row['hidden']} | {row['descriptor_normalization']} | "
            f"{float(row['validation_spatial_objective']):.6f} | {int(row['selected_epoch'])} | "
            f"{'yes' if str(row['candidate_id']) == selected_id else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Final three-seed result",
            "",
            "| seed | validation objective | quality score | plasma R2 mean | seconds |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in final_rows:
        lines.append(
            f"| {int(row['seed'])} | {float(row['validation_selection_value']):.6f} | "
            f"{float(row['surrogate_quality_score']):.6f} | "
            f"{float(row['test_r2_plasma_mean']):.6f} | {float(row['seconds']):.1f} |"
        )
    lines.extend(
        [
            "",
            "## Same-protocol comparison",
            "",
            "| model | validation objective | quality score | plasma R2 mean | seconds/seed |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in comparisons:
        lines.append(
            f"| {row['model']} | {float(row['validation_selection_value_mean']):.6f} "
            f"+/- {float(row['validation_selection_value_std']):.6f} | "
            f"{float(row['surrogate_quality_score_mean']):.6f} +/- "
            f"{float(row['surrogate_quality_score_std']):.6f} | "
            f"{float(row['test_r2_plasma_mean_mean']):.6f} +/- "
            f"{float(row['test_r2_plasma_mean_std']):.6f} | "
            f"{float(row['seconds_mean']):.1f} |"
        )
    lines.extend(
        [
            "",
            "## Runtime",
            "",
            f"- validation screen: {tuning_seconds / 60.0:.1f} min",
            f"- final three seeds: {final_seconds / 60.0:.1f} min",
            f"- total training: {(tuning_seconds + final_seconds) / 60.0:.1f} min",
            "",
            "Artifacts: [validation results](tuning/validation_results.csv), "
            "[seed metrics](final/seed_metrics.csv), "
            "[model comparison](final/model_comparison.csv), and "
            "[validation-selected manifest](validation_selected/best_by_model.csv).",
            "",
        ]
    )
    (root / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = _parse_args()
    root = Path(args.root)
    if args.stage == "prepare":
        prepare_tuning(root, base_config_root=Path(args.base_config_root))
    elif args.stage == "tune":
        run_tuning(
            root,
            base_config_root=Path(args.base_config_root),
        )
    elif args.stage == "select":
        selected = select_candidate(root)
        prepare_final(
            root,
            selected,
            base_config_root=Path(args.base_config_root),
        )
        print(f"[POD BRANCH SELECTED] {selected.candidate_id}", flush=True)
    elif args.stage == "final":
        run_final(
            root,
            base_config_root=Path(args.base_config_root),
        )
    elif args.stage == "summarize":
        summarize_final(root, baseline_root=Path(args.baseline_root))
    else:
        run_tuning(
            root,
            base_config_root=Path(args.base_config_root),
        )
        selected = select_candidate(root)
        prepare_final(
            root,
            selected,
            base_config_root=Path(args.base_config_root),
        )
        print(f"[POD BRANCH SELECTED] {selected.candidate_id}", flush=True)
        run_final(
            root,
            base_config_root=Path(args.base_config_root),
        )
        summarize_final(root, baseline_root=Path(args.baseline_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
