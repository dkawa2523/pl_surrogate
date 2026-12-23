#!/usr/bin/env python3
"""Build a focused index for the historical pre-chat GEC-CCP field plots.

This script does not retrain models or rerun inference.  It validates and
summarizes the immutable plot/metric artifacts that existed before the current
review, while preserving their legacy selection and split provenance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml


MODELS = ("global_mlp", "deeponet_pod", "fno")
SPLITS = ("interp", "extrap")
TARGETS = ("ne", "ni", "Te", "phi")
CASE_LABELS = ("best", "p25", "median", "p75", "worst")
EXPECTED_DATASET_ROOT = "data/outputs_merged_td_csv_periodic_ext0520"
EXPECTED_INDEX = "index_78.csv"
EXPECTED_INDEX_SHA256 = "d7ccc632beabfe20e8f8de4c2d07449a3a56e7df7750b3dc16c764008936e64f"
EXPECTED_INDEX_COLUMNS = (
    "case_id",
    "base_case_id",
    "split_group",
    "axis",
    "PP0",
    "Td",
    "gamma",
    "fields_npz",
)
EXPECTED_CONDITIONS = ("PP0", "Td", "gamma")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("runs/gec_ccp_all_models_best_spatial_truth_pred_error"),
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("runs/gec_ccp_prechat_evaluation_spatial_truth_pred_error"),
    )
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write an empty CSV: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"expected a YAML mapping: {path}")
    return payload


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON mapping: {path}")
    return payload


def _validate_dataset(*, workspace: Path) -> dict[str, Any]:
    index_path = workspace / EXPECTED_DATASET_ROOT / EXPECTED_INDEX
    digest = hashlib.sha256(index_path.read_bytes()).hexdigest()
    if digest != EXPECTED_INDEX_SHA256:
        raise ValueError(
            f"historical dataset index hash changed: expected={EXPECTED_INDEX_SHA256}, actual={digest}"
        )
    with index_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = tuple(reader.fieldnames or ())
        rows = list(reader)
    if columns != EXPECTED_INDEX_COLUMNS:
        raise ValueError(f"historical dataset columns changed: {columns}")
    case_ids = [row["case_id"] for row in rows]
    if len(case_ids) != 78 or len(set(case_ids)) != 78:
        raise ValueError("historical dataset must contain exactly 78 unique case IDs")
    return {
        "path": index_path,
        "sha256": digest,
        "columns": columns,
        "cases": len(case_ids),
    }


def _resolve_run_root(raw: str, *, workspace: Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return workspace / path


def _relative_link(path: Path, *, start: Path) -> str:
    return os.path.relpath(path, start=start).replace("\\", "/")


def _aggregate_field_rows(rows: Iterable[dict[str, str]]) -> list[dict[str, Any]]:
    records = list(rows)
    out: list[dict[str, Any]] = []
    for model in MODELS:
        for split in SPLITS:
            subset = [row for row in records if row["model"] == model and row["split"] == split]
            if not subset:
                continue
            for target in TARGETS:
                values = np.asarray([float(row[f"rel_rmse_{target}"]) for row in subset], dtype=np.float64)
                out.append(
                    {
                        "model": model,
                        "split": split,
                        "cases": int(values.size),
                        "field": target,
                        "mean_rel_rmse": float(np.mean(values)),
                        "median_rel_rmse": float(np.median(values)),
                        "p90_rel_rmse": float(np.quantile(values, 0.9)),
                        "worst_rel_rmse": float(np.max(values)),
                    }
                )
    return out


def _validate_and_describe_runs(
    summary_rows: list[dict[str, str]],
    *,
    workspace: Path,
) -> list[dict[str, Any]]:
    descriptions: list[dict[str, Any]] = []
    for model in MODELS:
        model_rows = [row for row in summary_rows if row["model"] == model]
        run_roots = sorted({row["run_root"] for row in model_rows})
        if len(run_roots) != 1:
            raise ValueError(f"model={model} has ambiguous historical run roots: {run_roots}")
        run_root = _resolve_run_root(run_roots[0], workspace=workspace)
        cfg = _read_yaml(run_root / "resolved_config.yaml")
        dataset = dict(cfg.get("dataset", {}) or {})
        conditions = tuple(str(value) for value in dataset.get("cond_columns", []))
        if str(dataset.get("root", "")) != EXPECTED_DATASET_ROOT:
            raise ValueError(f"model={model} does not use the pre-chat dataset")
        if str(dataset.get("index_csv", "")) != EXPECTED_INDEX:
            raise ValueError(f"model={model} does not use {EXPECTED_INDEX}")
        if conditions != EXPECTED_CONDITIONS:
            raise ValueError(f"model={model} historical condition schema changed: {conditions}")

        eval_protocol = dict(cfg.get("eval_protocol", {}) or {})
        interp_name = (
            "split_interp_overlap_v1.json"
            if str(eval_protocol.get("interp_mode", "")) == "overlap"
            else "split_interp_marginal_v1.json"
        )
        interp = _read_json(run_root / "preprocessing" / "split" / interp_name)
        extrap = _read_json(run_root / "preprocessing" / "split" / "split_extrap_v1.json")
        split_counts = {
            "interp": {key: len(interp.get(key, [])) for key in ("train", "val", "test")},
            "extrap": {key: len(extrap.get(key, [])) for key in ("train", "val", "test")},
        }
        for split, payload in (("interp", interp), ("extrap", extrap)):
            plotted_cases = {row["case_id"] for row in model_rows if row["split"] == split}
            if plotted_cases != set(payload.get("test", [])):
                raise ValueError(f"model={model} split={split} plot cases do not match its historical test split")

        training = dict(dict(cfg.get("train", {}) or {}).get(model, {}) or {})
        model_cfg = dict(training.get("model_cfg", {}) or {})
        basis = dict(model_cfg.get("basis", {}) or {})
        descriptions.append(
            {
                "model": model,
                "run_root": run_roots[0].replace("\\", "/"),
                "dataset_root": dataset["root"],
                "index_csv": dataset["index_csv"],
                "condition_columns": json.dumps(list(conditions), ensure_ascii=False),
                "seed": int(cfg.get("seed", -1)),
                "input_mode": str(dict(cfg.get("runtime", {}) or {}).get("input_mode", "")),
                "epochs": int(training.get("epochs", 0)),
                "learning_rate": float(training.get("lr", float("nan"))),
                "pod_rank": basis.get("rank", ""),
                "selection_mode": str(dict(training.get("selection", {}) or {}).get("mode", "")),
                "historical_best_quality": float(model_rows[0].get("best_quality", "nan")),
                "interp_train": split_counts["interp"]["train"],
                "interp_val": split_counts["interp"]["val"],
                "interp_test": split_counts["interp"]["test"],
                "extrap_train": split_counts["extrap"]["train"],
                "extrap_val": split_counts["extrap"]["val"],
                "extrap_test": split_counts["extrap"]["test"],
            }
        )
    return descriptions


def _format_metric(value: Any) -> str:
    return f"{float(value):.4f}"


def _write_model_page(
    *,
    model: str,
    out_root: Path,
    source_root: Path,
    plot_rows: list[dict[str, str]],
    field_rows: list[dict[str, Any]],
    run_rows: list[dict[str, Any]],
) -> None:
    output = out_root / "model_summaries" / f"{model}.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    run = next(row for row in run_rows if row["model"] == model)
    lines = [
        f"# Historical pre-chat GEC-CCP: {model}",
        "",
        f"- source run: `{run['run_root']}`",
        f"- seed: `{run['seed']}`; input mode: `{run['input_mode']}`",
        "- 各図: Geometry / Mask、Truth、Prediction、Signed error",
        "- 代表ラベルは4物性平均rel.RMSEで選択。各表のrel.RMSEはその物性単独の値",
        "",
    ]
    for split in SPLITS:
        lines.extend([f"## {split}", ""])
        for target in TARGETS:
            aggregate = next(
                row
                for row in field_rows
                if row["model"] == model and row["split"] == split and row["field"] == target
            )
            candidates = [
                row
                for row in plot_rows
                if row["model"] == model and row["split"] == split and row["field"] == target
            ]
            by_label = {row["case_label"]: row for row in candidates}
            if set(by_label) != set(CASE_LABELS):
                raise ValueError(f"model={model} split={split} field={target} has incomplete representative plots")
            median = by_label["median"]
            median_png = _relative_link(source_root / median["png_path"], start=output.parent)
            lines.extend(
                [
                    f"### {target}",
                    "",
                    (
                        f"全{aggregate['cases']} test case: mean rel.RMSE "
                        f"`{_format_metric(aggregate['mean_rel_rmse'])}`, p90 "
                        f"`{_format_metric(aggregate['p90_rel_rmse'])}`。"
                    ),
                    "",
                    f"[![{model} {split} {target} median]({median_png})]({median_png})",
                    "",
                    "| 代表位置 | case | rel.RMSE | 図 |",
                    "| --- | --- | ---: | --- |",
                ]
            )
            for label in CASE_LABELS:
                row = by_label[label]
                png = _relative_link(source_root / row["png_path"], start=output.parent)
                pdf = _relative_link(source_root / row["pdf_path"], start=output.parent)
                lines.append(
                    f"| {label} | `{row['case_id']}` | {float(row['rel_rmse']):.4f} | "
                    f"[PNG]({png}) / [PDF]({pdf}) |"
                )
            lines.append("")
    output.write_text("\n".join(lines), encoding="utf-8")


def _write_index(
    *,
    out_root: Path,
    source_root: Path,
    field_rows: list[dict[str, Any]],
    run_rows: list[dict[str, Any]],
    plot_count: int,
    dataset_audit: dict[str, Any],
) -> None:
    lines = [
        "# GEC-CCP pre-chat historical spatial evaluation",
        "",
        "この索引は、本チャット開始前に評価済みだった旧GEC-CCPデータセットとcheckpointの成果物を、",
        "Global-MLP、DeepONet-POD、FNOの3モデルに絞って再整理したものです。再学習・再推論はしていません。",
        "",
        f"- dataset: `{EXPECTED_DATASET_ROOT}/{EXPECTED_INDEX}`",
        f"- dataset cases: `{dataset_audit['cases']}`; index SHA256: `{dataset_audit['sha256']}`",
        "- excluded newer processed dataset: `data/outputs_merged_td_csv_periodic_ext0520_v2`",
        f"- condition inputs used at the time: `{list(EXPECTED_CONDITIONS)}`（`PA`は未入力）",
        "- fields: `ne`, `ni`, `Te`, `phi`",
        "- figure layout: Geometry / Mask、Truth、Prediction、Signed error",
        "- historical interp: train/val/test = 54/11/13",
        "- historical PP0 extrap: train/val/test = 50/12/16",
        "- extrap PP0 allocation: train={1:27, 3:23}; val={3:4, 5:8}; test={5:16}",
        "",
        "## 全test caseの物性別平均rel.RMSE",
        "",
        "| model | split | cases | ne | ni | Te | phi | 4-field mean |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in MODELS:
        for split in SPLITS:
            rows = [row for row in field_rows if row["model"] == model and row["split"] == split]
            by_field = {row["field"]: row for row in rows}
            mean = float(np.mean([float(by_field[target]["mean_rel_rmse"]) for target in TARGETS]))
            lines.append(
                f"| {model} | {split} | {by_field['ne']['cases']} | "
                + " | ".join(_format_metric(by_field[target]["mean_rel_rmse"]) for target in TARGETS)
                + f" | **{mean:.4f}** |"
            )
    lines.extend(
        [
            "",
            "## モデル別",
            "",
            *[f"- [{model}](model_summaries/{model}.md)" for model in MODELS],
            "",
            "## 完全性",
            "",
            f"- representative field plots: `{plot_count}` PNG + `{plot_count}` PDF",
            "- missing files: `0`",
            f"- original 16-model index: [{source_root.name}]({_relative_link(source_root / 'index.md', start=out_root)})",
            "",
            "## 重要な制約",
            "",
            "- これは履歴再現用であり、現在のtrustworthy benchmarkではありません。",
            "- 旧indexには `PA` 列がありません。`PA`差がcase IDに現れるケースもありますが、モデル入力は `PP0, Td, gamma` だけです。",
            "- FNOのgeometryは固定・静的で、DeepONet-PODとGlobal-MLPはtable-onlyです。図のGeometry / Maskはcase固有構造学習の証拠ではありません。",
            "- モデルごとに異なるrun・seed・設定を選び、`best_quality`はtest leaderboard由来です。",
            "- PP0=5の一部をvalidationに使用しているため、完全に未観測なPP0=5 testではありません。",
            "- モデル間順位や現在のv3との優劣判定ではなく、チャット前の予測分布を確認する用途に限定してください。",
            "",
            "## CSV",
            "",
            "- [model_field_summary.csv](model_field_summary.csv)",
            "- [publication_field_plots.csv](publication_field_plots.csv)",
            "- [spatial_plot_summary.csv](spatial_plot_summary.csv)",
            "- [selected_spatial_plots.csv](selected_spatial_plots.csv)",
            "- [source_runs.csv](source_runs.csv)",
            "",
        ]
    )
    (out_root / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = _parse_args()
    workspace = Path.cwd().resolve()
    source_root = args.source_root.resolve()
    out_root = args.out_root.resolve()
    models = tuple(str(model) for model in args.models)
    if models != MODELS:
        raise ValueError(f"this historical review is frozen to models={MODELS}, got={models}")

    dataset_audit = _validate_dataset(workspace=workspace)

    summary_all = _read_csv(source_root / "spatial_plot_summary.csv")
    plots_all = _read_csv(source_root / "publication_field_plots.csv")
    selected_all = _read_csv(source_root / "selected_spatial_plots.csv")
    summary = [row for row in summary_all if row["model"] in MODELS]
    plots = [row for row in plots_all if row["model"] in MODELS]
    selected = [row for row in selected_all if row["model"] in MODELS]

    if len(summary) != 3 * (13 + 16):
        raise ValueError(f"unexpected historical case-row count: {len(summary)}")
    if len(plots) != 3 * 2 * 4 * 5:
        raise ValueError(f"unexpected historical plot-row count: {len(plots)}")
    if len(selected) != 3 * 2 * 5:
        raise ValueError(f"unexpected historical selected-row count: {len(selected)}")
    missing = [
        source_root / row[column]
        for row in plots
        for column in ("png_path", "pdf_path")
        if not (source_root / row[column]).exists()
    ]
    if missing:
        raise FileNotFoundError(f"missing historical plot files: {missing[:3]}")

    field_rows = _aggregate_field_rows(summary)
    run_rows = _validate_and_describe_runs(summary, workspace=workspace)
    out_root.mkdir(parents=True, exist_ok=True)
    _write_csv(out_root / "model_field_summary.csv", field_rows)
    _write_csv(out_root / "publication_field_plots.csv", plots)
    _write_csv(out_root / "spatial_plot_summary.csv", summary)
    _write_csv(out_root / "selected_spatial_plots.csv", selected)
    _write_csv(out_root / "source_runs.csv", run_rows)
    for model in MODELS:
        _write_model_page(
            model=model,
            out_root=out_root,
            source_root=source_root,
            plot_rows=plots,
            field_rows=field_rows,
            run_rows=run_rows,
        )
    _write_index(
        out_root=out_root,
        source_root=source_root,
        field_rows=field_rows,
        run_rows=run_rows,
        plot_count=len(plots),
        dataset_audit=dataset_audit,
    )
    print(f"source_root={source_root}")
    print(f"out_root={out_root}")
    print(f"models={len(MODELS)} case_rows={len(summary)} plot_rows={len(plots)} missing=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
