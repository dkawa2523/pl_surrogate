"""Collect truth/prediction/error plots from validation-selected operator runs.

This is deliberately CPU-only: the evaluation plots already stored with each
checkpoint are copied into one report without loading CUDA or rerunning models.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.foundation.run_frozen_task import execution_seconds
from experiments.icp_stage4.scripts.run_icp_axisymmetric_operator_case_v1 import (
    MODELS,
    REPRESENTATIONS,
    _best_run,
)

TARGETS = ("ne", "ni", "Te", "phi")


def _selected_plots(config_root: Path, run_root: Path):
    final = json.loads((config_root / "final_manifest.json").read_text(encoding="utf-8"))
    for item in final:
        key = Path("final") / item["representation"] / item["model"] / f"seed_{item['seed']}"
        run, config = run_root / key, config_root / key.with_suffix(".yaml")
        if (item["stage"] != "final" or run.resolve() != Path(item["run"]).resolve()
                or config.resolve() != Path(item["config"]).resolve()):
            raise ValueError(f"Final manifest does not match the requested roots for {key}")
        execution_seconds(run, config=config)

    for representation in REPRESENTATIONS:
        for model in MODELS:
            run = Path(_best_run(final, model, representation)).resolve()
            seed = int(run.name.removeprefix("seed_"))
            split = run / "preprocessing/split/split_structure_holdout_v1.json"
            held_out = set(json.loads(split.read_text(encoding="utf-8"))["test"])
            plots = run / "models" / model / "eval_protocol/structure_holdout/eval/plots"
            for target in TARGETS:
                for rank in ("median", "worst"):
                    prefix = f"spatial_distribution_{rank}_{target}_"
                    matches = sorted(plots.glob(f"{prefix}*.png"))
                    if not matches:
                        raise FileNotFoundError(f"Missing {rank}/{target} plot in {plots}")
                    for source in matches:
                        case_id = source.stem.removeprefix(prefix)
                        if case_id not in held_out:
                            raise ValueError(f"Plot does not belong to the held-out cases: {source}")
                        yield {
                            "representation": representation, "model": model, "seed": seed,
                            "target": target, "rank": rank, "case_id": case_id,
                            "output": f"{representation}/{model}/{target}_{rank}_{case_id}_truth_pred_error.png",
                            "source": str(source),
                        }


def collect(config_root: Path, run_root: Path, out_root: Path) -> None:
    if out_root.exists():
        raise FileExistsError(f"Choose a new report directory: {out_root}")
    records = list(_selected_plots(config_root, run_root))
    out_root.mkdir(parents=True)
    markdown = [
        "# ICP Axisymmetric Operator Case v1 — spatial distributions", "",
        "入力表現とモデル別に検証値で選んだ seed の構造保留テストです。各図は左から真値、予測値、絶対誤差です。",
        "median は物性ごとの分布誤差の中央値に近いケースです。"
        "worst は物性ごとの最大誤差と、全物性を通じて誤差が大きいケースを含みます。", "",
    ]
    for row in records:
        output = out_root / row["output"]
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(row["source"], output)
        label = "{representation} / {model} (seed {seed}) / {target} / {rank} / {case_id}".format(**row)
        markdown += [f"## {label}", "", f"![{label}]({row['output']})", ""]
    with (out_root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out_root / "README.md").write_text("\n".join(markdown), encoding="utf-8")
    print(f"Collected {len(records)} plots in {out_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()
    collect(args.config_root, args.run_root, args.out_root)
