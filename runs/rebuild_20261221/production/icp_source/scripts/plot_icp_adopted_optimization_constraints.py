"""Create conference artifacts explaining the adopted UNO optimization constraints."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/icp_conference_materials/adopted_optimization"
MANIFEST = OUT / "adopted_manifest.json"
PREFIX = "icp_uno_adopted_optimization_constraints"


def _box(ax, xy, width, height, title, body, color):
    patch = FancyBboxPatch(
        xy, width, height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        facecolor="#FFFFFF", edgecolor=color, linewidth=2.0,
        transform=ax.transAxes,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + 0.025, xy[1] + height - 0.055, title,
            transform=ax.transAxes, fontsize=13, weight="bold", color=color,
            va="top")
    ax.text(xy[0] + 0.025, xy[1] + height - 0.13, body,
            transform=ax.transAxes, fontsize=10.5, color="#344054",
            va="top", linespacing=1.5)


def _draw_dimension(ax):
    ax.set(xlim=(0, 30), ylim=(13, 22), aspect="equal")
    ax.set_facecolor("#F8FAFC")
    for r in (7, 15, 23):
        ax.add_patch(Rectangle((r - 1, 16), 2, 2, fc="#B42318", ec="#101828"))
    ax.plot([7, 23], [15.3, 15.3], color="#B42318", lw=1.5)
    ax.text(15, 14.7, "equal spacing", ha="center", color="#B42318", weight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Dimension: regular geometry", weight="bold", color="#B42318")


def _draw_sdf(ax):
    ax.set(xlim=(0, 30), ylim=(13, 22), aspect="equal")
    ax.set_facecolor("#F8FAFC")
    coils = [(5, 15.2, 2.7), (12, 16.8, 2.0), (23, 19.3, 1.35)]
    for r, z, size in coils:
        ax.add_patch(Rectangle((r-size/2, z-size/2), size, size,
                               fc="#175CD3", ec="#101828"))
    ax.plot([5, 23], [15.2, 19.3], color="#175CD3", lw=1.5, ls="--")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("SDF: unequal spacing + bounded trends", weight="bold",
                 color="#175CD3")


def create_figure(data):
    fig = plt.figure(figsize=(13.333, 7.5), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=(1.12, 0.88))
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax in axes:
        ax.axis("off")

    _box(
        axes[0], (0.03, 0.08), 0.94, 0.82,
        "1  Search domain",
        "Coil count: 2–6\n"
        "Side length: 1.00–1.44492 cm\n"
        "Coils remain ordered and inside\n"
        "the admissible upper region.",
        "#475467",
    )
    _box(
        axes[1], (0.03, 0.08), 0.94, 0.82,
        "2  Geometry feasibility",
        "For every adjacent pair:\n\n"
        r"$g_{\rm edge}\ \geq\ 0.5\,\max(s_i,s_{i+1})$"
        "\n\nNo overlap; minimum clearance\nscales with coil size.",
        "#7F56D9",
    )
    _box(
        axes[2], (0.03, 0.08), 0.94, 0.82,
        "3  Plasma feasibility → objective",
        r"$\overline{n_e}\ \geq\ 1.0\times10^{17}\ {\rm m^{-3}}$"
        "\n\nThen minimize maximum local\nBohm-flux deviation, Dmax,\n"
        "over r = 0–20 cm (10 layers).",
        "#027A48",
    )

    ax_dim = fig.add_subplot(gs[1, 0])
    ax_sdf = fig.add_subplot(gs[1, 1])
    _draw_dimension(ax_dim)
    _draw_sdf(ax_sdf)

    ax_note = fig.add_subplot(gs[1, 2])
    ax_note.axis("off")
    _box(
        ax_note, (0.03, 0.12), 0.94, 0.74,
        "Representation-specific rules",
        "Dimension\n"
        "• equal size / height / spacing\n\n"
        "SDF search used here\n"
        "• unequal radial spacing\n"
        "• straight-line height trend\n"
        "• linear size trend",
        "#175CD3",
    )
    fig.suptitle(
        "Adopted UNO optimization: constraints before ranking",
        fontsize=20, weight="bold",
    )
    fig.text(
        0.5, 0.012,
        "Only density-feasible candidates are ranked by Dmax  |  surrogate result; high-fidelity ICP validation pending",
        ha="center", fontsize=10, color="#667085",
    )
    return fig


def write_notes(data):
    objective = data["objective"]
    text = f"""# ICP-UNO採用版：最適化制約

この文書は`{data["case_id"]}`で候補生成・選別に使用した制約を記録する。

## 1. 探索対象

- コイル数：{min(data["coil_counts"])}～{max(data["coil_counts"])}
- コイル辺長：{data["coil_side_bounds"][0]}～{data["coil_side_bounds"][1]} cm
- コイルは半径方向に順序付けし、許容される上部領域内に配置する。

## 2. コイル間隔

隣接コイル`i, i+1`について、端面間隔を次式で制約する。

`g_edge >= {data["minimum_edge_gap_size_fraction"]} * max(s_i, s_(i+1))`

ここで`g_edge`は隣接する端面間の距離、`s_i`はコイル辺長である。したがってコイルは重ならず、大きなコイルほど広い最小間隔を必要とする。

## 3. 表現別の形状制約

### Dimension

- 全コイルが同一辺長
- 全コイルが同一高さ
- 半径方向は規則配置

### SDF

- 半径方向の間隔は不等間隔を許可
- 高さは一本の直線上に並ぶ一定傾斜
- 辺長はコイル番号に対する一定傾斜

SDF自体はより一般的な形状を符号付き距離場として表現できるが、今回の最適化探索では製造可能性と探索安定性のため上記の形状族に制限した。

## 4. プラズマ成立条件

平均電子密度が`{objective["density_threshold_m-3"]:.1e} m^-3`以上の候補だけを実行可能候補とする。閾値未満の候補はDmaxによる最終順位付けの対象にしない。

## 5. 目的関数

実行可能候補について、ウェハ近傍Bohmフラックスの最大局所偏差`Dmax`を最小化する。

- 半径評価範囲：{objective["radial_range"][0]}～{objective["radial_range"][1]} cm
- 半径ビン数：{objective["radial_bins"]}
- 半径ビニング：`{objective["radial_binning"]}`
- ウェハ近傍層数：{objective["wafer_layers"]}

## 6. 解釈上の注意

これは学習済みUNOサロゲートによる最適化制約であり、高忠実度ICP再解析による最終検証前の条件である。DimensionとSDFでは探索予算が異なるため、同一計算費用比較ではない。

![最適化制約]({PREFIX}.png)
"""
    (OUT / "optimization_constraints.md").write_text(text, encoding="utf-8")


def main():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    fig = create_figure(data)
    outputs = []
    for suffix in ("png", "pdf", "svg"):
        path = OUT / f"{PREFIX}.{suffix}"
        fig.savefig(path, dpi=220 if suffix == "png" else None,
                    bbox_inches="tight", pad_inches=0.08)
        outputs.append(path.relative_to(ROOT).as_posix())
    plt.close(fig)
    write_notes(data)
    metadata = {
        "case_id": data["case_id"],
        "source_manifest": MANIFEST.relative_to(ROOT).as_posix(),
        "figure_role": "adopted_optimization_constraints_explainer",
        "outputs": outputs,
        "notes": (OUT / "optimization_constraints.md").relative_to(ROOT).as_posix(),
        "constraints": {
            "coil_counts": data["coil_counts"],
            "coil_side_bounds_cm": data["coil_side_bounds"],
            "minimum_edge_gap_size_fraction": data["minimum_edge_gap_size_fraction"],
            "density_threshold_m-3": data["objective"]["density_threshold_m-3"],
        },
    }
    (OUT / f"{PREFIX}_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print("\n".join(outputs))


if __name__ == "__main__":
    main()
