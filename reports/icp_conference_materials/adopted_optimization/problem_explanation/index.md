# 最適化問題・指標説明用図

`ICP-UNO-Bohm-Conference-Adopted-v1`の説明スライド用素材です。

| 推奨順 | 図 | スライドで説明する内容 |
|---:|---|---|
| 1 | [最適化フロー](optimization_problem_flow.png) | 設計変数からUNO、Bohm flux、目的関数までの全体像 |
| 2 | [最適化対象](optimization_design_variables.png) | DimensionとSDFで探索できるコイル構造の違い |
| 3 | [評価領域](objective_evaluation_region.png) | `r=0–20`、200 bins、wafer-near 10 layers |
| 4 | [Dmaxの定義](bohm_dmax_objective_definition.png) | 面積加重平均0%と最大局所偏差、採用結果 |
| 5 | [制約条件](optimization_constraints.png) | コイル一辺、隣接gap、平均密度下限 |
| 6 | [採用条件まとめ](adopted_case_scorecard.png) | 探索空間、目的、制約、Dimension/SDF結果 |

各図はPNG / PDF / SVGで保存しています。PNGはスライド、PDFは配布・印刷、
SVGは編集用です。

## 数式

\[
\Gamma_B(r)=n_i(r)\sqrt{\frac{eT_e(r)}{m_{Ar^+}}},
\qquad
D_{\max}=\max_r\left|\frac{\Gamma_B(r)}
{\overline{\Gamma}_{B,A}}-1\right|.
\]

`\overline{\Gamma}_{B,A}`はウェハ半径方向の面積加重平均です。グラフではこの平均を
0%として表示し、表・図中の`Dmax [%]`は上式を100倍した値です。

## 再生成

```powershell
.\.venv-torch\Scripts\python.exe scripts\plot_icp_adopted_optimization_explainers.py
```

- [metadata](metadata.json)
- [generator](../../../../scripts/plot_icp_adopted_optimization_explainers.py)
