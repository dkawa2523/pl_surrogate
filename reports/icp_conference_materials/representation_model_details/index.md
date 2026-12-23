# GEC-ICP 寸法入力 / SDF入力：学習履歴と電子密度空間分布

GEC-CCP学会図と同じ構成で、寸法ベクトルとunion SDFを入力したGEC-ICP U-Netを比較します。
両runはデータ、structure-holdout split、seed、モデル、損失、batch size、70 epochを共通化しており、構造表現だけが異なります。

## 学習履歴

[![寸法 / SDF 学習履歴](dimension_sdf_learning_curves.png)](dimension_sdf_learning_curves.png)

- 寸法: [PNG](dimension_learning_curve.png) / [PDF](dimension_learning_curve.pdf) / [SVG](dimension_learning_curve.svg)
- SDF: [PNG](sdf_learning_curve.png) / [PDF](sdf_learning_curve.pdf) / [SVG](sdf_learning_curve.svg)
- 横並び: [PNG](dimension_sdf_learning_curves.png) / [PDF](dimension_sdf_learning_curves.pdf) / [SVG](dimension_sdf_learning_curves.svg)

## 電子密度：真値 / 予測値 / 符号付き誤差

共通の未学習コイル構造 `case_g035_op02` を表示しています。選択規則は「median of mean plasma physical relative L2 across both representations」です（共通test 35件）。

[![寸法とSDFの電子密度比較](dimension_vs_sdf_ne_comparison.png)](dimension_vs_sdf_ne_comparison.png)

- 寸法: [PNG](dimension_ne_truth_prediction_error.png) / [PDF](dimension_ne_truth_prediction_error.pdf) / [SVG](dimension_ne_truth_prediction_error.svg)
- SDF: [PNG](sdf_ne_truth_prediction_error.png) / [PDF](sdf_ne_truth_prediction_error.pdf) / [SVG](sdf_ne_truth_prediction_error.svg)
- 直接比較: [PNG](dimension_vs_sdf_ne_comparison.png) / [PDF](dimension_vs_sdf_ne_comparison.pdf) / [SVG](dimension_vs_sdf_ne_comparison.svg)

TruthとPredictionは全図で同じ2–98 percentile色域です。Signed errorはplasma内で
`100 × (prediction − truth) / max(|truth|)` とし、GEC-CCP図と同じ ±30% 色域を用いています。

| 構造表現 | 採用epoch | validation loss | test plasma $n_e$ $R^2$ | 表示case rel.RMSE | $|error|$ p99 |
|---|---:|---:|---:|---:|---:|
| Dimension vector | 65 | 0.062879 | 0.990743 | 0.1026 | 11.95% |
| Union SDF | 62 | 0.098267 | 0.975065 | 0.1302 | 14.39% |

## 数値と再生成

- [学習履歴CSV](learning_curves.csv)
- [空間誤差CSV](spatial_metrics.csv)
- [生成metadata](metadata.json)

```powershell
$env:PLASMA_SURROGATE_ENABLE_TORCH='1'
.venv-torch\Scripts\python.exe experiments\conference\scripts\plot_gec_icp_representation_model_details.py
```

生成元: [plot_gec_icp_representation_model_details.py](../../../experiments/conference/scripts/plot_gec_icp_representation_model_details.py)
