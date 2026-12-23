# ICP Axisymmetric Dimension--SDF Bohm Optimization Model Case v1

正式モデルケースの寸法入力モデルとSDF入力モデルについて、学習履歴と電子密度の空間再現性を同じ形式で示します。
比較元の仕様は [モデルケース文書](../../../../docs/icp_axisymmetric_dimension_sdf_bohm_model_case.md) です。

両runは359ケース、structure-holdout split、seed 411、response-scale U-Net、Loss、batch size 16、
120 epochを共通化しています。SDF側の構造入力はunion SDF単独ではなく、`part_sdf_union + part_source_mean` です。

## 本番用の主要図

| 順序 | 内容 | PNG | PDF | SVG |
|---:|---|---|---|---|
| 1 | 寸法 / SDFの学習・validation loss | [PNG](dimension_sdf_learning_curves.png) | [PDF](dimension_sdf_learning_curves.pdf) | [SVG](dimension_sdf_learning_curves.svg) |
| 2 | 共通holdoutケースの電子密度Truth / Prediction / Signed error | [PNG](dimension_vs_sdf_ne_comparison.png) | [PDF](dimension_vs_sdf_ne_comparison.pdf) | [SVG](dimension_vs_sdf_ne_comparison.svg) |

### 学習履歴

[![寸法 / SDF 学習履歴](dimension_sdf_learning_curves.png)](dimension_sdf_learning_curves.png)

- 寸法: [PNG](dimension_learning_curve.png) / [PDF](dimension_learning_curve.pdf) / [SVG](dimension_learning_curve.svg)
- SDF: [PNG](sdf_learning_curve.png) / [PDF](sdf_learning_curve.pdf) / [SVG](sdf_learning_curve.svg)

### 電子密度の真値・予測値・誤差

共通test 36件から、両表現で電子密度誤差が中央値付近となる6-coilケース `case_g039_op04` を表示します。
選択規則: `joint-typical conference case: both representation-specific electron-density relative-L2 ranks are near the test median; six active coils`。表現ごとの誤差rankは `{'dimension': 21, 'sdf': 19}` です。

[![寸法 / SDF 電子密度比較](dimension_vs_sdf_ne_comparison.png)](dimension_vs_sdf_ne_comparison.png)

- 寸法: [PNG](dimension_ne_truth_prediction_error.png) / [PDF](dimension_ne_truth_prediction_error.pdf) / [SVG](dimension_ne_truth_prediction_error.svg)
- SDF: [PNG](sdf_ne_truth_prediction_error.png) / [PDF](sdf_ne_truth_prediction_error.pdf) / [SVG](sdf_ne_truth_prediction_error.svg)

TruthとPredictionは両表現で共通の2--98 percentile色域です。Signed errorはpointwise相対誤差ではなく、
plasma内truth peakで正規化した `100 * (prediction - truth) / max(abs(truth[plasma]))` で、色域は共通の±30%です。

| 構造表現 | 選択epoch（0始まり） | validation loss | test plasma $n_e$ $R^2$ | 表示case rel.RMSE | $|error|$ p99 |
|---|---:|---:|---:|---:|---:|
| Dimension vector | 90 | 0.049047 | 0.985846 | 0.1063 | 10.34% |
| SDF (union + mean source) | 105 | 0.063672 | 0.971321 | 0.1558 | 15.70% |

## 解釈上の注意

- この図は学習済みサロゲートの収束と共通未学習構造での空間再現性を示すものです。
- このモデルケースでは、電子密度のtest精度は寸法モデルの方が高く、SDFが全物理量で優れるとは結論しません。
- SDF最適化候補は不等間隔・高さ傾斜・サイズ傾斜を含みますが、それらの独立変動は教師構造に含まれていません。
- Bohm最適化値はサロゲート予測であり、最適候補の高忠実度ICP再解析は未完了です。

## 対応するBohm最適化結果

- [寸法モデル最適化](../../../../runs/icp_stage4_axisymmetric_dimension_r0_20_multiseed_v2/index.md)
- [SDFモデル最適化](../../../../runs/icp_stage4_axisymmetric_flexible_size_sdf_count_scaled_multiseed_v1/index.md)
- [寸法 / SDF比較](../../../../runs/icp_stage4_axisymmetric_dimension_vs_sdf_r0_20_v2/index.md)

## 数値・再生成

- [学習履歴CSV](learning_curves.csv)
- [空間誤差CSV](spatial_metrics.csv)
- [生成metadata](metadata.json)

```powershell
$env:PLASMA_SURROGATE_ENABLE_TORCH='1'
.venv-torch\Scripts\python.exe experiments\conference\scripts\plot_icp_axisymmetric_dimension_sdf_bohm_model_case_v1.py
```

生成にはGit管理外の学習済みrun/checkpointが必要です。

生成元: [plot_icp_axisymmetric_dimension_sdf_bohm_model_case_v1.py](../../../../experiments/conference/scripts/plot_icp_axisymmetric_dimension_sdf_bohm_model_case_v1.py)

[モデルケース本番資料へ戻る](../index.md)
