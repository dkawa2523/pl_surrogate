# ICP学会発表用グラフ

ICPコイル構造サロゲートと構造最適化に関する発表用図をまとめています。

> **正式採用資料は [ICP学会正式採用資料](ADOPTED_MATERIALS.md) から参照してください。**

| テーマ | 内容 | 入口 |
|---|---|---|
| **学会採用版UNO学習結果** | training seed 1237、Dimension / SDF学習曲線、電子密度の真値・予測・誤差、説明文・数値・再現情報 | **[UNO学習結果の正式入口](uno_representation_model_details/index.md)** |
| **学会採用版Dimension / SDF精度比較** | 4物性平均RMSEのシンプルな主図、NN / NO補助図、説明文・数値・注意事項 | **[正式採用ガイド](model_family_rmse/ADOPTION_GUIDE.md)** |
| **学会採用版最適化** | UNO、seed 8191、コイル一辺1.0以上、SDF 8倍探索、採用図・動画・数値・再現情報 | **[採用版の正式入口](adopted_optimization/index.md)** |
| **学会採用版SDF説明** | SDFの定義、Dimensionとの表現範囲、部品別SDF、実入力、最適化制約 | **[SDF説明資料の正式入口](adopted_optimization/sdf_explanation/index.md)** |
| Axisymmetric Dimension–SDF Bohm Optimization Model Case v1 | 正式マルチシードbest-known結果、同一予算の公平比較、学習履歴、電子密度空間分布、SDF図 | [モデルケース本番用資料](axisymmetric_dimension_sdf_bohm_optimization_model_case_v1/index.md) |
| 過去のU-Net Dimension / SDF学習結果 | UNO版レイアウトの参照元。学習履歴、電子密度Truth・Prediction・Signed error | [旧U-Net構造表現比較](representation_model_details/index.md) |
| FFNOコイル構造最適化 | コイル配置、最適化履歴、密度場、ROI比較 | [FFNO構造最適化グラフ](ffno_structure_optimization/index.md) |

スライドにはPNG、原稿・印刷にはPDF、編集にはSVGを使用できます。

## 再生成

```powershell
$env:PLASMA_SURROGATE_ENABLE_TORCH='1'
$env:PYTHONPATH='src'
.\.venv-torch\Scripts\python.exe scripts\build_icp_axisymmetric_bohm_formal_multiseed_conference_v1.py
.\.venv-torch\Scripts\python.exe scripts\build_icp_axisymmetric_bohm_conference_v1.py
.\.venv-torch\Scripts\python.exe experiments\conference\scripts\plot_gec_icp_representation_model_details.py
.\.venv-torch\Scripts\python.exe experiments\conference\scripts\plot_icp_ffno_structure_optimization.py
```

- [正式マルチシード最適化generator](../../scripts/build_icp_axisymmetric_bohm_formal_multiseed_conference_v1.py)
- [同一予算比較generator](../../scripts/build_icp_axisymmetric_bohm_conference_v1.py)
- [構造表現比較generator](../../experiments/conference/scripts/plot_gec_icp_representation_model_details.py)
- [FFNO図generator](../../experiments/conference/scripts/plot_icp_ffno_structure_optimization.py)
