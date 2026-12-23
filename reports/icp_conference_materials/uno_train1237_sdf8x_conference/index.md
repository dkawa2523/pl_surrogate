# UNO SDF 8x conference package

Training checkpoint seed 1237、optimizer seeds 2027 / 4099 / 8191について、
固定したDimension 1x探索とFlexible SDF 8x探索を比較する学会用成果物です。

## 3-seed統合図

- [seed別最良均一性](../uno_train1237_sdf8x_comparison/sdf8x_vs_dimension_best_uniformity_by_seed.png)
- [コイル数別最良均一性](../uno_train1237_sdf8x_comparison/sdf8x_vs_dimension_coil_count.png)
- [探索収束](../uno_train1237_sdf8x_comparison/sdf8x_vs_dimension_convergence.png)
- [許容均一性に対する良条件yield](../uno_train1237_sdf8x_comparison/sdf8x_vs_dimension_tolerance_yield.png)
- [5%・10%以内のglobal-search成功率](../uno_train1237_sdf8x_comparison/sdf8x_vs_dimension_global_success_rates.png)
- [数値集約CSV](../uno_train1237_sdf8x_comparison/sdf8x_vs_dimension_summary.csv)

すべての統合図はPNGに加えてPDFとSVGを保存しています。

## seed別成果物

- [seed 4099・4–6コイル限定の学会用一式](seed4099_coils4to6/index.md)
- [seed 8191・全履歴2–6コイル／最終採用5コイル](seed8191_best5_allhistory/index.md)
- [seed 8191・コイル一辺の最小値1.0制約](seed8191_size_min1/index.md)

| optimizer seed | Dimension animation | SDF 8x animation | 2D空間分布比較 | 最良Bohm profile | コイル配置 | 収束 |
|---:|---|---|---|---|---|---|
| 2027 | [GIF](seed2027/dimension/dimension_optimization_animation.gif) | [GIF](seed2027/union_sdf/union_sdf_optimization_animation.gif) | [PNG](seed2027/best_2d_fields_dimension_vs_sdf.png) | [PNG](seed2027/best_bohm_profile_dimension_vs_sdf.png) | [PNG](seed2027/best_coil_layout_dimension_vs_sdf.png) | [PNG](seed2027/optimization_convergence_dimension_vs_sdf.png) |
| 4099 | [GIF](seed4099/dimension/dimension_optimization_animation.gif) | [GIF](seed4099/union_sdf/union_sdf_optimization_animation.gif) | [PNG](seed4099/best_2d_fields_dimension_vs_sdf.png) | [PNG](seed4099/best_bohm_profile_dimension_vs_sdf.png) | [PNG](seed4099/best_coil_layout_dimension_vs_sdf.png) | [PNG](seed4099/optimization_convergence_dimension_vs_sdf.png) |
| 8191 | [GIF](seed8191/dimension/dimension_optimization_animation.gif) | [GIF](seed8191/union_sdf/union_sdf_optimization_animation.gif) | [PNG](seed8191/best_2d_fields_dimension_vs_sdf.png) | [PNG](seed8191/best_bohm_profile_dimension_vs_sdf.png) | [PNG](seed8191/best_coil_layout_dimension_vs_sdf.png) | [PNG](seed8191/optimization_convergence_dimension_vs_sdf.png) |

各seedフォルダには以下も保存しています。

- 電子密度・電子温度のwafer-near profile
- `ne`, `ni`, `Te`, `phi`, Bohm fluxの2D分布とSDF－Dimension差分
- コイル数別最適値
- 300-frame / 12-fpsの探索アニメーション
- PNG / PDF / SVG、再描画用CSV / NPZ、manifest

## 比較条件

- Dimension: 7,040 global trials / seed
- Flexible SDF 8x: 56,320 global trials / seed
- coil count: 2–6
- objective: `r=0–20`, 200 uniform-radius bins, 10 wafer layers
- density constraint: mean density `>= 1e17 m^-3`
- adjacent-coil clearance: `gap >= 0.5 × max(adjacent coil sizes)`
- evaluation: surrogate prediction; high-fidelity ICP validation is pending

探索予算が異なるため、統合図は「同一計算費用でのモデル比較」ではなく、
柔軟なSDF表現へ十分な探索予算を与えたときの到達性能と良条件yieldを示します。
