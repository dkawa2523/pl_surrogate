# ICP学会用 UNO 半サイズ間隔制約付き最適化（seed 1237）

## 結果

| 表現 | 最適コイル数 | Dmax | 平均Bohm flux | 平均密度 |
|---|---:|---:|---:|---:|
| 寸法UNO | 2 | 8.359% | 5.729e20 | 3.276e17 |
| SDF–UNO | 6 | 6.847% | 5.124e20 | 2.918e17 |

SDFは寸法表現に対して`Dmax`を18.09%低減した。両表現とも各コイル数でSobol 128＋BIPOP-CMA 1,280、合計7,040大域評価を使用した。SDFには不等間隔、高さ傾斜、サイズ傾斜と、`gap >= 0.5 * max(adjacent sizes)`のhard constraintを適用した。

## 収束履歴の読み方

[修正版収束履歴](optimization_convergence_dimension_vs_sdf.png)では、破線より左が7,040回の大域探索、右がL-BFGS closure評価である。

- 寸法：大域探索8.369% → L-BFGS後8.359%
- SDF：大域探索11.763% → L-BFGS後6.847%

したがってSDFの終盤低下はデータ不一致ではなく、L-BFGS polishによる改善である。旧図はL-BFGS最終値を大域探索の最終横位置へ直接接続していたため、過程が不明瞭だった。

## アニメーション

- [寸法UNO GIF](dimension/dimension_optimization_animation.gif)
- [SDF–UNO GIF](union_sdf/union_sdf_optimization_animation.gif)
- [寸法最終フレーム](dimension/dimension_conference_layout.png)
- [SDF最終フレーム](union_sdf/union_sdf_conference_layout.png)

各動画は300 frame、12 fps。最終frameはL-BFGS後の最良候補である。

## 比較静止画

- [最良Bohm profile](best_bohm_profile_dimension_vs_sdf.png)
- [コイル数別最適値](coil_count_optimization_comparison.png)
- [最良コイル配置](best_coil_layout_dimension_vs_sdf.png)
- [修正版収束履歴](optimization_convergence_dimension_vs_sdf.png)

PNGに加えてPDF、SVGも保存した。

## 再現・検証

- [manifest](manifest.json)
- [gap validation](sdf_best_gap_validation.csv)
- [寸法候補](dimension_animation_candidates.csv)
- [SDF候補](union_sdf_animation_candidates.csv)
- source run: `runs/icp_axisymmetric_operator_case_v1/optimization_fair_uno_dimension_vs_sdf_seed1237_halfsize_gap`
- validation: surrogate only; high-fidelity ICP pending
