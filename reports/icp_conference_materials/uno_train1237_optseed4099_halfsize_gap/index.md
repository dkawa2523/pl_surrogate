# ICP学会用 UNO 最適化（training seed 1237 / optimizer seed 4099）

## 結果

| 表現 | 最適コイル数 | Dmax | 平均Bohm flux | 平均密度 |
|---|---:|---:|---:|---:|
| 寸法UNO | 3 | 8.199% | 6.127e20 | 3.494e17 |
| SDF–UNO | 6 | 6.409% | 5.082e20 | 2.898e17 |

SDFは寸法表現に対して`Dmax`を21.83%低減した。SDFの平均fluxは寸法の82.93%、平均密度は82.96%である。

## 比較条件

- training checkpoint seed: 1237
- optimizer seed: 4099
- coil counts: 2--6
- global trials: 7,040 / representation
- per coil count: Sobol 128 + BIPOP-CMA 1,280
- L-BFGS: 各コイル数上位6候補
- objective: `r=0--20`、200 uniform-radius bins、10 wafer layers
- density threshold: `1e17 m^-3`
- clearance: `gap >= 0.5 * max(adjacent coil sizes)`
- dimension: 等間隔、同一高さ、同一サイズ
- SDF: 不等間隔、高さ傾斜、サイズ傾斜

## 収束履歴

[収束履歴](optimization_convergence_dimension_vs_sdf.png)の破線より左が7,040回の大域探索、右がL-BFGS closure評価である。

- 寸法：polish対象候補8.584% → L-BFGS後8.199%
- SDF：polish対象候補16.285% → L-BFGS後6.409%

SDFの終盤低下はL-BFGSによる局所polishであり、大域探索と同じ横位置には重ねていない。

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
- [収束履歴](optimization_convergence_dimension_vs_sdf.png)

PNGに加えてPDF、SVGも保存した。

## SDF最良配置の特徴

- 6 coils
- spacing standard deviation: 2.7621
- height span: 0.2474
- size span: 0.0194
- 内側2コイル、外側4コイルの二群配置
- 外側ほど高く、わずかに小さくなる
- 全隣接区間で半サイズ間隔制約に適合
- boundary active: `rrce` lower、`zzc` upper、`pp0` upper、minimum coil size lower

## 再現・検証

- [manifest](manifest.json)
- [gap validation](sdf_best_gap_validation.csv)
- [寸法候補](dimension_animation_candidates.csv)
- [SDF候補](union_sdf_animation_candidates.csv)
- source run: `runs/icp_axisymmetric_operator_case_v1/optimization_fair_uno_train1237_optseed4099_halfsize_gap`
- validation: surrogate only; high-fidelity ICP pending
