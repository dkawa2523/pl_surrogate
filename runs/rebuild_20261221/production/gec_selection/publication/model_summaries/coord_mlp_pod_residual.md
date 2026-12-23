# coord_mlp_pod_residual: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 413 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_413/n78/coord_mlp_pod_residual`
- extrap validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/coord_mlp_pod_residual`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0322 | 0.0222 | 0.0228 | 0.0077 | 0.0753 |
| `ni` | 13 | 0.0389 | 0.0310 | 0.0272 | 0.0060 | 0.0933 |
| `Te` | 13 | 0.0659 | 0.0309 | 0.0639 | 0.0254 | 0.1124 |
| `phi` | 13 | 0.0271 | 0.0142 | 0.0276 | 0.0105 | 0.0547 |

### ne

[![coord_mlp_pod_residual interp ne median](../publication_by_field/coord_mlp_pod_residual/ne/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.png)](../publication_by_field/coord_mlp_pod_residual/ne/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0077 | [PNG](../publication_by_field/coord_mlp_pod_residual/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0144 | [PNG](../publication_by_field/coord_mlp_pod_residual/ne/interp/p25_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ne/interp/p25_case_td003_pp0_3_gamma_004__steady_ne.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0159 | [PNG](../publication_by_field/coord_mlp_pod_residual/ne/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ne/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0282 | [PNG](../publication_by_field/coord_mlp_pod_residual/ne/interp/p75_case_td016_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ne/interp/p75_case_td016_pp0_1_gamma_007__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0753 | [PNG](../publication_by_field/coord_mlp_pod_residual/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.pdf) |

### ni

[![coord_mlp_pod_residual interp ni median](../publication_by_field/coord_mlp_pod_residual/ni/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.png)](../publication_by_field/coord_mlp_pod_residual/ni/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0060 | [PNG](../publication_by_field/coord_mlp_pod_residual/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0272 | [PNG](../publication_by_field/coord_mlp_pod_residual/ni/interp/p25_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ni/interp/p25_case_td003_pp0_3_gamma_004__steady_ni.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0142 | [PNG](../publication_by_field/coord_mlp_pod_residual/ni/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ni/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0383 | [PNG](../publication_by_field/coord_mlp_pod_residual/ni/interp/p75_case_td016_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ni/interp/p75_case_td016_pp0_1_gamma_007__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0933 | [PNG](../publication_by_field/coord_mlp_pod_residual/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.pdf) |

### Te

[![coord_mlp_pod_residual interp Te median](../publication_by_field/coord_mlp_pod_residual/Te/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.png)](../publication_by_field/coord_mlp_pod_residual/Te/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0280 | [PNG](../publication_by_field/coord_mlp_pod_residual/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0398 | [PNG](../publication_by_field/coord_mlp_pod_residual/Te/interp/p25_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/Te/interp/p25_case_td003_pp0_3_gamma_004__steady_Te.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0763 | [PNG](../publication_by_field/coord_mlp_pod_residual/Te/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/Te/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0960 | [PNG](../publication_by_field/coord_mlp_pod_residual/Te/interp/p75_case_td016_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/Te/interp/p75_case_td016_pp0_1_gamma_007__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.1002 | [PNG](../publication_by_field/coord_mlp_pod_residual/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.pdf) |

### phi

[![coord_mlp_pod_residual interp phi median](../publication_by_field/coord_mlp_pod_residual/phi/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.png)](../publication_by_field/coord_mlp_pod_residual/phi/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0176 | [PNG](../publication_by_field/coord_mlp_pod_residual/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0109 | [PNG](../publication_by_field/coord_mlp_pod_residual/phi/interp/p25_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/phi/interp/p25_case_td003_pp0_3_gamma_004__steady_phi.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0452 | [PNG](../publication_by_field/coord_mlp_pod_residual/phi/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/phi/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0276 | [PNG](../publication_by_field/coord_mlp_pod_residual/phi/interp/p75_case_td016_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/phi/interp/p75_case_td016_pp0_1_gamma_007__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0547 | [PNG](../publication_by_field/coord_mlp_pod_residual/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.7074 | 0.0156 | 0.7138 | 0.6634 | 0.7253 |
| `ni` | 24 | 0.6999 | 0.0153 | 0.7056 | 0.6558 | 0.7186 |
| `Te` | 24 | 0.6968 | 0.0342 | 0.6912 | 0.6414 | 0.7396 |
| `phi` | 24 | 0.5790 | 0.0213 | 0.5797 | 0.5359 | 0.6104 |

### ne

[![coord_mlp_pod_residual extrap ne median](../publication_by_field/coord_mlp_pod_residual/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png)](../publication_by_field/coord_mlp_pod_residual/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6842 | [PNG](../publication_by_field/coord_mlp_pod_residual/ne/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ne/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ne.pdf) |
| p25 | `case_td016_pp0_5_gamma_004__steady` | 0.7040 | [PNG](../publication_by_field/coord_mlp_pod_residual/ne/extrap/p25_case_td016_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ne/extrap/p25_case_td016_pp0_5_gamma_004__steady_ne.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.7140 | [PNG](../publication_by_field/coord_mlp_pod_residual/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.7160 | [PNG](../publication_by_field/coord_mlp_pod_residual/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ne.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.7172 | [PNG](../publication_by_field/coord_mlp_pod_residual/ne/extrap/worst_case_td016_pa200_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ne/extrap/worst_case_td016_pa200_pp0_5_gamma_007__steady_ne.pdf) |

### ni

[![coord_mlp_pod_residual extrap ni median](../publication_by_field/coord_mlp_pod_residual/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png)](../publication_by_field/coord_mlp_pod_residual/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6830 | [PNG](../publication_by_field/coord_mlp_pod_residual/ni/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ni/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ni.pdf) |
| p25 | `case_td016_pp0_5_gamma_004__steady` | 0.6948 | [PNG](../publication_by_field/coord_mlp_pod_residual/ni/extrap/p25_case_td016_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ni/extrap/p25_case_td016_pp0_5_gamma_004__steady_ni.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.7032 | [PNG](../publication_by_field/coord_mlp_pod_residual/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.7133 | [PNG](../publication_by_field/coord_mlp_pod_residual/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ni.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.7094 | [PNG](../publication_by_field/coord_mlp_pod_residual/ni/extrap/worst_case_td016_pa200_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/ni/extrap/worst_case_td016_pa200_pp0_5_gamma_007__steady_ni.pdf) |

### Te

[![coord_mlp_pod_residual extrap Te median](../publication_by_field/coord_mlp_pod_residual/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png)](../publication_by_field/coord_mlp_pod_residual/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6427 | [PNG](../publication_by_field/coord_mlp_pod_residual/Te/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/Te/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_Te.pdf) |
| p25 | `case_td016_pp0_5_gamma_004__steady` | 0.6932 | [PNG](../publication_by_field/coord_mlp_pod_residual/Te/extrap/p25_case_td016_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/Te/extrap/p25_case_td016_pp0_5_gamma_004__steady_Te.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.6878 | [PNG](../publication_by_field/coord_mlp_pod_residual/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.7315 | [PNG](../publication_by_field/coord_mlp_pod_residual/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_Te.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.7384 | [PNG](../publication_by_field/coord_mlp_pod_residual/Te/extrap/worst_case_td016_pa200_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/Te/extrap/worst_case_td016_pa200_pp0_5_gamma_007__steady_Te.pdf) |

### phi

[![coord_mlp_pod_residual extrap phi median](../publication_by_field/coord_mlp_pod_residual/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png)](../publication_by_field/coord_mlp_pod_residual/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.5359 | [PNG](../publication_by_field/coord_mlp_pod_residual/phi/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/phi/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_phi.pdf) |
| p25 | `case_td016_pp0_5_gamma_004__steady` | 0.5740 | [PNG](../publication_by_field/coord_mlp_pod_residual/phi/extrap/p25_case_td016_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/phi/extrap/p25_case_td016_pp0_5_gamma_004__steady_phi.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.5830 | [PNG](../publication_by_field/coord_mlp_pod_residual/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.5923 | [PNG](../publication_by_field/coord_mlp_pod_residual/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_phi.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_007__steady` | 0.6022 | [PNG](../publication_by_field/coord_mlp_pod_residual/phi/extrap/worst_case_td016_pa200_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_pod_residual/phi/extrap/worst_case_td016_pa200_pp0_5_gamma_007__steady_phi.pdf) |

