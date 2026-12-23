# geom_deeponet_pod: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/geom_deeponet_pod`
- extrap validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/geom_deeponet_pod`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.1045 | 0.0920 | 0.0510 | 0.0209 | 0.2631 |
| `ni` | 13 | 0.1087 | 0.0904 | 0.0551 | 0.0269 | 0.2709 |
| `Te` | 13 | 0.1017 | 0.0458 | 0.0893 | 0.0366 | 0.2267 |
| `phi` | 13 | 0.0564 | 0.0244 | 0.0585 | 0.0108 | 0.0981 |

### ne

[![geom_deeponet_pod interp ne median](../publication_by_field/geom_deeponet_pod/ne/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.png)](../publication_by_field/geom_deeponet_pod/ne/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0209 | [PNG](../publication_by_field/geom_deeponet_pod/ne/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_pod/ne/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p25 | `case_td003_pp0_5_gamma_007__steady` | 0.0299 | [PNG](../publication_by_field/geom_deeponet_pod/ne/interp/p25_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_pod/ne/interp/p25_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0450 | [PNG](../publication_by_field/geom_deeponet_pod/ne/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_pod/ne/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p75 | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.1374 | [PNG](../publication_by_field/geom_deeponet_pod/ne/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_pod/ne/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.2629 | [PNG](../publication_by_field/geom_deeponet_pod/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_pod/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.pdf) |

### ni

[![geom_deeponet_pod interp ni median](../publication_by_field/geom_deeponet_pod/ni/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.png)](../publication_by_field/geom_deeponet_pod/ni/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0280 | [PNG](../publication_by_field/geom_deeponet_pod/ni/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_pod/ni/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p25 | `case_td003_pp0_5_gamma_007__steady` | 0.0398 | [PNG](../publication_by_field/geom_deeponet_pod/ni/interp/p25_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_pod/ni/interp/p25_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0471 | [PNG](../publication_by_field/geom_deeponet_pod/ni/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_pod/ni/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p75 | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.1616 | [PNG](../publication_by_field/geom_deeponet_pod/ni/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_pod/ni/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.2709 | [PNG](../publication_by_field/geom_deeponet_pod/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_pod/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.pdf) |

### Te

[![geom_deeponet_pod interp Te median](../publication_by_field/geom_deeponet_pod/Te/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.png)](../publication_by_field/geom_deeponet_pod/Te/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0366 | [PNG](../publication_by_field/geom_deeponet_pod/Te/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_pod/Te/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p25 | `case_td003_pp0_5_gamma_007__steady` | 0.0827 | [PNG](../publication_by_field/geom_deeponet_pod/Te/interp/p25_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_pod/Te/interp/p25_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.1063 | [PNG](../publication_by_field/geom_deeponet_pod/Te/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_pod/Te/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p75 | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0864 | [PNG](../publication_by_field/geom_deeponet_pod/Te/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_pod/Te/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.2267 | [PNG](../publication_by_field/geom_deeponet_pod/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_pod/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.pdf) |

### phi

[![geom_deeponet_pod interp phi median](../publication_by_field/geom_deeponet_pod/phi/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.png)](../publication_by_field/geom_deeponet_pod/phi/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0108 | [PNG](../publication_by_field/geom_deeponet_pod/phi/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_pod/phi/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p25 | `case_td003_pp0_5_gamma_007__steady` | 0.0585 | [PNG](../publication_by_field/geom_deeponet_pod/phi/interp/p25_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_pod/phi/interp/p25_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0692 | [PNG](../publication_by_field/geom_deeponet_pod/phi/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_pod/phi/interp/median_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p75 | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0281 | [PNG](../publication_by_field/geom_deeponet_pod/phi/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_pod/phi/interp/p75_case_td030_pa050_pp0_1_gamma_007__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0981 | [PNG](../publication_by_field/geom_deeponet_pod/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_pod/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.7109 | 0.0139 | 0.7155 | 0.6828 | 0.7241 |
| `ni` | 24 | 0.7133 | 0.0137 | 0.7178 | 0.6833 | 0.7276 |
| `Te` | 24 | 0.7129 | 0.0366 | 0.7133 | 0.6557 | 0.7604 |
| `phi` | 24 | 0.5938 | 0.0258 | 0.5982 | 0.5439 | 0.6275 |

### ne

[![geom_deeponet_pod extrap ne median](../publication_by_field/geom_deeponet_pod/ne/extrap/median_case_td016_precomputed_saved_0000__steady_ne.png)](../publication_by_field/geom_deeponet_pod/ne/extrap/median_case_td016_precomputed_saved_0000__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6956 | [PNG](../publication_by_field/geom_deeponet_pod/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_pod/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7227 | [PNG](../publication_by_field/geom_deeponet_pod/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_pod/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.pdf) |
| median | `case_td016_precomputed_saved_0000__steady` | 0.7241 | [PNG](../publication_by_field/geom_deeponet_pod/ne/extrap/median_case_td016_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_pod/ne/extrap/median_case_td016_precomputed_saved_0000__steady_ne.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.7116 | [PNG](../publication_by_field/geom_deeponet_pod/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_pod/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.7146 | [PNG](../publication_by_field/geom_deeponet_pod/ne/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/geom_deeponet_pod/ne/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![geom_deeponet_pod extrap ni median](../publication_by_field/geom_deeponet_pod/ni/extrap/median_case_td016_precomputed_saved_0000__steady_ni.png)](../publication_by_field/geom_deeponet_pod/ni/extrap/median_case_td016_precomputed_saved_0000__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6962 | [PNG](../publication_by_field/geom_deeponet_pod/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_pod/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7237 | [PNG](../publication_by_field/geom_deeponet_pod/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_pod/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.pdf) |
| median | `case_td016_precomputed_saved_0000__steady` | 0.7236 | [PNG](../publication_by_field/geom_deeponet_pod/ni/extrap/median_case_td016_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_pod/ni/extrap/median_case_td016_precomputed_saved_0000__steady_ni.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.7156 | [PNG](../publication_by_field/geom_deeponet_pod/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_pod/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.7175 | [PNG](../publication_by_field/geom_deeponet_pod/ni/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/geom_deeponet_pod/ni/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![geom_deeponet_pod extrap Te median](../publication_by_field/geom_deeponet_pod/Te/extrap/median_case_td016_precomputed_saved_0000__steady_Te.png)](../publication_by_field/geom_deeponet_pod/Te/extrap/median_case_td016_precomputed_saved_0000__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6557 | [PNG](../publication_by_field/geom_deeponet_pod/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_pod/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7071 | [PNG](../publication_by_field/geom_deeponet_pod/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_pod/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.pdf) |
| median | `case_td016_precomputed_saved_0000__steady` | 0.7177 | [PNG](../publication_by_field/geom_deeponet_pod/Te/extrap/median_case_td016_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_pod/Te/extrap/median_case_td016_precomputed_saved_0000__steady_Te.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.7476 | [PNG](../publication_by_field/geom_deeponet_pod/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_pod/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.7604 | [PNG](../publication_by_field/geom_deeponet_pod/Te/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/geom_deeponet_pod/Te/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![geom_deeponet_pod extrap phi median](../publication_by_field/geom_deeponet_pod/phi/extrap/median_case_td016_precomputed_saved_0000__steady_phi.png)](../publication_by_field/geom_deeponet_pod/phi/extrap/median_case_td016_precomputed_saved_0000__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.5439 | [PNG](../publication_by_field/geom_deeponet_pod/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_pod/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.5737 | [PNG](../publication_by_field/geom_deeponet_pod/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_pod/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.pdf) |
| median | `case_td016_precomputed_saved_0000__steady` | 0.5984 | [PNG](../publication_by_field/geom_deeponet_pod/phi/extrap/median_case_td016_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_pod/phi/extrap/median_case_td016_precomputed_saved_0000__steady_phi.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.5981 | [PNG](../publication_by_field/geom_deeponet_pod/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_pod/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.6240 | [PNG](../publication_by_field/geom_deeponet_pod/phi/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/geom_deeponet_pod/phi/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_phi.pdf) |

