# cno_operator_unet: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/cno_operator_unet`
- extrap validation winner, seed 412 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_412/n78/cno_operator_unet`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0261 | 0.0097 | 0.0259 | 0.0147 | 0.0415 |
| `ni` | 13 | 0.0247 | 0.0091 | 0.0245 | 0.0130 | 0.0377 |
| `Te` | 13 | 0.0258 | 0.0058 | 0.0241 | 0.0178 | 0.0387 |
| `phi` | 13 | 0.0135 | 0.0022 | 0.0137 | 0.0105 | 0.0174 |

### ne

[![cno_operator_unet interp ne median](../publication_by_field/cno_operator_unet/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png)](../publication_by_field/cno_operator_unet/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0147 | [PNG](../publication_by_field/cno_operator_unet/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/cno_operator_unet/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0181 | [PNG](../publication_by_field/cno_operator_unet/ne/interp/p25_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/cno_operator_unet/ne/interp/p25_case_td003_pp0_3_gamma_004__steady_ne.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0177 | [PNG](../publication_by_field/cno_operator_unet/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/cno_operator_unet/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p75 | `case_td030_pp0_1_gamma_004__steady` | 0.0325 | [PNG](../publication_by_field/cno_operator_unet/ne/interp/p75_case_td030_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/cno_operator_unet/ne/interp/p75_case_td030_pp0_1_gamma_004__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0360 | [PNG](../publication_by_field/cno_operator_unet/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/cno_operator_unet/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.pdf) |

### ni

[![cno_operator_unet interp ni median](../publication_by_field/cno_operator_unet/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png)](../publication_by_field/cno_operator_unet/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0130 | [PNG](../publication_by_field/cno_operator_unet/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/cno_operator_unet/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0168 | [PNG](../publication_by_field/cno_operator_unet/ni/interp/p25_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/cno_operator_unet/ni/interp/p25_case_td003_pp0_3_gamma_004__steady_ni.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0168 | [PNG](../publication_by_field/cno_operator_unet/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/cno_operator_unet/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p75 | `case_td030_pp0_1_gamma_004__steady` | 0.0349 | [PNG](../publication_by_field/cno_operator_unet/ni/interp/p75_case_td030_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/cno_operator_unet/ni/interp/p75_case_td030_pp0_1_gamma_004__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0343 | [PNG](../publication_by_field/cno_operator_unet/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/cno_operator_unet/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.pdf) |

### Te

[![cno_operator_unet interp Te median](../publication_by_field/cno_operator_unet/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png)](../publication_by_field/cno_operator_unet/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0178 | [PNG](../publication_by_field/cno_operator_unet/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/cno_operator_unet/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0249 | [PNG](../publication_by_field/cno_operator_unet/Te/interp/p25_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/cno_operator_unet/Te/interp/p25_case_td003_pp0_3_gamma_004__steady_Te.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0387 | [PNG](../publication_by_field/cno_operator_unet/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/cno_operator_unet/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p75 | `case_td030_pp0_1_gamma_004__steady` | 0.0297 | [PNG](../publication_by_field/cno_operator_unet/Te/interp/p75_case_td030_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/cno_operator_unet/Te/interp/p75_case_td030_pp0_1_gamma_004__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0347 | [PNG](../publication_by_field/cno_operator_unet/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/cno_operator_unet/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.pdf) |

### phi

[![cno_operator_unet interp phi median](../publication_by_field/cno_operator_unet/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png)](../publication_by_field/cno_operator_unet/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0105 | [PNG](../publication_by_field/cno_operator_unet/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/cno_operator_unet/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| p25 | `case_td003_pp0_3_gamma_004__steady` | 0.0113 | [PNG](../publication_by_field/cno_operator_unet/phi/interp/p25_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/cno_operator_unet/phi/interp/p25_case_td003_pp0_3_gamma_004__steady_phi.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0150 | [PNG](../publication_by_field/cno_operator_unet/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/cno_operator_unet/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p75 | `case_td030_pp0_1_gamma_004__steady` | 0.0138 | [PNG](../publication_by_field/cno_operator_unet/phi/interp/p75_case_td030_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/cno_operator_unet/phi/interp/p75_case_td030_pp0_1_gamma_004__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0164 | [PNG](../publication_by_field/cno_operator_unet/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/cno_operator_unet/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.7156 | 0.0254 | 0.7226 | 0.6600 | 0.7471 |
| `ni` | 24 | 0.7120 | 0.0259 | 0.7200 | 0.6564 | 0.7447 |
| `Te` | 24 | 0.7107 | 0.0398 | 0.7065 | 0.6466 | 0.7649 |
| `phi` | 24 | 0.6080 | 0.0298 | 0.6083 | 0.5520 | 0.6591 |

### ne

[![cno_operator_unet extrap ne median](../publication_by_field/cno_operator_unet/ne/extrap/median_case_td003_pp0_5_gamma_007__steady_ne.png)](../publication_by_field/cno_operator_unet/ne/extrap/median_case_td003_pp0_5_gamma_007__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.6606 | [PNG](../publication_by_field/cno_operator_unet/ne/extrap/best_case_td030_pa050_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/cno_operator_unet/ne/extrap/best_case_td030_pa050_pp0_5_gamma_004__steady_ne.pdf) |
| p25 | `case_td030_pp0_5_gamma_004__steady` | 0.7031 | [PNG](../publication_by_field/cno_operator_unet/ne/extrap/p25_case_td030_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/cno_operator_unet/ne/extrap/p25_case_td030_pp0_5_gamma_004__steady_ne.pdf) |
| median | `case_td003_pp0_5_gamma_007__steady` | 0.7349 | [PNG](../publication_by_field/cno_operator_unet/ne/extrap/median_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/cno_operator_unet/ne/extrap/median_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.7285 | [PNG](../publication_by_field/cno_operator_unet/ne/extrap/p75_case_td016_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/cno_operator_unet/ne/extrap/p75_case_td016_pa200_pp0_5_gamma_010__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7301 | [PNG](../publication_by_field/cno_operator_unet/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/cno_operator_unet/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![cno_operator_unet extrap ni median](../publication_by_field/cno_operator_unet/ni/extrap/median_case_td003_pp0_5_gamma_007__steady_ni.png)](../publication_by_field/cno_operator_unet/ni/extrap/median_case_td003_pp0_5_gamma_007__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.6591 | [PNG](../publication_by_field/cno_operator_unet/ni/extrap/best_case_td030_pa050_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/cno_operator_unet/ni/extrap/best_case_td030_pa050_pp0_5_gamma_004__steady_ni.pdf) |
| p25 | `case_td030_pp0_5_gamma_004__steady` | 0.7000 | [PNG](../publication_by_field/cno_operator_unet/ni/extrap/p25_case_td030_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/cno_operator_unet/ni/extrap/p25_case_td030_pp0_5_gamma_004__steady_ni.pdf) |
| median | `case_td003_pp0_5_gamma_007__steady` | 0.7301 | [PNG](../publication_by_field/cno_operator_unet/ni/extrap/median_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/cno_operator_unet/ni/extrap/median_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.7263 | [PNG](../publication_by_field/cno_operator_unet/ni/extrap/p75_case_td016_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/cno_operator_unet/ni/extrap/p75_case_td016_pa200_pp0_5_gamma_010__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7283 | [PNG](../publication_by_field/cno_operator_unet/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/cno_operator_unet/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![cno_operator_unet extrap Te median](../publication_by_field/cno_operator_unet/Te/extrap/median_case_td003_pp0_5_gamma_007__steady_Te.png)](../publication_by_field/cno_operator_unet/Te/extrap/median_case_td003_pp0_5_gamma_007__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.6557 | [PNG](../publication_by_field/cno_operator_unet/Te/extrap/best_case_td030_pa050_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/cno_operator_unet/Te/extrap/best_case_td030_pa050_pp0_5_gamma_004__steady_Te.pdf) |
| p25 | `case_td030_pp0_5_gamma_004__steady` | 0.7013 | [PNG](../publication_by_field/cno_operator_unet/Te/extrap/p25_case_td030_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/cno_operator_unet/Te/extrap/p25_case_td030_pp0_5_gamma_004__steady_Te.pdf) |
| median | `case_td003_pp0_5_gamma_007__steady` | 0.7045 | [PNG](../publication_by_field/cno_operator_unet/Te/extrap/median_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/cno_operator_unet/Te/extrap/median_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.7533 | [PNG](../publication_by_field/cno_operator_unet/Te/extrap/p75_case_td016_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/cno_operator_unet/Te/extrap/p75_case_td016_pa200_pp0_5_gamma_010__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7649 | [PNG](../publication_by_field/cno_operator_unet/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/cno_operator_unet/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![cno_operator_unet extrap phi median](../publication_by_field/cno_operator_unet/phi/extrap/median_case_td003_pp0_5_gamma_007__steady_phi.png)](../publication_by_field/cno_operator_unet/phi/extrap/median_case_td003_pp0_5_gamma_007__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa050_pp0_5_gamma_004__steady` | 0.5794 | [PNG](../publication_by_field/cno_operator_unet/phi/extrap/best_case_td030_pa050_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/cno_operator_unet/phi/extrap/best_case_td030_pa050_pp0_5_gamma_004__steady_phi.pdf) |
| p25 | `case_td030_pp0_5_gamma_004__steady` | 0.6079 | [PNG](../publication_by_field/cno_operator_unet/phi/extrap/p25_case_td030_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/cno_operator_unet/phi/extrap/p25_case_td030_pp0_5_gamma_004__steady_phi.pdf) |
| median | `case_td003_pp0_5_gamma_007__steady` | 0.5910 | [PNG](../publication_by_field/cno_operator_unet/phi/extrap/median_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/cno_operator_unet/phi/extrap/median_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| p75 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.6351 | [PNG](../publication_by_field/cno_operator_unet/phi/extrap/p75_case_td016_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/cno_operator_unet/phi/extrap/p75_case_td016_pa200_pp0_5_gamma_010__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6591 | [PNG](../publication_by_field/cno_operator_unet/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/cno_operator_unet/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |

