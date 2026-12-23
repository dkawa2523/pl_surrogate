# ffno: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 412 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_412/n78/ffno`
- extrap validation winner, seed 413 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_413/n78/ffno`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0349 | 0.0126 | 0.0325 | 0.0200 | 0.0558 |
| `ni` | 13 | 0.0347 | 0.0125 | 0.0343 | 0.0196 | 0.0507 |
| `Te` | 13 | 0.0416 | 0.0145 | 0.0365 | 0.0267 | 0.0795 |
| `phi` | 13 | 0.0209 | 0.0033 | 0.0216 | 0.0162 | 0.0264 |

### ne

[![ffno interp ne median](../publication_by_field/ffno/ne/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ne.png)](../publication_by_field/ffno/ne/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0226 | [PNG](../publication_by_field/ffno/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/ffno/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| p25 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0200 | [PNG](../publication_by_field/ffno/ne/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/ffno/ne/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| median | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0392 | [PNG](../publication_by_field/ffno/ne/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ne.png) / [PDF](../publication_by_field/ffno/ne/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ne.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0451 | [PNG](../publication_by_field/ffno/ne/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/ffno/ne/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0495 | [PNG](../publication_by_field/ffno/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/ffno/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.pdf) |

### ni

[![ffno interp ni median](../publication_by_field/ffno/ni/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ni.png)](../publication_by_field/ffno/ni/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0206 | [PNG](../publication_by_field/ffno/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/ffno/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| p25 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0196 | [PNG](../publication_by_field/ffno/ni/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/ffno/ni/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| median | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0445 | [PNG](../publication_by_field/ffno/ni/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ni.png) / [PDF](../publication_by_field/ffno/ni/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ni.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0467 | [PNG](../publication_by_field/ffno/ni/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/ffno/ni/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0507 | [PNG](../publication_by_field/ffno/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/ffno/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.pdf) |

### Te

[![ffno interp Te median](../publication_by_field/ffno/Te/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_Te.png)](../publication_by_field/ffno/Te/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0291 | [PNG](../publication_by_field/ffno/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/ffno/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| p25 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0451 | [PNG](../publication_by_field/ffno/Te/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/ffno/Te/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| median | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0297 | [PNG](../publication_by_field/ffno/Te/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_Te.png) / [PDF](../publication_by_field/ffno/Te/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_Te.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0356 | [PNG](../publication_by_field/ffno/Te/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/ffno/Te/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0553 | [PNG](../publication_by_field/ffno/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/ffno/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.pdf) |

### phi

[![ffno interp phi median](../publication_by_field/ffno/phi/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_phi.png)](../publication_by_field/ffno/phi/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0169 | [PNG](../publication_by_field/ffno/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/ffno/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| p25 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0224 | [PNG](../publication_by_field/ffno/phi/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/ffno/phi/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| median | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0205 | [PNG](../publication_by_field/ffno/phi/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_phi.png) / [PDF](../publication_by_field/ffno/phi/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_phi.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0224 | [PNG](../publication_by_field/ffno/phi/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/ffno/phi/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0264 | [PNG](../publication_by_field/ffno/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/ffno/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.7283 | 0.0085 | 0.7250 | 0.7156 | 0.7426 |
| `ni` | 24 | 0.7263 | 0.0085 | 0.7240 | 0.7123 | 0.7407 |
| `Te` | 24 | 0.7124 | 0.0323 | 0.7048 | 0.6622 | 0.7531 |
| `phi` | 24 | 0.6033 | 0.0203 | 0.6050 | 0.5669 | 0.6313 |

### ne

[![ffno extrap ne median](../publication_by_field/ffno/ne/extrap/median_case_td016_pp0_5_gamma_004__steady_ne.png)](../publication_by_field/ffno/ne/extrap/median_case_td016_pp0_5_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.7246 | [PNG](../publication_by_field/ffno/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/ffno/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7421 | [PNG](../publication_by_field/ffno/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/ffno/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.pdf) |
| median | `case_td016_pp0_5_gamma_004__steady` | 0.7385 | [PNG](../publication_by_field/ffno/ne/extrap/median_case_td016_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/ffno/ne/extrap/median_case_td016_pp0_5_gamma_004__steady_ne.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.7251 | [PNG](../publication_by_field/ffno/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/ffno/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.7220 | [PNG](../publication_by_field/ffno/ne/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/ffno/ne/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![ffno extrap ni median](../publication_by_field/ffno/ni/extrap/median_case_td016_pp0_5_gamma_004__steady_ni.png)](../publication_by_field/ffno/ni/extrap/median_case_td016_pp0_5_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.7219 | [PNG](../publication_by_field/ffno/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/ffno/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7403 | [PNG](../publication_by_field/ffno/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/ffno/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.pdf) |
| median | `case_td016_pp0_5_gamma_004__steady` | 0.7361 | [PNG](../publication_by_field/ffno/ni/extrap/median_case_td016_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/ffno/ni/extrap/median_case_td016_pp0_5_gamma_004__steady_ni.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.7252 | [PNG](../publication_by_field/ffno/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/ffno/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.7213 | [PNG](../publication_by_field/ffno/ni/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/ffno/ni/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![ffno extrap Te median](../publication_by_field/ffno/Te/extrap/median_case_td016_pp0_5_gamma_004__steady_Te.png)](../publication_by_field/ffno/Te/extrap/median_case_td016_pp0_5_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6622 | [PNG](../publication_by_field/ffno/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/ffno/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7024 | [PNG](../publication_by_field/ffno/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/ffno/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.pdf) |
| median | `case_td016_pp0_5_gamma_004__steady` | 0.7061 | [PNG](../publication_by_field/ffno/Te/extrap/median_case_td016_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/ffno/Te/extrap/median_case_td016_pp0_5_gamma_004__steady_Te.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.7511 | [PNG](../publication_by_field/ffno/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/ffno/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.7531 | [PNG](../publication_by_field/ffno/Te/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/ffno/Te/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![ffno extrap phi median](../publication_by_field/ffno/phi/extrap/median_case_td016_pp0_5_gamma_004__steady_phi.png)](../publication_by_field/ffno/phi/extrap/median_case_td016_pp0_5_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.5669 | [PNG](../publication_by_field/ffno/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/ffno/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.5831 | [PNG](../publication_by_field/ffno/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/ffno/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.pdf) |
| median | `case_td016_pp0_5_gamma_004__steady` | 0.5978 | [PNG](../publication_by_field/ffno/phi/extrap/median_case_td016_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/ffno/phi/extrap/median_case_td016_pp0_5_gamma_004__steady_phi.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.6131 | [PNG](../publication_by_field/ffno/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/ffno/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_004__steady` | 0.6248 | [PNG](../publication_by_field/ffno/phi/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/ffno/phi/extrap/worst_case_td016_pa200_pp0_5_gamma_004__steady_phi.pdf) |

