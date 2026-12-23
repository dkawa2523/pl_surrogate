# fno: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 412 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/spatial_v3/seed_412/n78/fno`
- extrap validation winner, seed 413 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/spatial_v3/seed_413/n78/fno`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0266 | 0.0109 | 0.0224 | 0.0155 | 0.0494 |
| `ni` | 13 | 0.0261 | 0.0099 | 0.0228 | 0.0154 | 0.0453 |
| `Te` | 13 | 0.0395 | 0.0120 | 0.0375 | 0.0259 | 0.0670 |
| `phi` | 13 | 0.0187 | 0.0026 | 0.0190 | 0.0146 | 0.0218 |

### ne

[![fno interp ne median](../publication_by_field/fno/ne/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ne.png)](../publication_by_field/fno/ne/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0186 | [PNG](../publication_by_field/fno/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/fno/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| p25 | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0224 | [PNG](../publication_by_field/fno/ne/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_ne.png) / [PDF](../publication_by_field/fno/ne/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_ne.pdf) |
| median | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0312 | [PNG](../publication_by_field/fno/ne/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ne.png) / [PDF](../publication_by_field/fno/ne/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ne.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0353 | [PNG](../publication_by_field/fno/ne/interp/p75_case_td016_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/fno/ne/interp/p75_case_td016_pp0_1_gamma_007__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0374 | [PNG](../publication_by_field/fno/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/fno/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.pdf) |

### ni

[![fno interp ni median](../publication_by_field/fno/ni/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ni.png)](../publication_by_field/fno/ni/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0168 | [PNG](../publication_by_field/fno/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/fno/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| p25 | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0228 | [PNG](../publication_by_field/fno/ni/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_ni.png) / [PDF](../publication_by_field/fno/ni/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_ni.pdf) |
| median | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0296 | [PNG](../publication_by_field/fno/ni/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ni.png) / [PDF](../publication_by_field/fno/ni/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_ni.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0347 | [PNG](../publication_by_field/fno/ni/interp/p75_case_td016_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/fno/ni/interp/p75_case_td016_pp0_1_gamma_007__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0343 | [PNG](../publication_by_field/fno/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/fno/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.pdf) |

### Te

[![fno interp Te median](../publication_by_field/fno/Te/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_Te.png)](../publication_by_field/fno/Te/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0278 | [PNG](../publication_by_field/fno/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/fno/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| p25 | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0278 | [PNG](../publication_by_field/fno/Te/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_Te.png) / [PDF](../publication_by_field/fno/Te/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_Te.pdf) |
| median | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0375 | [PNG](../publication_by_field/fno/Te/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_Te.png) / [PDF](../publication_by_field/fno/Te/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_Te.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0338 | [PNG](../publication_by_field/fno/Te/interp/p75_case_td016_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/fno/Te/interp/p75_case_td016_pp0_1_gamma_007__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0556 | [PNG](../publication_by_field/fno/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/fno/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.pdf) |

### phi

[![fno interp phi median](../publication_by_field/fno/phi/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_phi.png)](../publication_by_field/fno/phi/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0146 | [PNG](../publication_by_field/fno/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/fno/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| p25 | `case_td003_pa050_pp0_3_gamma_010__steady` | 0.0170 | [PNG](../publication_by_field/fno/phi/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_phi.png) / [PDF](../publication_by_field/fno/phi/interp/p25_case_td003_pa050_pp0_3_gamma_010__steady_phi.pdf) |
| median | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0208 | [PNG](../publication_by_field/fno/phi/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_phi.png) / [PDF](../publication_by_field/fno/phi/interp/median_case_td003_pa200_pp0_1_gamma_010__steady_phi.pdf) |
| p75 | `case_td016_pp0_1_gamma_007__steady` | 0.0216 | [PNG](../publication_by_field/fno/phi/interp/p75_case_td016_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/fno/phi/interp/p75_case_td016_pp0_1_gamma_007__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0207 | [PNG](../publication_by_field/fno/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/fno/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.7009 | 0.0134 | 0.7030 | 0.6746 | 0.7164 |
| `ni` | 24 | 0.6983 | 0.0138 | 0.7009 | 0.6707 | 0.7142 |
| `Te` | 24 | 0.6966 | 0.0381 | 0.6888 | 0.6415 | 0.7435 |
| `phi` | 24 | 0.5823 | 0.0241 | 0.5789 | 0.5410 | 0.6167 |

### ne

[![fno extrap ne median](../publication_by_field/fno/ne/extrap/median_case_td016_precomputed_saved_0000__steady_ne.png)](../publication_by_field/fno/ne/extrap/median_case_td016_precomputed_saved_0000__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6853 | [PNG](../publication_by_field/fno/ne/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/fno/ne/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ne.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.7160 | [PNG](../publication_by_field/fno/ne/extrap/p25_case_td003_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/fno/ne/extrap/p25_case_td003_pp0_5_gamma_004__steady_ne.pdf) |
| median | `case_td016_precomputed_saved_0000__steady` | 0.7137 | [PNG](../publication_by_field/fno/ne/extrap/median_case_td016_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/fno/ne/extrap/median_case_td016_precomputed_saved_0000__steady_ne.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.7034 | [PNG](../publication_by_field/fno/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/fno/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.7031 | [PNG](../publication_by_field/fno/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/fno/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_ne.pdf) |

### ni

[![fno extrap ni median](../publication_by_field/fno/ni/extrap/median_case_td016_precomputed_saved_0000__steady_ni.png)](../publication_by_field/fno/ni/extrap/median_case_td016_precomputed_saved_0000__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6824 | [PNG](../publication_by_field/fno/ni/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/fno/ni/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ni.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.7136 | [PNG](../publication_by_field/fno/ni/extrap/p25_case_td003_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/fno/ni/extrap/p25_case_td003_pp0_5_gamma_004__steady_ni.pdf) |
| median | `case_td016_precomputed_saved_0000__steady` | 0.7112 | [PNG](../publication_by_field/fno/ni/extrap/median_case_td016_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/fno/ni/extrap/median_case_td016_precomputed_saved_0000__steady_ni.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.7023 | [PNG](../publication_by_field/fno/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/fno/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.7001 | [PNG](../publication_by_field/fno/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/fno/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_ni.pdf) |

### Te

[![fno extrap Te median](../publication_by_field/fno/Te/extrap/median_case_td016_precomputed_saved_0000__steady_Te.png)](../publication_by_field/fno/Te/extrap/median_case_td016_precomputed_saved_0000__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6415 | [PNG](../publication_by_field/fno/Te/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/fno/Te/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_Te.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.6886 | [PNG](../publication_by_field/fno/Te/extrap/p25_case_td003_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/fno/Te/extrap/p25_case_td003_pp0_5_gamma_004__steady_Te.pdf) |
| median | `case_td016_precomputed_saved_0000__steady` | 0.6888 | [PNG](../publication_by_field/fno/Te/extrap/median_case_td016_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/fno/Te/extrap/median_case_td016_precomputed_saved_0000__steady_Te.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.7426 | [PNG](../publication_by_field/fno/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/fno/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.7337 | [PNG](../publication_by_field/fno/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/fno/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_Te.pdf) |

### phi

[![fno extrap phi median](../publication_by_field/fno/phi/extrap/median_case_td016_precomputed_saved_0000__steady_phi.png)](../publication_by_field/fno/phi/extrap/median_case_td016_precomputed_saved_0000__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.5410 | [PNG](../publication_by_field/fno/phi/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/fno/phi/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_phi.pdf) |
| p25 | `case_td003_pp0_5_gamma_004__steady` | 0.5615 | [PNG](../publication_by_field/fno/phi/extrap/p25_case_td003_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/fno/phi/extrap/p25_case_td003_pp0_5_gamma_004__steady_phi.pdf) |
| median | `case_td016_precomputed_saved_0000__steady` | 0.5736 | [PNG](../publication_by_field/fno/phi/extrap/median_case_td016_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/fno/phi/extrap/median_case_td016_precomputed_saved_0000__steady_phi.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_010__steady` | 0.5997 | [PNG](../publication_by_field/fno/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/fno/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_010__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_010__steady` | 0.6163 | [PNG](../publication_by_field/fno/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/fno/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_010__steady_phi.pdf) |

