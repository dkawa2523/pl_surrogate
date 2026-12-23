# deeponet_pod: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 413 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/spatial_v3/seed_413/n78/deeponet_pod`
- extrap validation winner, seed 412 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/spatial_v3/seed_412/n78/deeponet_pod`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0606 | 0.0306 | 0.0551 | 0.0142 | 0.1097 |
| `ni` | 13 | 0.0577 | 0.0443 | 0.0376 | 0.0136 | 0.1480 |
| `Te` | 13 | 0.0713 | 0.0272 | 0.0732 | 0.0321 | 0.1244 |
| `phi` | 13 | 0.0388 | 0.0168 | 0.0401 | 0.0102 | 0.0683 |

### ne

[![deeponet_pod interp ne median](../publication_by_field/deeponet_pod/ne/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_ne.png)](../publication_by_field/deeponet_pod/ne/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0142 | [PNG](../publication_by_field/deeponet_pod/ne/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/deeponet_pod/ne/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p25 | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0240 | [PNG](../publication_by_field/deeponet_pod/ne/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_ne.png) / [PDF](../publication_by_field/deeponet_pod/ne/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_ne.pdf) |
| median | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.0371 | [PNG](../publication_by_field/deeponet_pod/ne/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/deeponet_pod/ne/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_ne.pdf) |
| p75 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0674 | [PNG](../publication_by_field/deeponet_pod/ne/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_ne.png) / [PDF](../publication_by_field/deeponet_pod/ne/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.1097 | [PNG](../publication_by_field/deeponet_pod/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/deeponet_pod/ne/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ne.pdf) |

### ni

[![deeponet_pod interp ni median](../publication_by_field/deeponet_pod/ni/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_ni.png)](../publication_by_field/deeponet_pod/ni/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0136 | [PNG](../publication_by_field/deeponet_pod/ni/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/deeponet_pod/ni/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p25 | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0274 | [PNG](../publication_by_field/deeponet_pod/ni/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_ni.png) / [PDF](../publication_by_field/deeponet_pod/ni/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_ni.pdf) |
| median | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.0376 | [PNG](../publication_by_field/deeponet_pod/ni/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/deeponet_pod/ni/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_ni.pdf) |
| p75 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0621 | [PNG](../publication_by_field/deeponet_pod/ni/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_ni.png) / [PDF](../publication_by_field/deeponet_pod/ni/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.1454 | [PNG](../publication_by_field/deeponet_pod/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/deeponet_pod/ni/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_ni.pdf) |

### Te

[![deeponet_pod interp Te median](../publication_by_field/deeponet_pod/Te/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_Te.png)](../publication_by_field/deeponet_pod/Te/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0321 | [PNG](../publication_by_field/deeponet_pod/Te/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/deeponet_pod/Te/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p25 | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0781 | [PNG](../publication_by_field/deeponet_pod/Te/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_Te.png) / [PDF](../publication_by_field/deeponet_pod/Te/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_Te.pdf) |
| median | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.0878 | [PNG](../publication_by_field/deeponet_pod/Te/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/deeponet_pod/Te/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_Te.pdf) |
| p75 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0973 | [PNG](../publication_by_field/deeponet_pod/Te/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_Te.png) / [PDF](../publication_by_field/deeponet_pod/Te/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.1244 | [PNG](../publication_by_field/deeponet_pod/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/deeponet_pod/Te/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_Te.pdf) |

### phi

[![deeponet_pod interp phi median](../publication_by_field/deeponet_pod/phi/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_phi.png)](../publication_by_field/deeponet_pod/phi/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0102 | [PNG](../publication_by_field/deeponet_pod/phi/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/deeponet_pod/phi/interp/best_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p25 | `case_td016_pa200_pp0_3_gamma_010__steady` | 0.0452 | [PNG](../publication_by_field/deeponet_pod/phi/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_phi.png) / [PDF](../publication_by_field/deeponet_pod/phi/interp/p25_case_td016_pa200_pp0_3_gamma_010__steady_phi.pdf) |
| median | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.0556 | [PNG](../publication_by_field/deeponet_pod/phi/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/deeponet_pod/phi/interp/median_case_td016_pa200_pp0_5_gamma_010__steady_phi.pdf) |
| p75 | `case_td003_pa200_pp0_1_gamma_010__steady` | 0.0395 | [PNG](../publication_by_field/deeponet_pod/phi/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_phi.png) / [PDF](../publication_by_field/deeponet_pod/phi/interp/p75_case_td003_pa200_pp0_1_gamma_010__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_1_gamma_004__steady` | 0.0535 | [PNG](../publication_by_field/deeponet_pod/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/deeponet_pod/phi/interp/worst_case_td030_pa200_pp0_1_gamma_004__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.7010 | 0.0153 | 0.7080 | 0.6737 | 0.7175 |
| `ni` | 24 | 0.6966 | 0.0158 | 0.7043 | 0.6635 | 0.7114 |
| `Te` | 24 | 0.7116 | 0.0374 | 0.7126 | 0.6565 | 0.7614 |
| `phi` | 24 | 0.5945 | 0.0259 | 0.6007 | 0.5451 | 0.6273 |

### ne

[![deeponet_pod extrap ne median](../publication_by_field/deeponet_pod/ne/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ne.png)](../publication_by_field/deeponet_pod/ne/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6769 | [PNG](../publication_by_field/deeponet_pod/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/deeponet_pod/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7089 | [PNG](../publication_by_field/deeponet_pod/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/deeponet_pod/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_007__steady` | 0.6987 | [PNG](../publication_by_field/deeponet_pod/ne/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/deeponet_pod/ne/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ne.pdf) |
| p75 | `case_td016_pp0_5_gamma_004__steady` | 0.7169 | [PNG](../publication_by_field/deeponet_pod/ne/extrap/p75_case_td016_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/deeponet_pod/ne/extrap/p75_case_td016_pp0_5_gamma_004__steady_ne.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.7089 | [PNG](../publication_by_field/deeponet_pod/ne/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/deeponet_pod/ne/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_ne.pdf) |

### ni

[![deeponet_pod extrap ni median](../publication_by_field/deeponet_pod/ni/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ni.png)](../publication_by_field/deeponet_pod/ni/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6762 | [PNG](../publication_by_field/deeponet_pod/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/deeponet_pod/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7059 | [PNG](../publication_by_field/deeponet_pod/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/deeponet_pod/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_007__steady` | 0.6962 | [PNG](../publication_by_field/deeponet_pod/ni/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/deeponet_pod/ni/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_ni.pdf) |
| p75 | `case_td016_pp0_5_gamma_004__steady` | 0.7114 | [PNG](../publication_by_field/deeponet_pod/ni/extrap/p75_case_td016_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/deeponet_pod/ni/extrap/p75_case_td016_pp0_5_gamma_004__steady_ni.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.7031 | [PNG](../publication_by_field/deeponet_pod/ni/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/deeponet_pod/ni/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_ni.pdf) |

### Te

[![deeponet_pod extrap Te median](../publication_by_field/deeponet_pod/Te/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_Te.png)](../publication_by_field/deeponet_pod/Te/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6571 | [PNG](../publication_by_field/deeponet_pod/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/deeponet_pod/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7083 | [PNG](../publication_by_field/deeponet_pod/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/deeponet_pod/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_007__steady` | 0.7480 | [PNG](../publication_by_field/deeponet_pod/Te/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/deeponet_pod/Te/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_Te.pdf) |
| p75 | `case_td016_pp0_5_gamma_004__steady` | 0.7167 | [PNG](../publication_by_field/deeponet_pod/Te/extrap/p75_case_td016_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/deeponet_pod/Te/extrap/p75_case_td016_pp0_5_gamma_004__steady_Te.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.7614 | [PNG](../publication_by_field/deeponet_pod/Te/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/deeponet_pod/Te/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_Te.pdf) |

### phi

[![deeponet_pod extrap phi median](../publication_by_field/deeponet_pod/phi/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_phi.png)](../publication_by_field/deeponet_pod/phi/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.5451 | [PNG](../publication_by_field/deeponet_pod/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/deeponet_pod/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.5755 | [PNG](../publication_by_field/deeponet_pod/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/deeponet_pod/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.pdf) |
| median | `case_td003_pa200_pp0_5_gamma_007__steady` | 0.5994 | [PNG](../publication_by_field/deeponet_pod/phi/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/deeponet_pod/phi/extrap/median_case_td003_pa200_pp0_5_gamma_007__steady_phi.pdf) |
| p75 | `case_td016_pp0_5_gamma_004__steady` | 0.6029 | [PNG](../publication_by_field/deeponet_pod/phi/extrap/p75_case_td016_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/deeponet_pod/phi/extrap/p75_case_td016_pp0_5_gamma_004__steady_phi.pdf) |
| worst | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.6273 | [PNG](../publication_by_field/deeponet_pod/phi/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/deeponet_pod/phi/extrap/worst_case_td016_pa200_pp0_5_gamma_010__steady_phi.pdf) |

