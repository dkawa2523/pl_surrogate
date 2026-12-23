# coord_mlp_siren: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 412 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_412/n78/coord_mlp_siren`
- extrap validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/coord_mlp_siren`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.1029 | 0.0442 | 0.0925 | 0.0554 | 0.2027 |
| `ni` | 13 | 0.0984 | 0.0451 | 0.0863 | 0.0512 | 0.1982 |
| `Te` | 13 | 0.1101 | 0.0346 | 0.1054 | 0.0698 | 0.1872 |
| `phi` | 13 | 0.0706 | 0.0162 | 0.0667 | 0.0512 | 0.1058 |

### ne

[![coord_mlp_siren interp ne median](../publication_by_field/coord_mlp_siren/ne/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_ne.png)](../publication_by_field/coord_mlp_siren/ne/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_3_gamma_004__steady` | 0.0628 | [PNG](../publication_by_field/coord_mlp_siren/ne/interp/best_case_td003_pp0_3_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_siren/ne/interp/best_case_td003_pp0_3_gamma_004__steady_ne.pdf) |
| p25 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0640 | [PNG](../publication_by_field/coord_mlp_siren/ne/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_siren/ne/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| median | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.1128 | [PNG](../publication_by_field/coord_mlp_siren/ne/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_siren/ne/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_ne.pdf) |
| p75 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0925 | [PNG](../publication_by_field/coord_mlp_siren/ne/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_siren/ne/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.2027 | [PNG](../publication_by_field/coord_mlp_siren/ne/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_siren/ne/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ne.pdf) |

### ni

[![coord_mlp_siren interp ni median](../publication_by_field/coord_mlp_siren/ni/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_ni.png)](../publication_by_field/coord_mlp_siren/ni/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_3_gamma_004__steady` | 0.0605 | [PNG](../publication_by_field/coord_mlp_siren/ni/interp/best_case_td003_pp0_3_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_siren/ni/interp/best_case_td003_pp0_3_gamma_004__steady_ni.pdf) |
| p25 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0565 | [PNG](../publication_by_field/coord_mlp_siren/ni/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_siren/ni/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| median | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.1066 | [PNG](../publication_by_field/coord_mlp_siren/ni/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_siren/ni/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_ni.pdf) |
| p75 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0863 | [PNG](../publication_by_field/coord_mlp_siren/ni/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_siren/ni/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.1982 | [PNG](../publication_by_field/coord_mlp_siren/ni/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_siren/ni/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ni.pdf) |

### Te

[![coord_mlp_siren interp Te median](../publication_by_field/coord_mlp_siren/Te/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_Te.png)](../publication_by_field/coord_mlp_siren/Te/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_3_gamma_004__steady` | 0.0698 | [PNG](../publication_by_field/coord_mlp_siren/Te/interp/best_case_td003_pp0_3_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_siren/Te/interp/best_case_td003_pp0_3_gamma_004__steady_Te.pdf) |
| p25 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.1076 | [PNG](../publication_by_field/coord_mlp_siren/Te/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_siren/Te/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| median | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.1027 | [PNG](../publication_by_field/coord_mlp_siren/Te/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_siren/Te/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_Te.pdf) |
| p75 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.1872 | [PNG](../publication_by_field/coord_mlp_siren/Te/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_siren/Te/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.1054 | [PNG](../publication_by_field/coord_mlp_siren/Te/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_siren/Te/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_Te.pdf) |

### phi

[![coord_mlp_siren interp phi median](../publication_by_field/coord_mlp_siren/phi/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_phi.png)](../publication_by_field/coord_mlp_siren/phi/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_3_gamma_004__steady` | 0.0512 | [PNG](../publication_by_field/coord_mlp_siren/phi/interp/best_case_td003_pp0_3_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_siren/phi/interp/best_case_td003_pp0_3_gamma_004__steady_phi.pdf) |
| p25 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.0667 | [PNG](../publication_by_field/coord_mlp_siren/phi/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_siren/phi/interp/p25_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| median | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0624 | [PNG](../publication_by_field/coord_mlp_siren/phi/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_siren/phi/interp/median_case_td016_pa200_pp0_1_gamma_004__steady_phi.pdf) |
| p75 | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.1058 | [PNG](../publication_by_field/coord_mlp_siren/phi/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_siren/phi/interp/p75_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0750 | [PNG](../publication_by_field/coord_mlp_siren/phi/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_siren/phi/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.6665 | 0.0362 | 0.6741 | 0.6056 | 0.7217 |
| `ni` | 24 | 0.6734 | 0.0317 | 0.6793 | 0.6096 | 0.7198 |
| `Te` | 24 | 0.7082 | 0.0401 | 0.7102 | 0.6328 | 0.7674 |
| `phi` | 24 | 0.5848 | 0.0338 | 0.5821 | 0.5211 | 0.6423 |

### ne

[![coord_mlp_siren extrap ne median](../publication_by_field/coord_mlp_siren/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png)](../publication_by_field/coord_mlp_siren/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6088 | [PNG](../publication_by_field/coord_mlp_siren/ne/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_siren/ne/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ne.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.6564 | [PNG](../publication_by_field/coord_mlp_siren/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_siren/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.6703 | [PNG](../publication_by_field/coord_mlp_siren/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_siren/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.pdf) |
| p75 | `case_td030_pp0_5_gamma_004__steady` | 0.6916 | [PNG](../publication_by_field/coord_mlp_siren/ne/extrap/p75_case_td030_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_siren/ne/extrap/p75_case_td030_pp0_5_gamma_004__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7217 | [PNG](../publication_by_field/coord_mlp_siren/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/coord_mlp_siren/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![coord_mlp_siren extrap ni median](../publication_by_field/coord_mlp_siren/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png)](../publication_by_field/coord_mlp_siren/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6256 | [PNG](../publication_by_field/coord_mlp_siren/ni/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_siren/ni/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_ni.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.6733 | [PNG](../publication_by_field/coord_mlp_siren/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_siren/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.6720 | [PNG](../publication_by_field/coord_mlp_siren/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_siren/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.pdf) |
| p75 | `case_td030_pp0_5_gamma_004__steady` | 0.6914 | [PNG](../publication_by_field/coord_mlp_siren/ni/extrap/p75_case_td030_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_siren/ni/extrap/p75_case_td030_pp0_5_gamma_004__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7198 | [PNG](../publication_by_field/coord_mlp_siren/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/coord_mlp_siren/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![coord_mlp_siren extrap Te median](../publication_by_field/coord_mlp_siren/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png)](../publication_by_field/coord_mlp_siren/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.6328 | [PNG](../publication_by_field/coord_mlp_siren/Te/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_siren/Te/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_Te.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.6835 | [PNG](../publication_by_field/coord_mlp_siren/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_siren/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.7147 | [PNG](../publication_by_field/coord_mlp_siren/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_siren/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.pdf) |
| p75 | `case_td030_pp0_5_gamma_004__steady` | 0.7275 | [PNG](../publication_by_field/coord_mlp_siren/Te/extrap/p75_case_td030_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_siren/Te/extrap/p75_case_td030_pp0_5_gamma_004__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7674 | [PNG](../publication_by_field/coord_mlp_siren/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/coord_mlp_siren/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![coord_mlp_siren extrap phi median](../publication_by_field/coord_mlp_siren/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png)](../publication_by_field/coord_mlp_siren/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_004__steady` | 0.5211 | [PNG](../publication_by_field/coord_mlp_siren/phi/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_siren/phi/extrap/best_case_td003_pa050_pp0_5_gamma_004__steady_phi.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.5533 | [PNG](../publication_by_field/coord_mlp_siren/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_siren/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.6043 | [PNG](../publication_by_field/coord_mlp_siren/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_siren/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.pdf) |
| p75 | `case_td030_pp0_5_gamma_004__steady` | 0.6163 | [PNG](../publication_by_field/coord_mlp_siren/phi/extrap/p75_case_td030_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_siren/phi/extrap/p75_case_td030_pp0_5_gamma_004__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6423 | [PNG](../publication_by_field/coord_mlp_siren/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/coord_mlp_siren/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |

