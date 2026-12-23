# u_no: spatial truth / prediction / error

[← 全モデルの集約へ](../index.md)

- interp validation winner, seed 411 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_411/n78/u_no`
- extrap validation winner, seed 412 at `C:/Users/user/Desktop/pl_surrogate/runs/rebuild_20261221/production/gec_selection/seed_412/n78/u_no`
- 代表ケースは4物性の平均相対RMSEで best / p25 / median / p75 / worst を選択
- 各図は Structure / Mask、Truth、Prediction、Signed error の順
- Truth と Prediction は同じカラースケール

## interp: marginal補間

Signed error の表示範囲は `±30%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 13 | 0.0199 | 0.0081 | 0.0202 | 0.0107 | 0.0330 |
| `ni` | 13 | 0.0195 | 0.0082 | 0.0185 | 0.0101 | 0.0318 |
| `Te` | 13 | 0.0243 | 0.0053 | 0.0230 | 0.0183 | 0.0365 |
| `phi` | 13 | 0.0127 | 0.0027 | 0.0130 | 0.0090 | 0.0169 |

### ne

[![u_no interp ne median](../publication_by_field/u_no/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png)](../publication_by_field/u_no/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0112 | [PNG](../publication_by_field/u_no/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.png) / [PDF](../publication_by_field/u_no/ne/interp/best_case_td003_pp0_5_gamma_007__steady_ne.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.0107 | [PNG](../publication_by_field/u_no/ne/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/u_no/ne/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_ne.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0127 | [PNG](../publication_by_field/u_no/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/u_no/ne/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0269 | [PNG](../publication_by_field/u_no/ne/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ne.png) / [PDF](../publication_by_field/u_no/ne/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ne.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0330 | [PNG](../publication_by_field/u_no/ne/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ne.png) / [PDF](../publication_by_field/u_no/ne/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ne.pdf) |

### ni

[![u_no interp ni median](../publication_by_field/u_no/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png)](../publication_by_field/u_no/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0104 | [PNG](../publication_by_field/u_no/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.png) / [PDF](../publication_by_field/u_no/ni/interp/best_case_td003_pp0_5_gamma_007__steady_ni.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.0101 | [PNG](../publication_by_field/u_no/ni/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/u_no/ni/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_ni.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0118 | [PNG](../publication_by_field/u_no/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/u_no/ni/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0273 | [PNG](../publication_by_field/u_no/ni/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ni.png) / [PDF](../publication_by_field/u_no/ni/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_ni.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0318 | [PNG](../publication_by_field/u_no/ni/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ni.png) / [PDF](../publication_by_field/u_no/ni/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_ni.pdf) |

### Te

[![u_no interp Te median](../publication_by_field/u_no/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png)](../publication_by_field/u_no/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0198 | [PNG](../publication_by_field/u_no/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.png) / [PDF](../publication_by_field/u_no/Te/interp/best_case_td003_pp0_5_gamma_007__steady_Te.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.0299 | [PNG](../publication_by_field/u_no/Te/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/u_no/Te/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_Te.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0365 | [PNG](../publication_by_field/u_no/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/u_no/Te/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0253 | [PNG](../publication_by_field/u_no/Te/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_Te.png) / [PDF](../publication_by_field/u_no/Te/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_Te.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0191 | [PNG](../publication_by_field/u_no/Te/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_Te.png) / [PDF](../publication_by_field/u_no/Te/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_Te.pdf) |

### phi

[![u_no interp phi median](../publication_by_field/u_no/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png)](../publication_by_field/u_no/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pp0_5_gamma_007__steady` | 0.0091 | [PNG](../publication_by_field/u_no/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.png) / [PDF](../publication_by_field/u_no/phi/interp/best_case_td003_pp0_5_gamma_007__steady_phi.pdf) |
| p25 | `case_td016_pa200_pp0_5_gamma_010__steady` | 0.0100 | [PNG](../publication_by_field/u_no/phi/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/u_no/phi/interp/p25_case_td016_pa200_pp0_5_gamma_010__steady_phi.pdf) |
| median | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.0114 | [PNG](../publication_by_field/u_no/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/u_no/phi/interp/median_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| p75 | `case_td016_pa200_pp0_1_gamma_004__steady` | 0.0139 | [PNG](../publication_by_field/u_no/phi/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_phi.png) / [PDF](../publication_by_field/u_no/phi/interp/p75_case_td016_pa200_pp0_1_gamma_004__steady_phi.pdf) |
| worst | `case_td030_pa050_pp0_1_gamma_007__steady` | 0.0154 | [PNG](../publication_by_field/u_no/phi/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_phi.png) / [PDF](../publication_by_field/u_no/phi/interp/worst_case_td030_pa050_pp0_1_gamma_007__steady_phi.pdf) |

## extrap: PP0条件外挿

Signed error の表示範囲は `±100%`。飽和色はこの値以上の誤差を表します。

| 物性 | ケース数 | mean rel.RMSE | SD | median | min | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ne` | 24 | 0.6354 | 0.0516 | 0.6437 | 0.5410 | 0.6944 |
| `ni` | 24 | 0.6331 | 0.0507 | 0.6413 | 0.5403 | 0.6909 |
| `Te` | 24 | 0.7129 | 0.0489 | 0.7069 | 0.6450 | 0.7761 |
| `phi` | 24 | 0.6010 | 0.0386 | 0.5972 | 0.5344 | 0.6534 |

### ne

[![u_no extrap ne median](../publication_by_field/u_no/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png)](../publication_by_field/u_no/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.5410 | [PNG](../publication_by_field/u_no/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.png) / [PDF](../publication_by_field/u_no/ne/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ne.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.6256 | [PNG](../publication_by_field/u_no/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/u_no/ne/extrap/p25_case_td003_precomputed_saved_0000__steady_ne.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.6471 | [PNG](../publication_by_field/u_no/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.png) / [PDF](../publication_by_field/u_no/ne/extrap/median_case_td030_precomputed_saved_0000__steady_ne.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.6771 | [PNG](../publication_by_field/u_no/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/u_no/ne/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ne.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6944 | [PNG](../publication_by_field/u_no/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.png) / [PDF](../publication_by_field/u_no/ne/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ne.pdf) |

### ni

[![u_no extrap ni median](../publication_by_field/u_no/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png)](../publication_by_field/u_no/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.5403 | [PNG](../publication_by_field/u_no/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.png) / [PDF](../publication_by_field/u_no/ni/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_ni.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.6242 | [PNG](../publication_by_field/u_no/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/u_no/ni/extrap/p25_case_td003_precomputed_saved_0000__steady_ni.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.6446 | [PNG](../publication_by_field/u_no/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.png) / [PDF](../publication_by_field/u_no/ni/extrap/median_case_td030_precomputed_saved_0000__steady_ni.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.6747 | [PNG](../publication_by_field/u_no/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/u_no/ni/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_ni.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6909 | [PNG](../publication_by_field/u_no/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.png) / [PDF](../publication_by_field/u_no/ni/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_ni.pdf) |

### Te

[![u_no extrap Te median](../publication_by_field/u_no/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png)](../publication_by_field/u_no/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.6450 | [PNG](../publication_by_field/u_no/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.png) / [PDF](../publication_by_field/u_no/Te/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_Te.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.7076 | [PNG](../publication_by_field/u_no/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/u_no/Te/extrap/p25_case_td003_precomputed_saved_0000__steady_Te.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.6943 | [PNG](../publication_by_field/u_no/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.png) / [PDF](../publication_by_field/u_no/Te/extrap/median_case_td030_precomputed_saved_0000__steady_Te.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.7761 | [PNG](../publication_by_field/u_no/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/u_no/Te/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_Te.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.7564 | [PNG](../publication_by_field/u_no/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.png) / [PDF](../publication_by_field/u_no/Te/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_Te.pdf) |

### phi

[![u_no extrap phi median](../publication_by_field/u_no/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png)](../publication_by_field/u_no/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png)

| 代表位置 | case | rel.RMSE | 図 |
| --- | --- | ---: | --- |
| best | `case_td003_pa050_pp0_5_gamma_010__steady` | 0.5344 | [PNG](../publication_by_field/u_no/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.png) / [PDF](../publication_by_field/u_no/phi/extrap/best_case_td003_pa050_pp0_5_gamma_010__steady_phi.pdf) |
| p25 | `case_td003_precomputed_saved_0000__steady` | 0.5776 | [PNG](../publication_by_field/u_no/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/u_no/phi/extrap/p25_case_td003_precomputed_saved_0000__steady_phi.pdf) |
| median | `case_td030_precomputed_saved_0000__steady` | 0.6020 | [PNG](../publication_by_field/u_no/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.png) / [PDF](../publication_by_field/u_no/phi/extrap/median_case_td030_precomputed_saved_0000__steady_phi.pdf) |
| p75 | `case_td003_pa200_pp0_5_gamma_004__steady` | 0.6352 | [PNG](../publication_by_field/u_no/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/u_no/phi/extrap/p75_case_td003_pa200_pp0_5_gamma_004__steady_phi.pdf) |
| worst | `case_td030_pa200_pp0_5_gamma_004__steady` | 0.6534 | [PNG](../publication_by_field/u_no/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.png) / [PDF](../publication_by_field/u_no/phi/extrap/worst_case_td030_pa200_pp0_5_gamma_004__steady_phi.pdf) |

