# ICP saved-result comparison

This report reads saved predictions and teachers. It does not train, refit, clip predictions, or create a checkpoint for the train-mean reference.

Reference: physical-field arithmetic mean of 400 training cases only. This is context, not an application acceptance threshold.

POD uses scalar conditions; FFNO uses spatial inputs. Both representation and model differ. The real ICP recipes declare32 conditions versus2 conditions plus physical SDF.

Center and mixed cohorts share ten geometries in the real experiment and are reported separately. Known regression and known-shape controls are not untouched unknown-geometry tests.

## Known regression — 75 cases

| Target | Method | Relative RMSE mean / p90 / worst [%] | Central-gradient mean [%] | Negative points | Floor points | Mean-error / train-mean error |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ne | POD_table | 42 / 73.7 / 104 | 44 | 0 | 0 | 0.0913 |
| ne | FFNO_SDF | 25.7 / 43.7 / 177 | 46.1 | 0 | 0 | 0.0558 |
| ne | train_mean | 460 / 1.35e+03 / 5.11e+03 | 465 | 0 | N/A | 1 |
| ni | POD_table | 47.5 / 82.8 / 143 | 49.6 | 0 | 0 | 0.103 |
| ni | FFNO_SDF | 24.2 / 39.7 / 167 | 42.4 | 0 | 0 | 0.0527 |
| ni | train_mean | 460 / 1.35e+03 / 5.11e+03 | 467 | 0 | N/A | 1 |
| Te | POD_table | 10.5 / 18.2 / 31 | 34.7 | 0 | N/A | 0.287 |
| Te | FFNO_SDF | 2.73 / 4.36 / 6.56 | 30.6 | 0 | N/A | 0.0748 |
| Te | train_mean | 36.4 / 54.7 / 71.2 | 51.6 | 0 | N/A | 1 |
| phi | POD_table | 11.6 / 21.4 / 27.9 | 13.3 | 2033 | N/A | 0.523 |
| phi | FFNO_SDF | 4.34 / 6.07 / 11.4 | 17.5 | 7918 | N/A | 0.196 |
| phi | train_mean | 22.1 / 33.4 / 49 | 26.3 | 0 | N/A | 1 |

## New geometry / center — 10 cases

| Target | Method | Relative RMSE mean / p90 / worst [%] | Central-gradient mean [%] | Negative points | Floor points | Mean-error / train-mean error |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ne | POD_table | 9.91e+08 / 9.91e+08 / 9.91e+09 | 1.47e+09 | 0 | 0 | 0.256 |
| ne | FFNO_SDF | 1e+09 / 1e+09 / 1e+10 | 1.51e+09 | 0 | 0 | 0.26 |
| ne | train_mean | 3.87e+09 / 3.87e+09 / 3.87e+10 | 5.52e+09 | 0 | N/A | 1 |
| ni | POD_table | 5.62e+07 / 5.62e+07 / 5.62e+08 | 8.56e+07 | 0 | 0 | 0.232 |
| ni | FFNO_SDF | 5.98e+07 / 5.98e+07 / 5.98e+08 | 9.27e+07 | 0 | 0 | 0.247 |
| ni | train_mean | 2.43e+08 / 2.43e+08 / 2.43e+09 | 3.57e+08 | 0 | N/A | 1 |
| Te | POD_table | 22.2 / 36.4 / 95 | 38.3 | 0 | N/A | 1.06 |
| Te | FFNO_SDF | 9.22 / 10.8 / 72.5 | 30.6 | 0 | N/A | 0.44 |
| Te | train_mean | 21 / 24.8 / 98.3 | 31.8 | 0 | N/A | 1 |
| phi | POD_table | 676 / 686 / 6.66e+03 | 885 | 0 | N/A | 0.98 |
| phi | FFNO_SDF | 616 / 620 / 6.12e+03 | 775 | 127 | N/A | 0.894 |
| phi | train_mean | 689 / 700 / 6.83e+03 | 874 | 0 | N/A | 1 |

## New geometry + operation OOD — 30 cases

| Target | Method | Relative RMSE mean / p90 / worst [%] | Central-gradient mean [%] | Negative points | Floor points | Mean-error / train-mean error |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ne | POD_table | 2.27e+08 / 207 / 6.8e+09 | 3.09e+08 | 0 | 0 | 0.213 |
| ne | FFNO_SDF | 2.42e+08 / 55.6 / 7.25e+09 | 3.48e+08 | 0 | 0 | 0.227 |
| ne | train_mean | 1.06e+09 / 144 / 3.19e+10 | 1.39e+09 | 0 | N/A | 1 |
| ni | POD_table | 1.53e+07 / 195 / 4.6e+08 | 2.08e+07 | 0 | 0 | 0.206 |
| ni | FFNO_SDF | 1.54e+07 / 52.8 / 4.63e+08 | 2.19e+07 | 0 | 0 | 0.208 |
| ni | train_mean | 7.43e+07 / 144 / 2.23e+09 | 9.69e+07 | 0 | N/A | 1 |
| Te | POD_table | 15 / 17.4 / 111 | 33.5 | 0 | N/A | 0.262 |
| Te | FFNO_SDF | 13.9 / 25.1 / 84 | 36 | 0 | N/A | 0.244 |
| Te | train_mean | 57 / 78.9 / 142 | 39.1 | 0 | N/A | 1 |
| phi | POD_table | 204 / 23.1 / 5.77e+03 | 269 | 0 | N/A | 0.9 |
| phi | FFNO_SDF | 184 / 21.5 / 5.19e+03 | 239 | 14251 | N/A | 0.81 |
| phi | train_mean | 227 / 29.5 / 6.32e+03 | 291 | 0 | N/A | 1 |

## Known-shape controls — 50 cases

| Target | Method | Relative RMSE mean / p90 / worst [%] | Central-gradient mean [%] | Negative points | Floor points | Mean-error / train-mean error |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ne | POD_table | 18.4 / 33.6 / 60.5 | 19.3 | 0 | 0 | 0.0596 |
| ne | FFNO_SDF | 7.72 / 13.2 / 18 | 24.6 | 0 | 0 | 0.0251 |
| ne | train_mean | 308 / 860 / 1.79e+03 | 315 | 0 | N/A | 1 |
| ni | POD_table | 18.8 / 33.7 / 57.2 | 19.8 | 0 | 0 | 0.0611 |
| ni | FFNO_SDF | 7.62 / 13.3 / 16.9 | 22.5 | 0 | 0 | 0.0247 |
| ni | train_mean | 308 / 860 / 1.79e+03 | 316 | 0 | N/A | 1 |
| Te | POD_table | 5.08 / 14.4 / 16.7 | 12.6 | 0 | N/A | 0.155 |
| Te | FFNO_SDF | 1.31 / 2.37 / 3.42 | 16.7 | 0 | N/A | 0.04 |
| Te | train_mean | 32.8 / 47.4 / 48 | 34.1 | 0 | N/A | 1 |
| phi | POD_table | 3.45 / 6.29 / 8.01 | 4.32 | 78 | N/A | 0.254 |
| phi | FFNO_SDF | 1.63 / 2.2 / 4.3 | 12.7 | 703 | N/A | 0.12 |
| phi | train_mean | 13.6 / 18.6 / 25.2 | 18.5 | 0 | N/A | 1 |

Physical-unit RMSE mean/p90/worst and full gradient/count/ratio definitions are in `icp_metrics.csv` and `icp_metrics.json`. Negative values of signed potential are not automatically physical violations. Gradient-unavailable reasons and counts are retained.

![Separate cohort comparison](icp_method_comparison.png)

![First center case](icp_center_fields.png)

The center figure shares the actual active Truth/POD/SDF range within each target. It uses a labeled logarithmic color scale only if all three fields are strictly positive and max RMS / min RMS is at least1000; any zero or negative value keeps a linear scale. Raw RMS and model/truth RMS ratios are shown. Signed-error colors stay fixed at ±10% of the true absolute peak, with actual saturation percentages shown; a zero true peak makes this panel unavailable. These color scales do not change predictions or define pointwise relative error.
