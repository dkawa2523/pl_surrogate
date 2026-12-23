# GEC-CCP sensor-based physical-input optimization (CPU FNO)

- 単一のheld-out COMSOLケースから電子密度センサーprofileを生成しました。
- PP0・PA・gammaを物理単位のまま直接探索し、人工的な補正係数は使用していません。
- lossは線形電子密度profileのrelative L2で、対数変換は使用していません。
- loss_history.pngのみ、収束過程を見やすくするため縦軸を対数表示しています。
- FNOはCUDAを不可視化してCPUのみで実行しました。
- synthetic point noise: 0% (fixed for every trial)
- synthetic calibration noise: 0%
- realized sensor-profile noise: 0.0000%
- case: `case_td030_pa050_pp0_3_gamma_007__steady`
- sensor height: z=12.7 mm
- truth: PP0=3 W, PA=0.05 Torr, gamma=0.07
- common initial point: PP0=3 W, PA=0.125 Torr, gamma=0.07
- budget: 4 CPU FNO evaluations per optimizer
- initial sensor-profile loss: 68.9129%
- initial full-field truth error: 72.2952%
- true-input FNO sensor-profile loss: 69.2584%
- true-input FNO full-field truth error: 72.3873%

## Best conditions

| method | loss [%] | PP0 [W] | PA [Torr] | gamma | profile truth [%] | full-field truth [%] | time [s] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cmaes` | 68.9053 | 4.64777 | 0.138338 | 0.0432808 | 68.9053 | 72.4874 | 0.42 |
| `tpe` | 68.6671 | 3.52164 | 0.171055 | 0.0768178 | 68.6671 | 72.2765 | 0.38 |
| `random` | 68.7576 | 2.37329 | 0.143817 | 0.0941513 | 68.7576 | 72.1651 | 0.39 |

Total wall time: 3.68 s

## Graphs

- [loss_history.png](loss_history.png)
- [condition_history.png](condition_history.png)
- [search_space.png](search_space.png)
- [best_conditions.png](best_conditions.png)
- [best_profiles.png](best_profiles.png)
- [best_ne_field.png](best_ne_field.png)

## Tables

- [summary.csv](summary.csv)
- [trials.csv](trials.csv)
- [observations.csv](observations.csv)
- [run_metadata.json](run_metadata.json)
