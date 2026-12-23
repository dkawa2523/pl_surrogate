# GEC-CCP linear-density preprocessing: FFNO

## 前処理の定義

密度 ne/ni は対数変換せず、線形値のまま扱う。すべての統計量は学習データだけから求める。

- A — 平均・標準偏差（プラズマセル）: `(n - mean_plasma) / std_plasma`
- B — 中央値・IQR（プラズマセル）: `(n - median_plasma) / IQR_plasma`
- C — 最小・最大（プラズマセル）: `(n - min_plasma) / (max_plasma - min_plasma)`。0–1へ写像。
- D — 平均・標準偏差（全セル）: `(n - mean_all) / std_all`。プラズマ外部のゼロセルを含む。
- 密度打切り: ne/ni を指定密度未満で置換した後、Aと同じ標準化を行う。
- 固定条件: Te は `log1p + 標準化`、phi は `線形 + 標準化`。

## 図の読み方

- `01_affine_scaler_comparison`: FFNOのFull-field density errorのみ。横軸はz-score比ではなく、元の物理空間に戻した13 test caseの絶対誤差率。低いほど良い。
- `02_lower_cutoff_tradeoff`: 上段は全78ケースのプラズマ領域にあるne/niの密度ヒストグラム。下段はカット後真値と未カット真値の空間電荷relative L2 distortionで、surrogate予測は使わない。点は各test truth、線は中央値、帯は25–75 percentile。
- 予測誤差は、打切り後の真値ではなく元の未打切りtest truthに対して計算する。

## FFNOの絶対評価値

| 前処理 | 密度場 relative L2 [%] | 壁近傍 relative L2 [%] | Space-charge / density RMS [%] |
|---|---:|---:|---:|
| Mean/std plasma cells | 1.636 | 3.757 | 1.287 |
| Median/IQR plasma cells | 1.380 | 3.124 | 1.089 |
| Min-max [0,1] plasma cells | 6.703 | 16.386 | 6.658 |
| Mean/std all grid cells | 1.416 | 3.317 | 1.151 |
| Mean/std plasma floor $10^{12}$ | 1.631 | 3.588 | 1.277 |
| Mean/std plasma floor $10^{13}$ | 1.632 | 3.704 | 1.274 |
| Mean/std plasma floor $10^{14}$ | 2.260 | 10.170 | 1.972 |
| Mean/std plasma floor $10^{15}$ | 35.885 | 143.662 | 7.488 |

## 評価条件

- Frozen split: train 54 / validation 11 / test 13.
- Model: FFNO, seed 412; checkpoint selection uses validation only.
- Error evaluation: inverse-transformed physical fields against original unclipped test truth.
