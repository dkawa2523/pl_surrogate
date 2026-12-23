# ICP旧検証版の再評価結果

## 再評価条件

- 対象：v38、v39A/B、v40-P、v40-G、v41-K1/CVJ。
- checkpoint：各版3 seed（411、823、1237）の保存済みbest checkpoint。
- 評価対象：共通のanchor、個別高さMild、個別高さStrong。
- 実行：学習は行わず、各版の実装から完全再推論。
- 出力：`runs/icp_stage4_reeval_v43/legacy_common_height_v1` へ隔離し、既存レポートと本体コードは変更していない。
- 位置づけ：高さ3ケースは過去に繰り返し見たdevelopment stress testで、未使用の最終testではない。

## 再現性

旧レポートの `comparison_arrays.npz` と今回の再推論配列を、共通する全数値keyで比較した。v38、v39、v40-P、v40-G、v41-K1、v41-CVJの最大絶対差はすべて0で、非数値配列も完全一致した。したがって、過去の順位は図生成や後処理の偶然ではなく、保存checkpointと実装から再現する。

## 共通式で再計算した主要結果

| model | anchor L2 | Mild/Strong平均L2 | Mild/Strong平均応答gain | 平均方向cosine |
|---|---:|---:|---:|---:|
| Dimension-UNO（旧固定manifold） | 1.440% | 3.298% | 0.000 | 0.000 |
| SDF v29 local-field | 1.226% | 2.556% | 0.405 | 0.990 |
| SDF v37 interaction | 1.077% | 2.589% | 0.411 | 0.992 |
| **SDF v38 shared-coil low-rank** | 1.186% | 2.597% | **0.429** | 0.991 |
| SDF v39A exact-source | 0.951% | 2.968% | 0.402 | 0.993 |
| SDF v39B strict bottleneck | **0.540%** | 3.162% | 0.341 | **0.996** |
| SDF v40-P geometry-path | 1.186% | 2.641% | 0.415 | 0.992 |
| SDF v40-G local-frame | 1.455% | **2.357%** | 0.418 | 0.994 |
| SDF v41-K1 | 1.186% | 2.619% | 0.419 | 0.992 |
| SDF v41-CVJ | 1.186% | 2.623% | 0.417 | 0.992 |

`gain=1`がCOMSOLと同じ構造変化振幅、`gain=0`が構造変化に無応答を意味する。全SDF版は変化方向をほぼ正しく捉えた一方、振幅は約0.34–0.43に留まった。

## 正しい処理効果の整理

### v38 — 正式baselineとして残す

shared single-coil encoderとtrain-only 5-mode補正により、v37の平均gain 0.411から0.429へ+0.018改善した。絶対L2はほぼ不変で効果は小さいが、後期版で最大の構造応答振幅を再現した。過去版の最終点予測baselineとして妥当である。

### v39A/B — source経路の診断には有効、予測器には不採用

v39Aはanchorを0.951%へ改善したがgainは0.402へ低下した。v39Bはanchorを0.540%まで改善した一方、gainは0.341まで低下した。したがって、raw SDF/vacuum bypassを消すほど未知高さ応答が改善するという仮説は再現しない。良いanchor fitを構造学習成功と解釈してはならない。

### v40-P — 不採用

geometry-pathを追加しても平均gainは0.415、平均L2は2.641%でv38を下回った。教師にない方向を高容量pathで生成できるという効果は確認できない。

### v40-G — 表現部品だけを残す

local-frameは平均L2を2.357%へ改善し、過去版で最良だった。しかしgainは0.418でv38を超えず、anchorも悪化した。coil-local座標・解析場は有用だが、v40-G headを正式予測器として採用する根拠はない。

### v41-K1/CVJ — 不確かさ診断だけを残す

anchorを厳密保持したが、平均gainは0.419/0.417でv38未満だった。一次・二次kernelとcondition gateの複雑化は、旧教師の個別高さmode rank 0を解消しない。null-space/coverageを警告する考え方は残すが、予測headは停止する。

## 過去版から正式版へ残す最小要素

1. per-coil objectを同じencoderで処理し、順序不変に集約する。
2. SDFだけでなく解析的Aphi/Br/Bzを構造carrierとして使う。
3. UNOへfull-grid位置情報をlate connectionする。
4. absolute fieldとmatched structural responseを別loss・別KPIで扱う。
5. train-only統計、構造単位split、3 seed、coverage/abstentionを固定する。

v39–v41の専用bottleneck、path積分、Volterra headは持ち込まない。追加データが識別情報を与えた状態で、最小構成を最初から公平に学習し直す。

