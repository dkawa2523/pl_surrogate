# 追加seed確認

seed 412の全前処理スクリーニングで選んだ最良の非線形候補を、同じ固定データ分割のseed 823/1237でも線形標準化と対比較した。乱数seedだけを変更しており、モデル初期値・学習順序への依存性を確認する。

| Model | Candidate | 4-field error ratio, mean ± SD | Seed ratios | Verdict |
|---|---|---:|---:|---|
| FFNO | Te log | 94.5 ± 3.7% | 92.3%, 92.5%, 98.8% | mean below linear |
| POD-DeepONet | Te log | 96.0 ± 12.4% | 85.3%, 109.6%, 93.2% | mean below linear |
| DenseMLP | Physics hybrid | 186.0 ± 70.0% | 107.5%, 208.4%, 242.0% | mean above linear |

100%未満は線形より改善、100%超は悪化を表す。これは同じテストケースに対するpaired comparisonであり、データ分割の不確実性ではなく学習乱数への頑健性を評価している。
