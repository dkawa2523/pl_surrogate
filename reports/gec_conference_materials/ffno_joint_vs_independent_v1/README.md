# GEC-CCP FFNO：4物理量同時学習と独立学習の比較

## 結論

**このseed・同一FFNO幅の条件では、純粋な予測精度は4物理量の独立学習が優位です。**
固定13 testケースのrRMSEと勾配誤差は全4物理量で改善し、paired bootstrap 95% CIもすべて0未満でした。
したがって、計算費用を許容して各場の最小誤差を優先するなら独立モデルを選びます。

ただし、**現行の同時学習が物理量間関係を一貫して良く学習した、とは本結果からは言えません。**
独立モデルは密度差 `(ni-ne)` を有意に改善し、空間ペア相関と密度比は差が不確定でした。
同時学習はcase間の平均場相関を点推定では良く保持しますが、bootstrapで頑健性を確認した値を下表に示します。

運用上は、Jointが約1/4の総parameter、1 checkpoint、1 forwardで4場を返すため、
学会採用モデルを軽量・一貫した多場surrogateとして維持する合理性があります。精度と共有の両立には、
共有trunk＋物理量別head、および準中性・Poisson等の明示的cross-field lossを次の候補とします。

## 物理量別精度（固定13 testケースのcase-macro平均）

| 物理量 | Joint rRMSE | Independent rRMSE | 変化 | Joint gradient | Independent gradient | 変化 |
|---|---:|---:|---:|---:|---:|---:|
| ne | 1.81% | 1.43% | -0.38% | 13.91% | 11.22% | -2.70% |
| ni | 1.80% | 1.41% | -0.39% | 16.74% | 13.52% | -3.22% |
| Te | 2.58% | 2.19% | -0.39% | 13.36% | 12.09% | -1.27% |
| phi | 1.17% | 1.09% | -0.08% | 5.13% | 4.79% | -0.34% |

変化は `Independent - Joint`。負なら独立学習が改善、正なら同時学習が改善。
95% CIとケース別値は `field_metric_summary.csv` と `case_field_metrics.csv` に保存した。
4物理量の単純平均ではrRMSEが1.84%から1.53%（16.9%相対改善）、
勾配誤差が12.29%から10.40%（15.3%相対改善）となった。

## 空間分布・ピーク位置

| 物理量 | Joint 空間相関 | Independent 空間相関 | Joint peak位置誤差 [mm] | Independent peak位置誤差 [mm] |
|---|---:|---:|---:|---:|
| ne | 0.999721 | 0.999856 | 1.70 | 1.09 |
| ni | 0.999705 | 0.999849 | 1.33 | 1.15 |
| Te | 0.999287 | 0.999434 | 0.84 | 2.30 |
| phi | 0.999857 | 0.999869 | 5.56 | 2.77 |

空間相関はne・ni・TeでIndependentが有意に改善し、phiは差が不確定。
peak位置はne・phiでIndependentが改善、niは差が不確定、TeはIndependent平均が悪化したが
95% CIは0をまたぎ、中央値は両者とも約0.5 mmだった。場全体の形状改善と局所peak位置は分けて解釈する。

## 物理量間関係

| 指標（小さいほど良い） | Joint | Independent | Independent - Joint |
|---|---:|---:|---:|
| spatial_pair_correlation_mae | 0.00280724 | 0.00250128 | -0.000305965 |
| density_difference_nrmse | 0.0131762 | 0.00846832 | -0.00470786 |
| density_log10_ratio_rmse | 1.49652 | 1.39171 | -0.104805 |
| cross_case_mean_field_correlation_mae | 0.00553511 | 0.00763079 | 0.00209568 |

`density_difference_nrmse` は `(ni-ne)` の予測誤差を真値密度スケールで正規化した値、
`density_log10_ratio_rmse` は `log10(ni/ne)` の空間RMSE。相関指標は全6物理量ペアを対象とする。

## 計算資源

- Joint: 2,411,824 parameters、学習 15.0 min、1 checkpoint。
- Independent合計: 9,646,132 parameters (4.00×)、学習 43.0 min、4 checkpoints。
- 同一幅・同一層数を各物理量へ与えた比較なので、Independent側はシステム全体で約4倍のモデル容量を持つ。

## 論理的に1モデルで学習する利点

1. 4物理量に共通する条件依存性・境界形状・低周波空間構造を共有trunkで再利用できる。
2. 小規模データ（Train 54）では関連タスクが暗黙の正則化となり、単一物理量への過適合を抑えやすい。
3. 同じlatent表現から同時に出力するため、別々のcheckpointを組み合わせるより物理量間の位相・ピーク位置を揃えやすい。
4. 学習・保存・配布・バージョン管理が1本で済み、推論も1 forwardで4場を得られる。
5. 最適化やデータ同化で複数物理量を同時に目的・制約へ使う場合、同一入力・同一モデル版の整合した出力を保証しやすい。
6. 将来、Poisson・準中性・エネルギー結合などのcross-field lossを追加できる土台になる。独立モデルではこのlossを直接伝播できない。

注意：現行Joint lossは物理量別supervised lossの重み付き和で、cross-field物理拘束を明示していない。
したがって『1モデルなら自動的に物理法則を満たす』とは言えず、関係性の優位性は上記実測指標で判断する。

## 図

- [精度要約](accuracy_summary.png)
- [採用ケースの空間分布](spatial_adopted_case.png)
- [物理量間相関](cross_case_correlation.png)

## 条件

- GEC-CCP 78条件、Train/Validation/Test = 54/11/13。
- seed 412、同一split、同一前処理、同一FFNO（modes 16, width 96, 4 layers）。
- 最大220 epoch、validation-only checkpoint選択、同じspatial Huber loss。
- 変更点は出力数と物理量別validation重みのみ。testは最終評価だけに使用。
- 単一training seedの比較であり、seed不確実性は含まない。
