# GEC-CCP 目的変数前処理アブレーション

## 実験の問い

同じ54学習ケース、11検証ケース、13テストケース、同じモデル設定・乱数seedで、目的変数の変換だけを変更したとき、未知条件の物理場予測がどう変わるかを比較した。スケーラは学習ケースだけでfitし、checkpointは検証ケースだけで選択した。

## 前処理

- Linear: ne, ni, Te, phiを物理空間のままz-score標準化。
- Density log: ne, niをlog10(max(n, 1e8))に変換してからz-score。
- Te log: Teだけをlog1p変換してからz-score。
- Phi signed-log: phiだけをsign(phi) log1p(|phi|)に変換してからz-score。
- Physics hybrid: 密度log、Te log1p、phi signed-logを同時適用。

## 図の読み方

1. `target_distribution_transform_effect`: 学習データの分布が物理量別変換でどう圧縮・対称化されるか。変換を検討する理由を示す記述統計であり、予測改善の証明ではない。
2. `00_conference_summary`: 4物理量の中央値誤差の幾何平均。低いほど総合的に良い。ただし最終判断は物理量別に行う。
3. `01_physical_field_error_heatmap`: テスト13ケースの物理単位相対L2誤差中央値。赤枠が各モデル・各物理量の最小値。主結果。
4. `02_error_ratio_to_linear`: 線形標準化を100%とした誤差比。100%未満なら改善、100%超なら悪化。変換の因果的な効果を読みやすくした図。
5. `03_median_and_p90_robustness`: 線形と最良の非線形候補を比較。点が典型ケース（中央値）、上ヒゲが難しいケース（90 percentile）。中央値だけ良くても、ヒゲが伸びれば頑健とは言えない。
6. `04_gradient_and_positivity_checks`: 左は空間勾配の再現、右は本来正である量の負値率。点ごとの誤差とは独立した物理的チェック。
7. `05_three_seed_confirmation`: seed 412で選んだ非線形候補を線形基準と3 seedで対比較。灰色が各seed、色付き菱形が平均±標準偏差。詳細表は [seed_confirmation.md](seed_confirmation.md)。

## 数値上の結果

- FFNO: 総合最小は **Te log** (1.60%; 線形比 92.3%, 誤差低減 7.7%)。
- POD-DeepONet: 総合最小は **Te log** (1.87%; 線形比 85.3%, 誤差低減 14.7%)。
- DenseMLP: 総合最小は **Linear** (4.35%; 線形比 100.0%, 誤差低減 0.0%)。

物理量ごとの最小前処理:

| Model | ne | ni | Te | phi |
|---|---:|---:|---:|---:|
| FFNO | Te log (1.56%) | Te log (1.71%) | Te log (2.21%) | Te log (1.12%) |
| POD-DeepONet | Physics hybrid (1.18%) | Physics hybrid (1.03%) | Physics hybrid (2.78%) | Te log (1.30%) |
| DenseMLP | Physics hybrid (3.07%) | Physics hybrid (3.05%) | Physics hybrid (5.47%) | Linear (3.44%) |

## 解釈上の注意

- 異なる変換では学習ロスの尺度が変わるため、raw lossの大小は比較していない。全比較はinverse transform後の物理単位で行った。
- 分布の歪度が小さくなることは最適化を助ける可能性を示すだけで、精度改善を保証しない。実際に同じ変換でもモデルごとに結果が異なる。
- 総合最小前処理はテスト結果を用いた事後的要約であり、新しいモデル選択ルールではない。実運用の選択には独立検証またはnested validationが必要。
- 全5前処理のスクリーニングはseed 412。そこで選んだ最良の非線形候補はseed 823/1237でも線形基準と対比較し、`05_three_seed_confirmation`に各seed点と平均±標準偏差を示す。
- 相対L2誤差は場全体の形と振幅、勾配誤差はシース・境界付近を含む空間構造、負値率は物理妥当性をそれぞれ別に評価する。

## 再現

```powershell
python scripts/run_gec_ccp_target_preprocessing_ablation.py --force
python scripts/plot_gec_ccp_target_preprocessing_ablation.py
python scripts/plot_gec_ccp_target_distribution_effect.py
python scripts/plot_gec_ccp_target_preprocessing_seed_confirmation.py
```
