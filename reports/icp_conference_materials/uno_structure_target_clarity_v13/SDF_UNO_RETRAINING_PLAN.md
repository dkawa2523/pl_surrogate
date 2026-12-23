# SDF-UNO左寄り構造応答の精度改善計画

## 技術要約

現行SDF-UNOは構造入力を識別して非ゼロ応答を返すが、中央コイル左寄りケースのBohmフラックス変化を再現できていない。構造変化誤差はseed 411/823/1237で122.1%/120.6%/109.3%、固定3-seed ensembleでも116.7%であり、無応答基準100%を全て上回る。したがってseed固有の失敗ではなく、現行学習仕様に共通する系統誤差と判断する。

最優先施策は、既存教師データのみを用いた次の2本である。

1. 既存の `Aphi_real`, `Aphi_imag`, `P_abs` を補助教師または中間場として利用し、`SDF → 電磁場・吸収電力 → プラズマ場` の構造応答経路を明示する。
2. 最終評価対象と一致するwafer-near Bohmフラックス損失を追加し、現在0になっている学習時の勾配・多尺度損失も小さい重みで有効化する。

これらは個別コイル移動のCOMSOL教師ケースを追加せず、現行359ケースとstructure-holdout splitを維持して実施できる。

## 現行モデルで確認された問題

### 左寄り不一致はseed変更では解消しない

構造変化誤差は、予測変化とCOMSOL変化の相対L2誤差である。100%は「等間隔予測をそのまま使う」無応答モデルと同じ誤差、100%未満は無応答より改善、100%超は無応答より悪いことを表す。

| checkpoint | 左寄り | 右寄り |
|---|---:|---:|
| seed 411 | 122.1% | 69.8% |
| seed 823 | 120.6% | 65.2% |
| seed 1237 | 109.3% | 80.6% |
| 固定3-seed平均 | 116.7% | 71.1% |

全seedが左寄りで失敗し、右寄りでは改善している。この方向依存性は、個別コイル移動に対する局所的な構造応答が現行学習データから十分に同定されていないことを示唆する。

### 学習目的と発表で評価する量が一致していない

現行モデルは `ne`, `ni`, `Te`, `phi` の全プラズマ領域Huber損失を最適化する。Bohmフラックスは推論後に導出されるだけで、学習対象ではない。また、validation checkpoint選択は勾配係数0.1・多尺度係数0.05を含む空間指標だが、教師損失の `gradient_weight` と `multiscale_weight` はいずれも0である。

このため、全領域の絶対場を良く合わせる方向には学習できても、wafer近傍の径方向分布や構造変更による小さな差分を優先する圧力が弱い。

### 既存の電磁場教師を使用していない

現行datasetには `Aphi_real`, `Aphi_imag`, `P_abs` が保存されているが、現行SDF-UNOの教師は `ne`, `ni`, `Te`, `phi` の4場だけである。したがって、コイル移動によって最初に変化する電磁場・吸収電力を経由せず、SDFからプラズマ場を直接回帰している。

### 現行構造被覆の限界

学習splitは287ケース、48構造で、コイル数2/3/4/5/6の構造数は10/10/10/9/9とほぼ均衡している。一方、元構造は共通サイズ・共通高さ・規則配置であり、個別中央コイル移動は含まれない。SDF距離が既存構造に近いことは入力表現上の近さであり、その方向の物理微分が学習済みであることを保証しない。

## 優先順位付き再学習施策

### 優先度1：Bohm目的整合型SDF-UNO

既存の4場損失に、予測 `ni`, `Te` から微分可能に計算したwafer-near Bohmフラックスの20-bin profile損失を追加する。

推奨目的関数は次である。

```text
L = L_field
  + lambda_bohm * L_huber(Gamma_pred, Gamma_true)
  + lambda_radial * L_huber(dGamma_pred/dr, dGamma_true/dr)
  + lambda_grad * L_field_gradient
  + lambda_ms * L_field_multiscale
```

最初のscreening値は `lambda_bohm=0.25`, `lambda_radial=0.05`, `lambda_grad=0.05`, `lambda_ms=0.02` とし、各項をtrain-only統計で正規化する。絶対値ではなく各損失項の初期勾配ノルムも保存し、一項だけが支配しないことを確認する。

### 優先度2：既存EM/Pabs教師を使う因果型学習

次の2案を比較する。

- 軽量案：UNO共有backboneから7場を同時予測し、`Aphi_real`, `Aphi_imag`, `P_abs` を低重み補助教師として加える。
- 本命案：Stage Aで `SDF, pp, pp0 → Aphi_real, Aphi_imag, P_abs`、Stage Bで `SDF, pp, pp0, predicted EM/Pabs → ne, ni, Te, phi` を学習する2段構成にする。

本命案は現行response-scale density headをStage Bに残せるため、既存の密度正値性・charge imbalance制約を維持しながら、構造変更の伝達経路を明示できる。

### 優先度3：ギャップ情報を失いにくい構造チャネル

union SDFと短距離の `part_source_mean` に加え、既存part maskから教師不要で生成できる次を入力候補とする。

- `part_sdf_second`
- `part_gap_proxy`
- `solid_proximity`

特に `part_gap_proxy` は、左側の狭いコイル間隔と右側の広い間隔をencoder縮小後も明示しやすい。per-coil slot SDFは順序依存になるため、最初の候補にはしない。

### 優先度4：出力解像度を上げる

現行UNOはnative scale 4のquarter-grid応答を固定補間している。`native_scale=2` を比較し、wafer近傍とコイル間ギャップの局所応答が改善するか確認する。計算量増加があるため、損失・因果head・gap channelの後に試す。

### 優先度5：運転条件と構造残差を分離する

全359ケースで `pp, pp0` の組はほぼ一意であり、同一運転条件を異なる構造へ完全にcrossしたデータではない。必要ならcondition-only baselineをcross-fitし、残差場をSDF branchで学習する二成分モデルを試す。ただし疑似的に条件が近いケースを差分教師にする方法は条件差の混入リスクがあるため、上記4施策より後に置く。

## 実験計画

### Screening

同一の359ケース、structure-holdout split seed 51、training seed 411、20 epochで次を比較する。

| ID | 変更内容 | 目的 |
|---|---|---|
| R0 | 現行設定の再現 | 基準 |
| R1 | Bohm profile + radial-gradient loss | 発表対象へ直接整合 |
| R2 | R1 + field gradient/multiscale | 空間形状の改善 |
| R3 | R2 + EM/Pabs補助教師 | 構造応答の因果表現 |
| R4 | R2 + 2段EM/Pabsモデル | 因果経路の明示 |
| R5 | R4 + gap channels | 不等間隔の保持 |
| R6 | R5 + native scale 2 | 局所解像度の改善 |

選択には既存の左・右COMSOLケースを使わない。structure-holdout validationの全場指標、wafer Bohm profile誤差、3 seed安定性を事前に定義した重みで用いる。

### Final training

screening winnerをseed 411/823/1237、120 epochで再学習する。学習後に一度だけ左・右COMSOLケースを開封して評価する。

### 採用条件

- 左右両方で構造変化誤差100%未満。
- 望ましい目標は左右とも70%以下。
- 左右のabsolute Bohm profile errorは10%以下を目標とする。
- 3 seedのうち少なくとも2 seedと固定ensembleで同じ合否判定になる。
- 現行structure-holdout surrogate quality scoreを5%以上悪化させない。
- COMSOL geometryとSDF raster IoU=1.0、および既存anchor再現QAを維持する。

## 比較公平性

学会で「入力表現だけの違い」を主張する比較では、Dimension/SDFのdataset、split、seed、epoch、backbone、Bohm loss、EM/Pabs補助損失を揃える。SDFだけにgap channelや2段因果モデルを追加した結果は「精度最大化SDFモデル」として別枠にし、純粋なDimension対SDF表現比較には使わない。

## 行ってはいけない施策

- 移動したSDFへ元の等間隔COMSOL場を教師として付与するaugmentation。構造変化に不変であることを強制し、現在の問題を悪化させる。
- 左右COMSOLケースを繰り返し見てseedやhyperparameterを選ぶこと。2ケースがvalidation化し、未知構造精度の根拠を失う。
- SDF最近傍距離だけで物理精度を保証すること。入力距離は局所応答の方向・大きさを保証しない。
- 左右対称や単調応答を損失で強制すること。軸対称座標では半径方向の内向き・外向き移動は物理的に対称ではない。

## 限界と未解決点

個別コイル移動の教師を追加しない限り、その方向の物理応答はデータから一意に同定されない可能性が残る。上記再学習で左ケースを改善できても、広い自由構造空間全体の精度保証にはならない。学会では、表現可能性・非ゼロ応答・COMSOLで確認された物理精度を分離して報告する。

