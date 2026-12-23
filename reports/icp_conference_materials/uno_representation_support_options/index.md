# ICP UNO Dimension / SDF：表現範囲・学習支持範囲の説明図案

DimensionとSDFの違いを、`記述可能性`、`学習支持範囲`、`予測精度の検証状態`に分けて説明するための比較用図版です。
正式採用前の方向性検討用であり、既存の正式採用図は置き換えていません。

## 図案一覧

| ID | 図 | この図で伝えること | この図だけでは言えないこと |
|---|---|---|---|
| 01 | [入力情報の保持と欠落](01_input_information_contract.png) | SDFは、寸法変数として未定義の構造差も異なる空間入力として保持する。 | 柔軟構造が学習分布内、または高精度であること。 |
| 02 | [周辺入力範囲と構造支持範囲](02_marginal_range_vs_structural_support.png) | 共通7変数はtrain周辺範囲内だが、間隔差・高さ差・サイズ差は学習支持外。 | 多変量同時分布内、またはSDF全体が内挿であること。 |
| 03 | [局所部品の既知性と全体配置の新規性](03_local_components_vs_global_layout.png) | 候補の各コイルはtrainの位置・高さ・サイズ範囲内だが、その組合せは新しい。 | UNOが個別部品を独立学習したこと、または全体構造が分布内であること。 |
| 04 | [採用候補と最近傍train SDF](04_candidate_vs_nearest_training_sdf.png) | 局所SDFモチーフを再利用しながら、全体配置は最近傍train構造と異なる。 | 校正済みOOD判定、UNO内部表現での近さ、またはICP精度。 |
| 05 | [エビデンス境界と検証状態](05_evidence_boundary_and_validation_status.png) | 表現能力とサロゲート推論は確認済みだが、柔軟構造の物理精度は未検証。 | ICP検証前の物理的優位性。 |

## 推奨する使い分け

- 最初に直感を伝える：図01
- 現行データに即して内挿／外挿を説明する：図02
- 『局所部品は既知、全体配置は新規』を説明する：図03
- 実際のSDF差を見せる：図04
- 発表上の主張境界を明確にする：図05

## 根拠データ

- `input_support_ranges.csv`: 共通入力7変数のtrain範囲と採用候補
- `structural_novelty.csv`: 間隔・高さ・サイズの構造自由度
- `candidate_coil_component_coverage.csv`: 候補コイル単位の周辺範囲判定
- `sdf_nearest_training_structures.csv`: 同一コイル数train構造とのSDF/source比較距離
- `metadata.json`: 入力、式、生成物、解釈境界

## 解釈上の必須注意

- SDFが構造を記述できることと、その構造が学習分布内であることは別です。
- `part_sdf_union`はコイル和集合であり、個別コイルIDを保持していません。
- 図04の最近傍距離は比較用であり、校正済みOOD確率ではありません。
- 柔軟配置候補の高忠実度ICP検証は未完了です。

## 再生成

```powershell
$env:PYTHONPATH='src'
.\.venv-torch\Scripts\python.exe experiments\conference\scripts\plot_icp_uno_representation_support_options.py
```
