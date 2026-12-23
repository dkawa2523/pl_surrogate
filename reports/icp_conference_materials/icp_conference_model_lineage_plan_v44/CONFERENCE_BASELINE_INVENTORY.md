# ICP学会正式UNOを基準としたモデル棚卸し

作成日: 2026-08-30 JST  
状態: 設計・保存成果物の監査のみ。学習、推論、再評価、COMSOL計算は実行していない。

## 結論

次の学習・評価の基準はv38ではなく、ICP学会正式採用資料が指定するtraining seed 1237のDimension-UNO / SDF-UNOペアである。

- Dimension: `runs/icp_axisymmetric_operator_case_v1/final/dimension/u_no/seed_1237`
- SDF: `runs/icp_axisymmetric_operator_case_v1/final/union_sdf/u_no/seed_1237`

`README_ICP.md`のU-Net v4は、このUNOペアが使うSDF/source入力、密度response head、coarse response、軸対称境界、loss設計の基盤である。v38は正式モデルではなく、後に実施した高さ変化development stressに対する後期系列の点予測baselineである。

## 1. 証拠の優先順位

設定や数値が食い違う場合は、次の順に採用する。

1. `ADOPTED_MATERIALS.md`と各正式採用入口
2. 対象runの`resolved_config.yaml`
3. checkpointの`meta.json`
4. protocol固有の`preprocessing/split/split_structure_holdout_v1.json`
5. evaluation CSVと正式図metadata
6. 後続の説明資料・レトロスペクティブ

この順序により、トップレベルmanifestの汎用split、U-Netから継承された名称、後期development版の「current baseline」という表現に引きずられない。

## 2. 学会正式UNOペア

| 項目 | Dimension-UNO | SDF-UNO |
|---|---|---|
| checkpoint | seed 1237 | seed 1237 |
| 実装 | `u_no`, `uno_lite_v1` | `u_no`, `uno_lite_v1` |
| 構造holdout | 287 / 36 / 36 | 287 / 36 / 36 |
| scalar条件 | `llcoil, rrc, nncoil, rrce, zzc, pp, pp0` | `pp, pp0` |
| 空間入力 | `x,y,mask_plasma,distance_signed,distance_any` | 左記 + `part_sdf_union,part_source_mean` |
| geometry provider | fixed | parametric parts |
| 出力 | `ne,ni,Te,phi` | `ne,ni,Te,phi` |
| UNO | modes 16, width 64, 5 layers | 同左 |
| native response | 1/4格子 + fixed bilinear | 同左 |
| r=0境界 | axisymmetric Neumann reflection | 同左 |
| density head | positive common amplitude + shape + bounded imbalance | 同左 |
| 学習loss | plasma-only Huber + density shape/inventory | 同左 |
| epochs / batch | 120 / 16 | 120 / 16 |
| optimizer | AdamW, lr 3e-4, wd 1e-4, cosine | 同左 |
| 採用epoch | 97 | 102 |
| 4物性平均relative RMSE | 5.5585% | 4.6500% |

重要なのは、比較対象が「7 scalar対2 scalar」ではないことである。Dimensionは7 scalar条件と5空間channel、SDFは2 scalar条件と7空間channelをUNOへ入れる。構造情報をscalarで渡すか空間場で渡すかが差分である。

## 3. 正式結果から言えること・言えないこと

### 言えること

- 共通36件の未学習構造testでは、UNOの4物性平均relative RMSEはSDFの方が低かった。
- 同じ比較でSDF効果はarchitecture依存だった。FFNOとUNOではSDF、U-Net系とCNOではDimensionが低誤差だった。
- SDFは、学習時に定義した5つの共通寸法変数だけでは区別できない不等間隔、個別サイズ、個別高さを異なる空間入力として記述できる。

### 言えないこと

- SDFがすべてのmodel family、すべての物理量、すべての構造で高精度とは言えない。
- SDF入力が異なること、train入力に近いことだけでCOMSOL精度を保証できない。
- 学会採用最適化の5.118%はCOMSOL真値ではなくsurrogate予測である。
- 学会採用最適化はSDF側が8倍のglobal trialを使ったため、等計算費用の優位性を示さない。

## 4. v38以前の検証を正式モデルから読み直す

### v1-v13: 表現と精度を分離した段階

- v1-v8は「入力可能・応答する」と「正確」を分離した。
- v9-v10のCOMSOL左右比較は、右移動ではSDFが良く、左移動ではDimensionが良い反例を示した。
- v11-v13はanchor絶対精度を除いたstructural delta評価を導入し、Dimensionの差分が平坦なのは絶対profileが平坦だからではなく、3構造が同じDimension入力へ衝突するためだと確定した。

### v14-v28: lossや磁場targetだけでは不足と判明

- Bohm loss、condition residual、磁場targetは絶対精度を改善しても、左/高さの構造差分を安定して回復しなかった。
- v15で既存359ケースに個別高さ・個別サイズ・不等間隔teacherが0、同一運転条件での構造crossがないことを確認した。
- v25-R2以降、解析EM fieldを構造から下流応答へ運ぶcarrierとして使う方向は有効だった。

### v29-v38: 局所object表現で方向は回復、振幅はplateau

- v29のper-coil SDF + full-field EM carrierは左右半径移動の応答方向と振幅を大幅に改善した。
- v31-v34では個別高さの方向は約0.99で合ったが、振幅はCOMSOLの約0.4に留まった。
- v35-v38のquery、pair interaction、shared object、low-rank correctionは後期最大gainをv38の約0.429まで上げたが、teacherにない高さJacobianを完全には同定できなかった。

### v39-v41: 複雑化の停止条件を得た段階

- exact source bottleneck、geometry path、local Green、Volterra/Jacobianはいずれもv38の高さ応答gainを超えなかった。
- 結論は「構造modelが足りない」より「旧教師だけでは対象の構造差分Jacobianが識別できない」である。
- よって新データでは、v38以降の複雑なheadをそのまま積み上げず、正式UNOへ識別可能な構造入力とmatched structural supervisionだけを戻すのが筋が良い。

## 5. 現時点で残す機能

### 正式baselineへそのまま残す

- UNO-lite candidate 2: modes 16, width 64, 5 layers
- 1/4 native response + fixed bilinear
- axisymmetric Neumann reflection at r=0
- positive/quasi-neutral density response head
- physical-linear, plasma-only train scaler
- density shape + inventory loss
- structure-group split、train-only scaling、validation-only checkpoint selection
- SDFのunion SDF + count-neutral mean source contract

### 新データで一度だけ検証する改良

- per-coil SDFをshared encoderで処理し、コイル番号ではなくobjectとして集約
- 解析的unit-current Aphi/Br/Bzを構造carrierとして入力
- 同一operationの構造pairを使うmatched delta loss
- absolute fieldとstructural deltaを別KPIで選抜

### 正式版へ持ち込まない

- v38のfrozen base + POD correctionを既定にすること
- v39-v41のstrict bottleneck、path integration、Volterra/CVJ head
- 外部developmentケースに合わせたgain係数やpost-hoc calibration
- Br/Bzをlegacyケースへゼロ埋めして共通教師targetにすること
- testを見ながらarchitecture、loss weight、seedを選ぶこと

## 6. 完全な台帳

各モデル、図、改良、結果、採否、再開条件は[MODEL_FEATURE_REGISTRY.csv](MODEL_FEATURE_REGISTRY.csv)に整理した。資料間の不一致は[SOURCE_CONFLICT_AUDIT.csv](SOURCE_CONFLICT_AUDIT.csv)に分離した。

