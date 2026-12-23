# ICP学会正式UNOから始める次期学習・評価計画

状態: 計画のみ。ここに記載した学習、推論、最適化、COMSOL検証は未実行。

## 1. 判断

正式研究の主軸は次の3段階に限定する。

1. **C-DIM**: 学会正式Dimension-UNOの完全な継続baseline
2. **C-SDF**: 学会正式SDF-UNOの完全な継続baseline
3. **SDF-R**: C-SDFに、過去検証で有効だった局所構造carrierと新しいmatched structural supervisionだけを追加した候補

さらに、SDF優位が「SDFそのもの」か「Dimension側に個別coil変数がないため」かを切り分けるため、**DIM-X**を一度限りの科学的監査として置く。DIM-Xは正式主図のbaselineではなく、主張の境界を決める対照である。

## 2. モデル定義

| ID | 役割 | 入力 | backbone / head | 学習対象 |
|---|---|---|---|---|
| C-DIM | 学会継続baseline | 旧7 scalar + 5 static fields | 正式UNO-lite + 正式response head | 4 plasma fields |
| C-SDF | 学会継続baseline | `pp,pp0` + union SDF + mean source + 5 static fields | C-DIMと同一 | 4 plasma fields |
| SDF-R0 | 入力改良ablation | per-coil SDF shared encoding + analytic unit Aphi/Br/Bz + static fields | 正式UNO trunk/headを維持 | 4 plasma fields、旧loss |
| SDF-R1 | 最終候補 | SDF-R0と同じ | 同左 | 4 plasma fields + matched structural delta loss |
| DIM-X | 一度限りの強対照 | radial orderでcanonical化した最大6 coilの`[active,r,z,width,height]` | 正式UNO trunk/head、scalar token projectorのみ | SDF-R1と同じcaseと主target |

DIM-Xを置く理由は、490/600のv43ケースがlegacy Dimension manifoldで正確に表せないためである。これを省くと、SDFの精度向上が空間表現によるものか、単に追加自由度を入力へ渡したためかを区別できない。

## 3. データとsplit

### 3.1 主データ

- legacy ignited: 359ケース、287 / 36 / 36
- v43 ignited: 598ケース、398 / 100 / 100
- combined: 957ケース、685 / 136 / 136
- off-state: legacy 1件 + v43 2件を別監査

### 3.2 v43の役割

- G1+G2: train
- G3: validation。architecture、loss有無、checkpoint、coverage thresholdをここで固定
- G4: sealed test。最後に一度だけ開き、その後はモデルを変更しない

同一layoutの5 operationをsplit間に分けない。構造family、coil count、operationの集約はcase-macroではなく、まずlayout/familyでmacro化してから全体平均する。

### 3.3 target契約

正式主targetは学会版を維持し、`ne,ni,Te,phi`とする。`Aphi_real,Aphi_imag,P_abs`は全957ケースに共通なので補助監査または弱いauxiliary lossへ使える。`Br_mag,Bz_mag`はv43のみなので、主957ケースlossへ混ぜない。

## 4. 学習手順

### Phase 0: frozen baseline監査

新規学習前に、既存seed1237のC-DIM/C-SDFについて次だけ確認する。

- resolved configとcheckpoint metaのhash/主要設定
- structure-holdout split 287/36/36
- selected epoch 97/102
- 4物性平均relative RMSE 5.5585%/4.6500%

これは新しいモデル選択ではなく、学会結果との連続性確認である。

### Phase 1: conference continuity training

C-DIMとC-SDFをcombined 957で、正式UNO設定のまま3 seed（411, 823, 1237）学習する。次を変更しない。

- modes 16、width 64、5 layers
- native scale 4、padding 2、axisymmetric Neumann
- shared output head、density response adapter
- physical-linear z-score、plasma-only fit、clipなし
- density shape+inventory、point Huber
- AdamW、lr 3e-4、wd 1e-4、120 epochs、batch 16

C-DIMの全v43評価は二つに分ける。

1. exact-representable subset: 旧Dimension manifold内の精度
2. all-layout collision audit: 同じ入力へ異なる構造が衝突することによる情報限界

2を通常の「未知構造精度」と呼ばない。

### Phase 2: 一つだけの構造改良screen

seed 411のG3でSDF-R0とSDF-R1だけを比較する。多数のhidden幅、POD rank、loss weight sweepは行わない。

- SDF-R0: per-coil/EM入力の効果
- SDF-R1: matched delta supervisionの追加効果

R1が事前gateを満たした場合だけ3 seed 120 epochへ進める。満たさない場合はC-SDFを正式SDFモデルとして維持する。

### Phase 3: DIM-X監査

SDF-R1がC-SDFを上回った場合だけDIM-Xを1構成・3 seedで学習する。DIM-Xはvariable countをactive maskで表し、radial order以外の人為的なcoil IDを与えない。これでSDF-R1と同じ構造情報量を持つ強いDimension対照になる。

## 5. loss

### 5.1 正式absolute loss

学会版を維持する。

- `ne,ni`: shape + inventory
- `Te,phi`: pointwise Huber
- plasma-only、sample-mean、4 target equal weights

### 5.2 matched structural delta loss

同一operationで構造だけが異なるpairについて、anchorとの差分を監督する。

\[
\Delta y_{ab}=y(G_b,p)-y(G_a,p)
\]

\[
L_{\Delta}=Huber\left(
\frac{\Delta \hat y_{ab}-\Delta y_{ab}}
{RMS_{train}(\Delta y)+\epsilon}
\right)
\]

pairはtrain内だけで生成し、operationを一致させる。高さ、幅、半径移動、coupled interactionを同じlossへ入れるが、familyごとにmacro化してcase数の多いfamilyが支配しないようにする。

Bohm profileは`ni,Te`から同じ既存式で導出し、validation KPIへ必ず含める。学習lossへ追加する場合は、SDF-R1の一構成内で固定し、別のtarget-specific系列を増やさない。

## 6. 評価指標

複雑な一つのscoreへ潰さず、次の4階層を分けて示す。

### A. 絶対場精度

- 各物理量のcase-macro physical relative L2: median / p90 / worst
- 4物性平均
- density inventory error
- seed間spread

### B. 構造変化精度

1. **delta error**

   \[
   E_{\Delta}=\frac{\|\Delta\hat y-\Delta y\|_2}{\|\Delta y\|_2}
   \]

   0が完全一致、1が無応答baseline。

2. **response gain**

   \[
   G=\frac{\|\Delta\hat y\|_2}{\|\Delta y\|_2}
   \]

   1が正しい振幅、0が平坦。

3. **direction cosine**

   正負・空間方向が合うかを示す。振幅とは別に報告する。

`ne,ni,Te,phi`、wafer Bohm profileについてfamily-macroで計算する。COMSOL変化が小さいpairは優位性判定から除外せず、別のlow-signal層として表示する。

### C. Bohm/QoI精度

- wafer profile relative L2
- Dmax絶対誤差（percentage point）
- mean Bohm flux相対誤差
- mean density feasibilityの誤分類率

### D. 最適化精度

- sealed G4 pool内のoffline regret
- surrogate上位k件のCOMSOL precision@k
- constraint violation count
- modelごとのCOMSOL検証後best Dmax
- same-budget trialとexpanded-budget trialを別表にする

## 7. 事前gate

### G3でSDF-R1をfull trainingへ進める条件

- structural delta error medianがC-SDFより20%以上低い
- response gainの`|G-1|`がC-SDFより小さく、direction cosineを悪化させない
- 4物性平均relative L2がC-SDFより相対10%以上悪化しない
- Bohm Dmax絶対誤差のmedianを悪化させない
- 改善方向が高さだけでなく、少なくとも3つのlayout familyで一致

### G4でSDF優位を主張する条件

- SDF-R1がC-DIMのexact subsetより、構造deltaとCOMSOL Dmaxの両方で良い
- SDF-R1がDIM-Xよりも構造delta errorまたはoffline regretで有意に良い
- 3 seedで改善方向が一致し、layout-paired bootstrap 95% intervalを報告
- low-support/constraint違反候補を除外した条件と、除外前条件を両方提示

DIM-Xと同等なら、結論は「SDF固有の精度優位」ではなく、「旧Dimension manifoldより広い構造を、一つの空間operatorへ自然に接続できる」とする。

## 8. 最適化計画

### Stage O1: sealed G4 offline selection

COMSOL真値があるG4候補を共通poolにし、各modelが選ぶtop-kの真値を比較する。これにより追加COMSOLなしでselection accuracyとregretを測れる。

- primary: 同じcandidate pool、同じforward-evaluation数
- secondary: model固有の表現可能pool全体
- C-DIM: exact-representable subsetと全入力collisionを分離
- C-SDF/SDF-R1/DIM-X: 全G4 pool

### Stage O2: equal-budget continuous optimization

全modelで同じcoil count、製造制約、process bounds、surrogate evaluation数、optimizer seedを用いる。SDFだけ8倍探索した学会採用結果は参考線として残すが、新しい公平比較の主値にしない。

### Stage O3: expanded-budget capability

設計次元に応じた追加探索はsecondaryとして実行し、equal-budget結果と混ぜない。

### Stage O4: COMSOL validation

各modelのtop候補、境界active候補、密度閾値近傍を同数だけ再計算する。最終結論はsurrogate DmaxではなくCOMSOL Dmaxとregretで出す。

## 9. 実装分離方針

- 既存正式runと正式資料は変更しない。
- 新config、run、reportは新しいversioned directoryへ出す。
- v38-v41のexperiment scriptをmainlineへ昇格させない。
- 既存の`run_icp_axisymmetric_operator_case_v1.py`、feature registry、`bohm_flux_core.py`を基盤にする。
- per-coil shared encoderとmatched pair samplerは独立moduleとして追加し、C-DIM/C-SDFのcode pathを変えない。
- G4 ID、metric定義、gateを学習開始前にmachine-readable manifestへ固定する。

## 10. 実行順

1. 学会seed1237 baseline contract監査
2. combined 957のfeature/pair contract監査
3. C-DIM / C-SDFの3 seed continuity training
4. seed411でSDF-R0 / R1の一度限りscreen
5. gate通過時だけSDF-R1を3 seed full training
6. gate通過時だけDIM-Xを一度実施
7. G4を一度だけunseal
8. offline regret
9. equal-budget continuous optimization
10. top候補のCOMSOL再解析

この順序なら、正式学会モデルとの連続性を保ちつつ、旧データで効果が確認できなかった複雑なheadを増やさず、新データが初めて可能にした構造差分学習だけを検証できる。

