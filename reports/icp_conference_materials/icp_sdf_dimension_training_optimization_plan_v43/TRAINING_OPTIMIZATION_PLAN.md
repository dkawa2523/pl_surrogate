# ICP SDF・寸法モデル正式学習／構造最適化評価計画 v43

## 最終判断

学会正式版の主モデルは、過去版をさらに複雑化した v39–v41 ではなく、**v29 の per-coil 空間・解析場入力と v38 の shared-object／低rank応答という実証済み要素を、UNO本体へ簡潔に組み込んだ SDF-F** とする。追加600ケースにより、旧359ケースで欠けていた個別コイルの位置・高さ・幅・不等間隔・複合変形と、同一運転条件での構造比較が教師として入ったためである。

正式比較は次の3本だけに絞る。

1. **D0 Dimension-manifold UNO** — 現行の等間隔・同一高さ・同一寸法の探索範囲を担当する正式baseline。
2. **D1 Explicit-dimension set UNO** — 各コイルの `r,z,width,height,active` を与える科学的対照。SDFの差が単に「変数を増やしたため」でないかを一度だけ検証する。
3. **SDF-F Per-coil SDF+EM UNO** — 自由配置・個別寸法・個別高さ・2–6コイルを扱う正式候補。

D1は比較の因果を明確にするための対照であり、新しい最適化方式として増殖させない。v39A/B、v40-P、v41-K1/CVJは再学習候補から外す。v40-Gは coil-local 表現の知見だけを SDF-F の入力設計へ残す。

## データを三つの役割に固定する

### 学習・選択・最終評価

| データ | train | validation | test | 用途 |
|---|---:|---:|---:|---|
| legacy ignited | 287 | 36 | 36 | 従来運転条件・規則構造の連続性 |
| v43 ignited | 398 | 100 | 100 | 個別・不規則構造と5運転点 |
| combined | 685 | 136 | 136 | 正式学習母集団 |

- v43は80/20/20構造（G1+G2/G3/G4）で固定し、同じ構造の5運転点を別splitへ分けない。
- G2 adaptive 20構造はG1 centerの情報だけで選択済みで、G3/G4を参照していない。
- off-state候補3件（legacy 1、v43 2）はignited回帰へ混ぜず、別のregime判定として報告する。
- scaler、PCA/POD、loss正規化、coverage閾値はtrainだけでfitする。
- G3でarchitecture、loss、checkpoint、最適化ルールを固定し、G4は最後に一度だけ開く。

### feature contract

正式な957ケース比較では、全ケースに共通する `ne, ni, Te, phi, Aphi_real, Aphi_imag, P_abs` と6個のpart SDFを使う。v43だけにある `Br_mag/Bz_mag` を957ケースの主lossへ混ぜない。磁場は次の二つに限定する。

- 全ケースで構造から決定できる解析的な単位電流 `Aphi/Br/Bz` を入力carrierとして使用する。
- COMSOLの `Aphi_real/Aphi_imag/P_abs` を全ケース共通の補助教師にする。

これにより、欠損チャネルのゼロ埋めやsource別lossという過度に複雑な正式実装を避ける。

## 表現範囲、教師範囲、検証範囲を混同しない

### 1. 記述可能範囲

v43の120構造中、現行Dimension manifoldで元構造を投影なしに表せるのは22構造（18.3%）、per-coil SDFは120構造（100%）である。Dimensionへ値を入力して推論を実行すること自体は可能だが、残り98構造は別の規則構造へ投影した入力であり、元の構造を推論したことにはならない。

### 2. 教師被覆範囲

trainには2–6コイル、regular anchor、単一コイルの半径・高さ位置・幅・高さ寸法変化、不規則配置、coupled interactionが含まれる。全構造に共通の5運転点があるため、同一運転条件で構造だけを変えた差分教師を作れる。旧359ケースで0だった個別構造modeとmatched-condition crossがここで初めて教師lossを拘束する。

### 3. 検証済み推論範囲

G3/G4で良好だったfamilyとsupport距離だけを「検証済み」と呼ぶ。SDFで記述可能でも、trainから遠い候補を精度保証済みとは呼ばない。推論時には、コイルobject間の最適対応から作る表現中立な幾何距離でnearest-train distanceを計算し、G3で閾値を固定してlow-support候補を警告または棄却する。

## 正式モデル仕様

### 共通UNO trunk

- 軸対称境界：`r=0` のみNeumann reflection、outer-rと上下zはzero padding。
- native scale、grid、出力解像度、optimizer、epoch上限、early stopping、seedを3モデルで共通化する。
- パラメータ数はD1とSDF-Fで±5%以内に合わせる。
- 運転条件は同じbranchへ入力し、幾何情報とのshortcutを作らない。
- seedは411、823、1237の3本。checkpointはG3の事前登録scoreだけで選ぶ。

### D0 Dimension-manifold UNO

- 入力：`nncoil,llcoil,rrc,rrce,zzc,pp,pp0`。
- exact representableな構造だけを教師・評価対象とする。
- 不等間隔・個別高さ・個別サイズを平均寸法へ投影して「その構造の予測」と表示しない。
- 最適化空間も等間隔・同一高さ・同一寸法に限定する。

### D1 Explicit-dimension set UNO

- 6 slotの各コイルを `[active,r,z,width,height]` としてshared encoderへ通す。
- 順序依存を避けるためactive mask付きの和集約を使う。
- SDF-Fと同じoperation branch、UNO trunk、出力head、loss、学習ケースを使う。
- 目的はSDFと「明示的に全寸法を与える方法」の公平比較だけで、学会の主最適化モデルにはしない。

### SDF-F Per-coil SDF+EM UNO

- 各コイルを `SDF_i, active_i, analytic Aphi_i/Br_i/Bz_i` のobjectとして同一重みのencoderへ通す。
- object featureを和集約して順序不変性と2–6コイル可変数を保つ。
- full-grid位置情報をUNOへlate connectionし、global vector化による位置消失を避ける。
- v38の「frozen旧モデルへの補正」自体は正式版へ持ち込まず、低rank構造応答headだけを補助headとして使用する。

## lossは4役だけに限定する

1. **absolute field loss** — `ne,ni,Te,phi` のplasma-mask内、train-only尺度で正規化したcase-macro loss。
2. **EM auxiliary loss** — `Aphi_real,Aphi_imag,P_abs`。構造情報を下流へ運ぶcarrierが無視されるのを防ぐ。
3. **Bohm profile loss** — wafer直上10層、`r=0–20 cm` のprofile。最終評価量と学習を接続する。
4. **matched structural-response loss** — 同じoperationで構造だけが異なるtrain pairの `ΔAphi,ΔP_abs,Δni,ΔTe,ΔBohm`。旧版の高さ応答不足を直接拘束する中心項。

各項はtrain RMSで無次元化し、正式runでは一つの固定重みを使う。G3で行うablationは `response lossあり/なし` の1比較だけとし、層数、幅、POD rank、loss重みの網羅探索は行わない。

## 正式評価KPI

### primary KPI

1. **構造変化誤差**：同一operationの2構造について、COMSOLで生じた場の変化と予測変化の相対誤差。layout-macro median/p90とcoil-count別を報告する。
2. **Bohm Dmax誤差**：surrogateとCOMSOLの `Dmax` の絶対差（percentage point）。median/p90/worstを報告する。
3. **最適化regret**：surrogateが選んだ構造のCOMSOL `Dmax` と、同じ盲検候補集合のCOMSOL最良値との差。

### driver / guardrail

- `ne,ni,Te,phi,Aphi,P_abs` のplasma内relative L2。
- 構造応答の方向cosineと振幅gainは診断用に残すが、学会主図では「構造変化誤差」へ統合する。
- density feasibility、幾何制約違反、seed分散、coil-count/family worst、coverage/abstention、off-state誤判定をguardrailとする。

### G4事前gate

- SDF-Fの構造変化誤差medianがD1より相対10%以上低いこと。paired layout bootstrap 95%区間も併記する。
- Bohm Dmax絶対誤差：median 1.5 pp以下、p90 4.0 pp以下。
- G4 center-operation offline regret：1.5 pp以下。
- top-5選択候補のCOMSOL密度・幾何制約違反：0。
- 3 seedのregret range：1.0 pp以下。

gateを満たさない場合、「SDFは広い構造を記述できる」は残せるが、「広い範囲で高精度」「最適化で優位」は主張しない。

## 最適化評価は二段階にする

### A. 追加COMSOLなしの盲検offline評価

G4の20構造をCOMSOL真値付きの封印候補poolとして使う。

- primary：center operation固定で構造だけを順位付けする。
- secondary：5運転点でのworst `Dmax` とdensity feasibilityを使うrobust ranking。
- 指標：Spearman順位相関、top-3 hit、top-1 regret、top-5 constraint violation。
- D0はG4のexact representable 5構造だけ、D1/SDF-Fは20構造すべてを評価する。
- D0とSDF-Fの異なる候補集合の最良値を直接比較せず、まず共通5構造でaccuracy、次に各自の探索範囲で到達値を分けて示す。

### B. 連続構造最適化とCOMSOL確認

offline gate通過後だけ実施する。

- 目的は既存定義の `Dmax`、平均密度は `1e17 m^-3` 以上、ウェハ直上10層、`r=0–20 cm`、200 binを固定する。
- D0は規則構造generator、SDF-Fは製造可能なper-coil generatorを使う。
- model評価回数を同数にした主比較と、wall-clockを同じにした感度比較を分ける。
- 各表現・各coil countの上位、coverage境界、seed間不一致を含む候補を事前登録してCOMSOLへ戻す。
- 最終主張はsurrogate値ではなくCOMSOL再解析後のDmax、regret、密度実行可能性で行う。

## 実行順と停止条件

1. **contract audit**：legacyのcoil vectorをlayout CSVから作り、SDFから復元したbboxと許容差内で一致することを確認する。
2. **10 epoch smoke**：3モデルのshape、mask、finite、permutation、gradient、split漏洩だけを確認する。順位比較には使わない。
3. **G3 ablation**：D1とSDF-Fでresponse lossあり/なしの1比較。正式構成を固定する。
4. **3 seed full training**：D0、D1、SDF-Fを実行。G3だけでcheckpointを選ぶ。
5. **G4 unseal**：accuracy、構造変化、coverageを一度だけ評価する。
6. **offline optimization**：G4 poolでregretとconstraintを算出する。
7. **continuous optimization**：gate通過時のみ実施し、COMSOL再解析で結論を確定する。

停止条件は、data leakage、source別チャネルの黙示埋め、G4を使った重み/seed選択、off-state混入、geometry projectionを元構造と表示、いずれか一つでも発生した場合である。

## 学会での主張順

1. **入力可能性**：Current Dimensionは120構造中22、SDFは120構造を元形状のまま記述できる。
2. **学習可能性**：追加trainは個別構造modeとmatched-condition pairを含み、旧データの識別不能性を解消する設計になった。
3. **推論妥当性**：G4で構造変化誤差とDmax誤差をD1と比較する。
4. **最適化有用性**：COMSOL regretと制約違反で評価する。

この順序なら、「SDFは入力できる」から「正しく予測できる」へ飛躍せず、表現力、教師被覆、予測精度、最適化価値をそれぞれ数値で示せる。

