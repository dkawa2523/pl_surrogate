# ICP SDF構造最適化用operator学習：再現仕様

ここに記載した実行名・数値・設定ファイルは当時の条件を示す。現行の[再実行手順](../README_ICP.md#10-現行基盤での再実行)と[照合結果](foundation_review.md)を併記する。

## 1. 文書の目的と適用範囲

本書は、軸対称ICPデータセットを使い、コイル構造をSDF（signed
distance field）として入力する空間サロゲートを学習し、そのサロゲートを
Bohmイオンフラックス構造最適化へ接続する手順を第三者が監査・再現するための
仕様書である。

対象実験は `icp_axisymmetric_operator_case_v1` であり、U-Netを固定対照とし、
UNO（コード上の `u_no`）、CNO、FFNO、FNOを比較する。特に、現時点でSDF表現の
精度と3 seed安定性が最も良いUNOを中心に説明する。

本書でいう「再現」は次を満たすことを意味する。

1. 同一の359 ignitedケースとstructure-holdout splitを使用する。
2. train以外の情報でscalerやモデル候補を選ばない。
3. SDFとsource場を同じ符号、順序、正規化で生成する。
4. checkpointから境界処理、物理head、native resolutionを完全復元する。
5. testはモデル選択に使わず、学習完了後の最終評価だけに使用する。
6. 最適化結果をサロゲート予測とICP再解析結果に明確に分ける。

関連する実装と証跡は次の通りである。

- 実行オーケストレータ:
  `experiments/icp_stage4/scripts/run_icp_axisymmetric_operator_case_v1.py`
- 生成済み設定:
  `configs/experimental/icp_stage4/generated_axisymmetric_operator_case_v1/`
- 学習・評価artifact:
  `runs/icp_axisymmetric_operator_case_v1/`
- 空間分布図:
  `reports/icp_axisymmetric_operator_case_v1_spatial/`
- U-Net基準ケース:
  `docs/icp_axisymmetric_dimension_sdf_bohm_model_case.md`

## 2. 予測問題と最適化での役割

モデルはプロセス条件とコイル構造場から、軸対称 \(r-z\) 面の定常場を予測する。

\[
(p_p,p_{p0},G_{\mathrm{SDF}}(r,z))
\xrightarrow{F_\theta}
(n_e(r,z),n_i(r,z),T_e(r,z),\phi(r,z)).
\]

最適化では主にウェハ近傍の \(n_i\) と \(T_e\) からBohm fluxを計算する。

\[
\Gamma_B(r)=n_i(r)\sqrt{\frac{eT_e(r)}{m_{\mathrm{Ar}^+}}},
\qquad
D_{\max}=\max_r\left|
\frac{\Gamma_B(r)}{\langle\Gamma_B\rangle_A}-1
\right|.
\]

したがって、通常の画素平均誤差だけでなく、次が重要になる。

- ピーク位置と径方向profile
- ウェハ近傍の局所誤差
- \(n_i\) の絶対inventory
- \(n_i\) と \(T_e\) の勾配および滑らかさ
- 学習構造から離れた候補での安定性
- SDF生成器からモデル、Bohm目的関数までの有限な勾配

## 3. データ契約

| 項目 | 固定値 |
|---|---|
| dataset root | `data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1` |
| index | `index_ignited.csv` |
| 使用ケース | ignited 359ケース |
| grid | `440 x 600`、cell-centered軸対称 \(r-z\) |
| 教師出力 | `ne`, `ni`, `Te`, `phi` |
| process条件 | `pp`, `pp0` |
| group key | `base_case_id` |
| split | `structure_holdout` |
| split seed | 51 |
| train / validation / test | 287 / 36 / 36 |

同一構造の異なるoperationを別splitへ分けてはならない。通常のcase-random splitを
使うと、構造一般化ではなく、既知構造上のprocess補間を測ることになる。

消弧ケース `case_g012_op01` はignited学習集合に混ぜず、off-state監査対象として
別に扱う。

### 3.1 leakage防止

- condition scaler、target scaler、空間特徴scalerはtrain splitだけでfitする。
- validationはcandidateとepochの選択だけに使用する。
- testのrelative L2、R²、worst caseを見てcandidateを変更しない。
- feature packを再生成した場合は、case順、channel順、split IDを再検証する。

## 4. SDF構造表現

SDFモデルへ直接与えるscalar条件は `pp`, `pp0` のみである。`nncoil`、コイル位置、
高さ、サイズを追加scalarとして与えない。構造情報は空間場へ埋め込む。

正式な空間channel順は次である。

1. `x`
2. `y`
3. `mask_plasma`
4. `distance_signed`
5. `distance_any`
6. `part_sdf_union`
7. `part_source_mean`

feature profileは `icp_coil_sdf_source_mean_v3`、provider modeは
`parametric_parts` である。caseごとに最後の2 channelが実際に変化することを
必ず検査する。

### 4.1 union SDF

各コイル断面マスクを \(M_i(r,z)\)、その和集合を \(M=\cup_iM_i\) とし、

\[
d_{\mathrm{union}}(r,z)=\operatorname{SDF}(M)
\]

を `part_sdf_union` とする。現在の契約はコイル内部が負、外部が正で、単位は
grid cellである。符号を反転すると学習済みcheckpointとの互換性が失われる。

union SDFはコイル番号や入力順に依存せず、コイル数、間隔、位置、サイズを一つの
連続場として表現できる。一方、離れた複数コイルの局所的な存在感がencoderの
縮小後に弱くなるため、source場を併用する。

### 4.2 count-neutral source場

各コイル外部までの距離を \(d_i(r,z)\)、有効コイル数を \(N\) として、

\[
S_{\mathrm{mean}}(r,z)=\frac{1}{N}
\sum_{i=1}^{N}\exp\left[-\frac{d_i(r,z)}{\tau}\right],
\qquad \tau=4\ \text{grid cells}
\]

を `part_source_mean` とする。

和ではなく平均を使う点が重要である。sumを使うとコイル数の増加だけでchannelの
振幅が増え、モデルが幾何効果と入力scaleを混同する。meanは配置情報を残しながら
coil-count-neutralな入力scaleを与える。

### 4.3 正規化

- `pp`, `pp0`: train splitでrobust scaling
- target: identity transform、plasma-only z-score、clipなし
- coordinate、distance、SDF、source: train splitかつ
  `plasma_plus_band` scopeでfitした空間scaler
- target scalerをfull domainでfitしない。真空領域が統計量を支配するためである。

## 5. UNO構造とICP向け改良

採用されたSDF–UNOは次の設定である。

| 項目 | 値 |
|---|---:|
| model ID | `u_no` |
| Fourier modes | 16 |
| width | 64 |
| layers | 5 |
| dropout | 0 |
| output heads | shared |
| native scale | 4 |
| padding cells | 2 |
| radial padding | `axisymmetric_neumann` |
| final resolution | fixed bilinearで `440 x 600` |

UNOはspectral mixingによって長距離依存を表現し、local residualによって局所構造を
補う。ICPではコイルからウェハまでの大域的な応答と、境界・ピーク近傍の局所応答の
両方が必要である。

### 5.1 coarse response

モデルはfull gridへ直接出力せず、1/4 native gridで応答を生成し、固定bilinearで
`440 x 600`へ戻す。

この経路には二つの役割がある。

- 計算量とVRAMを下げ、modes 16、width 64、5層を120 epoch学習可能にする。
- ICPの滑らかな場に対する低域正則化となり、画素ノイズとspectral ringingを抑える。

固定補間であるため、補間器が教師画像をコピーする自由度は持たない。ただし、
sheathのような1/4 grid以下の構造を主目的にする場合は別のnative scale監査が必要で
ある。

### 5.2 軸対称境界

- \(r=0\): reflectionによるaxisymmetric Neumann
- outer \(r\): zero padding
- upper/lower \(z\): zero padding

\[
\left.\frac{\partial q}{\partial r}\right|_{r=0}=0.
\]

Fourier operatorを無処理で使用すると周期境界のwrap-aroundが入り得る。全方向を
reflectionにするのも誤りであり、反射は軸側だけに適用する。

### 5.3 共通tensor flow

本ケースの4モデルは、論文で提案された各architectureをそのまま使用したものでは
なく、本repositoryに実装されたlightweight版である。正式な実装versionは
`uno_lite_v1`、`cno_lite_v1`、`spectral_v2`、
`factorized_separable_1d_v2_local_skip` である。外部libraryの同名モデルと同一視
してはならない。

condition数を \(C_c\)、空間channel数を \(C_s\)、native gridを
\(H_n\times W_n\) とすると、共通処理は次の通りである。

\[
\mathbf{x}_0(r,z)=
\operatorname{concat}
\left[
\operatorname{broadcast}(\mathbf{c}),
\mathbf{g}(r,z)
\right]
\in\mathbb{R}^{C_c+C_s}.
\]

SDFの場合は \(C_c=2\)、\(C_s=7\) なので9 channel、寸法表現では
\(C_c=7\)、\(C_s=5\) なので12 channelである。

処理順は次である。

```text
scalar conditions ──broadcast──┐
                               ├─ concatenate ─ area downsample (1/4)
SDF / source / geometry ───────┘
    ─ axisymmetric padding
    ─ 1x1 input projection
    ─ model-specific blocks
    ─ 1x1 post projection
    ─ physical response adapter
    ─ crop padding
    ─ fixed bilinear upsample to 440x600
```

全モデルのinput projectionは、

\[
\mathbf{h}_0(r,z)=W_{\mathrm{in}}\mathbf{x}_0(r,z)+b_{\mathrm{in}},
\qquad
W_{\mathrm{in}}\in\mathbb{R}^{w\times(C_c+C_s)}
\]

という1x1 convolutionである。採用モデルではwidth \(w=64\) である。

raw outputは、shared headとして

\[
\mathbf{u}
=W_{\mathrm{out}}\,
\operatorname{GELU}(W_{\mathrm{post}}\mathbf{h}_L+b_{\mathrm{post}})
+b_{\mathrm{out}}
\]

から4 channelを得る。このうち`ne/ni` channelは物理response adapterによって
再解釈され、`Te/phi`はraw standardized fieldとして使用される。

### 5.4 UNO (`u_no`, UNO-lite)

#### 採用構成

| 項目 | 値 |
|---|---:|
| implementation | `uno_lite_v1` |
| width | 64 |
| blocks | 5 |
| retained modes | \(16\times16\) |
| local kernel | 3x3を2層 |
| normalization | GroupNorm、1 group |
| activation | GELU |
| dropout | 0 |
| native scale | 4 |

各blockはglobal spectral経路、local convolution経路、1x1 residual経路の和である。

\[
\mathbf{h}_{l+1}
=\operatorname{GELU}
\left[
\operatorname{GN}
\left(
\mathcal{K}^{(l)}_{\mathrm{FFT}}\mathbf{h}_l+
\mathcal{K}^{(l)}_{\mathrm{local}}\mathbf{h}_l
\right)
+W_s^{(l)}\mathbf{h}_l
\right].
\]

local経路は、

\[
\mathcal{K}_{\mathrm{local}}\mathbf{h}
=
\operatorname{Conv}_{3\times3}^{(2)}
\left[
\operatorname{GELU}
\left(
\operatorname{Conv}_{3\times3}^{(1)}(\mathbf{h})
\right)
\right].
\]

global経路ではorthonormal `rfft2`を行い、低周波係数だけをchannel混合する。

\[
\widehat{\mathbf{y}}_o(k_z,k_r)
=
\sum_{i=1}^{w}
R_{io}(k_z,k_r)\widehat{\mathbf{h}}_i(k_z,k_r),
\qquad
|k_z|<m,\ 0\leq k_r<m.
\]

ここで \(m=16\)。正・負の \(k_z\) 側には独立な複素weight
`weight_pos`, `weight_neg`を持ち、それ以外のmodeを0として`irfft2`する。

UNOがICPで有効な理由は、spectral経路がコイルからウェハまでの大域応答を一blockで
伝え、local経路がSDF境界や狭い径方向構造を補うためである。単純FNOと異なりlocal
3x3経路が毎blockに明示されていることが、SDF–UNOの精度とseed安定性に寄与したと
解釈できる。

実装上の注意として、UNO内部の`padding_fraction`は本ケースでは0である。境界処理は
外側のoperator response adapterが担当する。内部reflect paddingを追加すると、
outer-rと上下zまで反射され、正式な境界契約と異なる。

### 5.5 CNO (`cno`, CNO-lite)

#### 採用構成

| 項目 | 値 |
|---|---:|
| implementation | `cno_lite_v1` |
| width | 64 |
| blocks | 5 |
| kernel | 7x7 |
| dilation cycle | `[1, 2, 4]` |
| multiresolution | 有効 |
| normalization | GroupNorm、1 group |
| activation | GELU |
| dropout | 0 |
| native scale | 4 |

block \(l\) のdilationを \(d_l\in\{1,2,4\}\) とすると、full-resolution local経路は、

\[
\mathbf{y}_l
=
\operatorname{Conv}^{(2)}_{7\times7,d_l}
\left[
\operatorname{GELU}
\left(
\operatorname{Conv}^{(1)}_{7\times7,d_l}(\mathbf{h}_l)
\right)
\right].
\]

multiresolution経路は、

\[
\mathbf{c}_l
=
\operatorname{Up}_{\mathrm{bilinear}}
\left[
\operatorname{Conv}_{3\times3}
\left(
\operatorname{AvgPool}_{2\times2}(\mathbf{h}_l)
\right)
\right].
\]

最終的に、

\[
\mathbf{h}_{l+1}
=
\operatorname{GELU}
\left[
\operatorname{GN}(\mathbf{y}_l+\mathbf{c}_l)
+W_s^{(l)}\mathbf{h}_l
\right].
\]

AvgPoolは縮小前のcell averageとして働き、bilinear補間はcoarse contextを滑らかに
戻す。これは厳密な連続operator discretizationを実装したcanonical CNOではなく、
dilated local convolutionとcoarse branchを持つCNO-liteである。

寸法表現でCNOが最良だった理由は、規則構造では強い局所smoothnessと広い受容野が
有効だったためと考えられる。7x7+dilationは境界やピークを保ちながら、5 blockで
広い領域を参照できる。一方、自由なSDF構造ではUNOの明示的global mixingより成績が
下がるため、学習support外の大きな配置変更では注意が必要である。

### 5.6 FNO (`fno`, filtered FNO)

#### 採用構成

| 項目 | 値 |
|---|---:|
| implementation | `spectral_v2` |
| width | 64 |
| blocks | 4 |
| retained modes | \(16\times16\) |
| dealias ratio | 0.67 |
| taper alpha | 4.0 |
| skip filter | `match_spectral` |
| dropout | 0 |
| native scale | 4 |

FNO blockのspectral convolutionは、

\[
\mathcal{K}_{\mathrm{FNO}}\mathbf{h}
=
\mathcal{F}^{-1}
\left[
M(k_z,k_r)
R(k_z,k_r)
\mathcal{F}(\mathbf{h})(k_z,k_r)
\right].
\]

UNOと同様に正・負 \(k_z\) へ独立な複素weightを持つが、FNOではlocal 3x3経路を
持たず、1x1 skipとspectral経路を加算する。

\[
\mathbf{h}_{l+1}
=\operatorname{GELU}
\left[
\mathcal{K}^{(l)}_{\mathrm{FNO}}\mathbf{h}_l+
\widetilde{W}^{(l)}_s\mathbf{h}_l
\right].
\]

`match_spectral`ではskip側も同じfilterに通す。

\[
\widetilde{W}_s\mathbf{h}
=
\mathcal{F}^{-1}
\left[
M(k_z,k_r)\,
\mathcal{F}(W_s\mathbf{h})
\right].
\]

filterはretained mode内の正規化半径 \(\rho\) に対して、

\[
M(\rho)
=
\mathbf{1}_{\rho\leq \rho_c}
\,
\exp\left[
-\alpha\left(\frac{\rho}{\rho_c}\right)^4
\right],
\qquad
\rho_c=\eta\rho_{\max},
\]

であり、\(\eta=0.67\)、\(\alpha=4.0\) である。実際にはhard maskと指数taperの
積として実装される。retained modes内でcutoffを定義するため、mode数が小さい場合
でもdealiasがnear no-opにならない。

この強い低域制限はringingを抑えるが、local high-frequency経路も同時に弱める。
そのため平均的にはU-Netより良好でも、UNO/CNOより局所shape精度が低い。また
SDF–FNOではseed 1237が崩壊しており、選択seedだけで最適化モデルを決めては
ならない。

### 5.7 FFNO (`ffno`, factorized FNO)

#### 採用構成

| 項目 | 値 |
|---|---:|
| implementation | `factorized_separable_1d_v2_local_skip` |
| width | 64 |
| blocks | 4 |
| modes per axis | 16 |
| factorization | `separable_1d` |
| \(r/z\) weight sharing | なし |
| dealias ratio | 0.85 |
| taper alpha | 1.5 |
| skip filter | `none` |
| depthwise local skip | 3x3、有効 |
| local skip初期scale | 0.1 |
| axis mixing | 学習可能、初期値1/1 |
| native scale | 4 |

FFNOは2D FFT kernelを使わず、各軸に独立な1D spectral operatorを適用する。

\[
\mathcal{K}_z\mathbf{h}
=
\mathcal{F}_z^{-1}
\left[
M_z(k_z)R_z(k_z)\mathcal{F}_z(\mathbf{h})
\right],
\]

\[
\mathcal{K}_r\mathbf{h}
=
\mathcal{F}_r^{-1}
\left[
M_r(k_r)R_r(k_r)\mathcal{F}_r(\mathbf{h})
\right].
\]

\(R_z\) と \(R_r\) は共有されない。軸方向mixing係数
\(\beta_z,\beta_r\) もblockごとに学習する。

\[
\mathbf{s}_l
=
\beta_z^{(l)}\mathcal{K}_z^{(l)}\mathbf{h}_l
+\beta_r^{(l)}\mathcal{K}_r^{(l)}\mathbf{h}_l.
\]

さらに1x1 skipとdepthwise 3x3 local residualを加える。

\[
\mathbf{h}_{l+1}
=
\operatorname{GELU}
\left[
\mathbf{s}_l+
W_s^{(l)}\mathbf{h}_l+
\alpha_l
\operatorname{DWConv}_{3\times3}
\left(W_s^{(l)}\mathbf{h}_l\right)
\right].
\]

\(\alpha_l\) は学習可能で初期値0.1である。local経路にはspectral filterを適用しない。
これにより低域spectral経路が見落とすSDF境界scaleを保持する。

factorizationは2D spectral weightに比べてparameterと演算を抑え、細長い \(r-z\)
構造を軸別に表現できる。一方、斜め方向や非分離な2D相互作用は複数blockとlocal
経路を介して表現する必要がある。本結果ではseed安定性は高いが、UNO/CNOより
relative L2が大きかった。

### 5.8 4モデルの構造的比較

| モデル | global経路 | local経路 | multiresolution | 主な利点 | 主なリスク |
|---|---|---|---|---|---|
| UNO | 2D low-mode FFT | 3x3 conv×2 | 共通native scale | 大域応答と局所shapeの両立 | 2D spectral weightが比較的大きい |
| CNO | なし | 7x7 dilated conv×2 | block内avgpool branch | 強い局所性、広い受容野 | 大幅な配置変更のglobal mixingが間接的 |
| FNO | filtered 2D FFT | 1x1 skipのみ | 共通native scale | 大域場を直接表現 | 強いfilterで細部が失われ、seed不安定 |
| FFNO | 軸別1D FFT | depthwise 3x3 | 共通native scale | 軸別構造、効率、安定性 | 非分離2D相互作用の表現が間接的 |

全モデルで同じinput、物理head、境界adapter、loss、split、optimizerを使用している。
したがって比較対象は主にbackboneの空間mixing方法である。ただしcandidateごとに
capacityとfilter設定も同時に変わるため、「FFT方式だけ」の因果効果ではない。

## 6. 物理response head

密度を任意の2画像として直接出力せず、正の共通振幅 \(A\)、plasma内平均1のshape
\(S\)、有界な不均衡 \(\delta\) に分ける。

\[
\langle S\rangle_{\mathrm{plasma}}=1,\qquad
n_e=A S(1-\delta),\qquad
n_i=A S(1+\delta),\qquad |\delta|<0.05.
\]

これにより次を構造的に保証・支援する。

- 密度の正値性
- ケース間で数桁変化する振幅と空間shapeの分離
- `ne/ni`の非物理的な独立発散の防止
- Bohm fluxに必要な \(n_i\) inventoryの安定化

checkpoint metadataにはhead有効化、imbalance fraction、native scale、padding modeを
保存する。推論時にこれらをCLIの既定値で上書きしてはならない。

### 6.1 実装上の厳密な変換

backboneのraw `ne` channelを \(u(r,z)\)、raw `ni` channelを \(v(r,z)\)、
plasma maskを \(m(r,z)\) とする。mask平均演算を、

\[
\langle f\rangle_m
=
\frac{\sum_{r,z}m(r,z)f(r,z)}
{\max(1,\sum_{r,z}m(r,z))}
\]

と定義する。

まず、

\[
S_+(r,z)=\operatorname{softplus}(u(r,z))+10^{-6},
\qquad
S(r,z)=
\frac{S_+(r,z)}
{\max(10^{-6},\langle S_+\rangle_m)}
\]

として正のshapeを作る。振幅は独立scalar headではなく、同じlogitのmask平均から、

\[
A=\operatorname{softplus}(\langle u\rangle_m)+10^{-6}
\]

と計算する。target scalerの`ne/ni` scale平均を \(\bar{\sigma}_n\) として、

\[
n_{\mathrm{common}}(r,z)=\bar{\sigma}_n A S(r,z),
\qquad
\delta(r,z)=0.05\tanh(v(r,z))
\]

を得る。物理密度は、

\[
n_e=n_{\mathrm{common}}(1-\delta),
\qquad
n_i=n_{\mathrm{common}}(1+\delta)
\]

である。最後にtargetごとのtrain-only meanとscaleでstandardized spaceへ戻し、
既存loss/evaluation pipelineへ渡す。

\[
\widetilde n_e=\frac{n_e-\mu_e}{\sigma_e},
\qquad
\widetilde n_i=\frac{n_i-\mu_i}{\sigma_i}.
\]

この変換はbackbone外側のPyTorch moduleとしてcheckpointへ含まれるため、
SDFからBohm objectiveまでautograd可能である。

## 7. 学習目的

### 7.1 point loss

- Huber、delta 1
- plasma-only mask
- sample-mean
- `ne`, `ni`, `Te`, `phi`のweightは各1

sample-meanは画素数ではなくケースを等重みで扱う。大きいplasma領域を持つケースだけ
が勾配を支配することを防ぐ。

### 7.2 密度shapeとinventory

`ne`, `ni`については、

\[
L_n=L_{\mathrm{shape}}+L_{\mathrm{inventory}}
\]

を使用し、両weightを1とする。shapeはplasma内平均で正規化し、inventoryは対称な
relative差をHuberで評価する。

\[
L_{\mathrm{inventory}}=
\operatorname{Huber}\left(
\frac{2(\langle\hat n\rangle-\langle n\rangle)}
{|\langle\hat n\rangle|+|\langle n\rangle|+\epsilon}
\right),
\qquad \epsilon\text{ fraction}=10^{-6}.
\]

### 7.3 spatial lossに関する重要な注意

採用runでは、教師lossに対するgradient lossとmultiscale lossの実効weightは
どちらも0である。設定生成時に候補フラグは記録されるが、density decompositionと
同時使用しない契約のため無効化される。

したがって、採用モデルの改善を「gradient lossを追加した効果」と説明しては
ならない。gradientはcheckpoint選択と最終評価で使用する。

## 8. optimizerとcheckpoint選択

| 項目 | 値 |
|---|---:|
| epochs | 120 |
| batch size | 16 cases |
| optimizer | AdamW |
| learning rate | `3e-4` |
| betas | `(0.9, 0.999)` |
| epsilon | `1e-8` |
| weight decay | `1e-4` |
| schedule | cosine |
| seeds | 411, 823, 1237 |

checkpointはvalidationのcase-macro spatial objective最小で選ぶ。case集約は、

\[
J_{\mathrm{val}}=
\operatorname{median}
+0.25\,p90
+0.05\,\operatorname{worst}.
\]

point weightは1、gradient weightは0.1、gradient normalizationはtarget RMS、
epsilonは0.05である。test metricでepochを選び直さない。

## 9. candidate選抜

UNOでは20 epoch、seed 411で次を比較する。

| candidate | modes | width | layers | native scale |
|---|---:|---:|---:|---:|
| 0 | 8 | 32 | 4 | 4 |
| 1 | 12 | 48 | 4 | 4 |
| 2 | 16 | 64 | 5 | 4 |

validation spatial objectiveだけでwinnerを決め、その設定をseed
`411/823/1237`で120 epoch学習する。現在のSDF–UNO winnerはcandidate 2である。

モデル固有候補の完全な定義は実行スクリプト内の `CANDIDATES` を正とする。
生成済みYAMLではなくgeneratorから再生成することで、設定の手修正差分を防ぐ。

### 9.1 全モデルの探索行列

| モデル | candidate 0 | candidate 1 | candidate 2（採用） |
|---|---|---|---|
| UNO | modes 8、width 32、4層 | modes 12、width 48、4層 | modes 16、width 64、5層 |
| CNO | kernel 3、width 32、4層、dilation 1 | kernel 5、width 48、4層、dilation `[1,2]`、multires | kernel 7、width 64、5層、dilation `[1,2,4]`、multires |
| FNO | modes 8、width 32、4層 | modes 12、width 48、4層 | modes 16、width 64、4層 |
| FFNO | modes 8、width 32、4層 | modes 12、width 48、4層 | modes 16、width 64、4層 |

FNOの全候補はdealias 0.67、taper 4.0、filtered skipを固定する。FFNOはdealias
0.85、taper 1.5、非共有軸weight、axis mixing、depthwise local skipを固定する。
全候補でnative scale 4、padding 2、物理response headを固定している。

寸法/SDFの両表現、4モデルすべてでcandidate 2がvalidation winnerとなった。
ただし、これは常に最大モデルを選ぶという規則ではない。別datasetやsplitで再実行する
場合は20 epoch screeningを省略せず、そのvalidation winnerを採用する。

## 10. 評価と受入条件

最低限、各targetについて次を保存する。

- physical relative L2: median、p90、worst
- plasma-only MAE/RMSE/R²
- gradient relative L2
- multiscale relative L2（scale 2、4）
- radial/axial profile RMSE
- peak location error
- density inventory error
- truth / prediction / absolute-error図

採用SDF–UNOのvalidation-selected seed 411におけるphysical relative L2中央値は、

| target | relative L2 median |
|---|---:|
| `ne` | 0.0363 |
| `ni` | 0.0366 |
| `Te` | 0.0137 |
| `phi` | 0.0151 |

4 target平均の3-seed結果は `0.0256 ± 0.0017` である。数値の完全一致はCUDA、
PyTorch、FFT backendによって保証されないため、再現判定では設定・split・選択epoch
の一致に加え、3-seed分布とcase順位が同程度であることを確認する。

以下の場合は最適化へ進めない。

- 非有限な出力または勾配
- checkpoint round-trip後に出力が一致しない
- 密度が負になる
- plasma内shape平均または`ne/ni` imbalance制約に違反する
- feature channel順またはstructure-holdout IDが一致しない

## 11. 構造最適化へ接続するときの注意

学習時と最適化時で同じSDF生成器、符号、\(\tau\)、channel scalerを使う。最適化専用に
別実装を作ると、見かけ上同じ形状でもモデル入力がずれる。

正式なBohm評価条件は次である。

- radial range: `r=0--20`
- bins: 200、uniform radius
- wafer layers: 10
- density lower bound: `1e17 m^-3`
- coil count: 2--6
- CMA-ES後にL-BFGS polish

最適化の微分可能経路は、

\[
\text{design parameters}
\rightarrow \text{coil geometry}
\rightarrow \text{SDF/source}
\rightarrow F_\theta
\rightarrow \Gamma_B
\rightarrow D_{\max}
\]

である。各段階で勾配が有限であることをsmoke testする。

サロゲートは学習support外でも数値を返す。したがって、目的値と同時に
training-support距離、active bounds、密度制約marginを保存する。境界active候補や
閾値近傍候補は、最良値でなくてもICP再解析対象に含める。

## 12. 再現手順

### 12.1 環境

Windows PowerShellでは学習用環境を明示して使用する。

```powershell
.venv-torch\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 12.2 設定生成・学習・最適化

現行の引数、出力先と採用時の探索予算は [ICP の再実行手順](../README_ICP.md#10-現行基盤での再実行) に従う。
本番と小規模試行では別の空の出力先を使う。小規模試行は同じ引数に `--smoke` を加える。
演算子だけを比較するときは `--unet-root` を省く。
`--stage screen` で候補比較、`--stage final` で選定後の学習まで、
`--stage all` で最適化まで実行する。学習済み候補からの再開には同じ実行環境と出力先を使う。
過去の結果は当時のソースと設定で参照する。

## 13. 再現チェックリスト

- [ ] ignited 359ケースである。
- [ ] splitが287/36/36、seed 51、group key `base_case_id`である。
- [ ] SDF内部が負、外部が正である。
- [ ] sourceはsumではなくcoil-count meanである。
- [ ] spatial channel順が7 channel契約と一致する。
- [ ] scalerはtrain splitだけでfitされている。
- [ ] UNOがmodes 16、width 64、5層、native scale 4である。
- [ ] \(r=0\)だけreflectionである。
- [ ] response-scale density headとimbalance 0.05が復元される。
- [ ] supervised gradient/multiscale weightが0である。
- [ ] validation spatial objectiveでcheckpointを選んでいる。
- [ ] testをcandidate/epoch選択に使っていない。
- [ ] 3 seedの平均と分散を報告している。
- [ ] truth/prediction/error図とworst caseを保存している。
- [ ] 最適化勾配が全経路で有限である。
- [ ] サロゲート結果とICP再解析結果を混同していない。

## 14. 解釈上の限界

本結果は「SDFなら常に寸法表現より優れる」ことを証明しない。現在のデータでは
規則的な構造が中心であり、自由な不等間隔・高さ・サイズを持つ教師構造は限定的で
ある。SDFは最適化変数を連続場へ写像できるが、学習support外の物理精度を自動的に
保証しない。

また、UNOの改善はarchitecture単独ではなく、物理head、SDF/source入力、
coarse response、軸対称境界、validation選択を含むシステム全体の効果である。
個別寄与を主張する場合は、各要素を一つずつ戻すablationを同一split・seedで行う。
