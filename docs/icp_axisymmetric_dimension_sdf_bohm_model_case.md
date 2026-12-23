# ICP軸対称U-Net：寸法表現／SDF表現とBohmフラックス最適化のモデルケース

ここに記載した実行名・数値・設定ファイルは当時の条件を示す。現行の[再実行手順](../README_ICP.md#10-現行基盤での再実行)と[照合結果](foundation_review.md)を併記する。

## 0. 文書の位置づけ

本書は、ICP Stage 4データセットに対して実施した次の一連の検証を、後続実験から再利用できる一つのモデルケースとして固定する。

1. 同一データ、同一split、同一U-Net、同一Lossを用いた寸法入力モデルとSDF入力モデルの学習
2. 未学習構造に対するプラズマ空間分布の評価
3. 学習済みモデルを固定した、ウェハ近傍Bohmイオンフラックス均一化のサロゲート最適化
4. 寸法表現と、より柔軟なSDF構造表現の探索結果の比較

このケースで確認済みなのは、学習済みサロゲート上での推論精度と最適化結果である。最適候補の高忠実度ICP再解析は未完了であるため、SDF候補の物理的優位性やICP検証誤差、optimization regretは未確定である。

### 正式な識別子

| 役割 | case / run |
|---|---|
| 寸法入力モデル | `icp_stage4_axisymmetric_dimension_v4` |
| SDF入力モデル | `icp_stage4_axisymmetric_neumann_v4` |
| 寸法最適化集約 | `icp_stage4_axisymmetric_dimension_r0_20_multiseed_v2` |
| SDF最適化集約 | `icp_stage4_axisymmetric_flexible_size_sdf_count_scaled_multiseed_v1` |
| 最適化比較 | `icp_stage4_axisymmetric_dimension_vs_sdf_r0_20_v2` |

## 1. 目的と検証仮説

### 1.1 学習の目的

コイル構造とプロセス条件から、軸対称ICPプラズマの二次元定常場を推論する。

\[
(G, p_p, p_{p0})
\xrightarrow{F_\theta}
(n_e(r,z), n_i(r,z), T_e(r,z), \phi(r,z))
\]

ここで、構造表現 \(G\) だけを次の二方式で変える。

- 寸法表現：規則配置を定義する有限次元の寸法ベクトル
- SDF表現：コイル和集合の符号付き距離場と、count-neutralな近接source場

入力表現以外のデータ、split、モデル骨格、出力、Loss、epoch、optimizerを揃え、構造表現の違いを比較する。

### 1.2 最適化の目的

学習済みモデルを固定し、コイル構造とプロセス条件を変化させ、密度閾値を満たしながらウェハ近傍のBohmイオンフラックスの最大局所偏差を最小化する。

寸法方式は学習データと同じ規則配置を探索する。SDF方式はSDF生成器を介して、不等間隔、高さの線形傾斜、断面寸法の線形傾斜まで探索する。

### 1.3 比較時に検証する仮説

> コイルを空間場として入力したSDFモデルは、規則配置の寸法モデルより柔軟な製造可能構造を表現でき、同じBohmフラックス目的に対して低いサロゲート予測偏差を得られる。

この仮説の最終判定には、両方式の上位候補を同一のICPソルバで再解析し、検証誤差とregretを比較する必要がある。

## 2. データセット契約

| 項目 | 内容 |
|---|---|
| dataset root | `data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1` |
| index | `index_ignited.csv` |
| 使用ケース | ignited 359ケース |
| 基本構造数 | 60構造 |
| grid | `440 x 600`、軸対称 `r-z` セル中心格子 |
| 教師出力 | `ne [m^-3]`, `ni [m^-3]`, `Te [eV]`, `phi [V]` |
| 構造群ID | `base_case_id` |
| 除外状態 | 消灯ケース `case_g012_op01` はignited学習集合に含めない |

データセット自体には追加の電磁・吸収電力関連場も存在するが、本モデルケースの教師出力は上記4物理量だけである。

### 2.1 構造・プロセス変数の観測範囲

| 変数 | 最小 | 最大 | unique数 | 意味 |
|---|---:|---:|---:|---|
| `llcoil` | 0.5085 | 1.4857 | 60 | 共通コイル断面寸法 |
| `rrc` | 2.0180 | 9.9230 | 60 | 内側配置基準 |
| `nncoil` | 2 | 6 | 5 | コイル数 |
| `rrce` | 20.0582 | 29.8473 | 60 | 外側配置基準 |
| `zzc` | 0.0705 | 4.9224 | 60 | 共通高さオフセット |
| `pp` | 505.725 | 2999.798 | 359 | プロセス条件 |
| `pp0` | 0.003005 | 0.099809 | 359 | プロセス条件 |

各基本構造では、コイルは等間隔、同一高さ、同一断面寸法である。したがって、後述するSDF最適化の不等間隔・高さ傾斜・サイズ傾斜は、入力生成は可能でも、独立な教師構造としては学習されていない。

### 2.2 split

通常のケースrandom splitではなく、同じ基本構造のoperationがtrainとtestに跨らない `structure_holdout` を使用する。

| split | ケース数 | 基本構造数 |
|---|---:|---:|
| train | 287 | 48 |
| validation | 36 | 6 |
| test | 36 | 6 |

- group key：`base_case_id`
- structure-holdout seed：51
- scaler fit：train 287ケースのみ
- コイル数2～6がvalidation/testにも含まれるように構造群を分離

## 3. 寸法入力モデル

### 3.1 入力契約

寸法・プロセス条件ベクトルは次の7変数である。

\[
c_{dim}=(llcoil, rrc, nncoil, rrce, zzc, pp, pp0)
\]

`nncoil` は明示的なスカラー入力である。スカラー条件はtrain splitだけでfitしたrobust scalerで変換し、各値を格子全体へbroadcastして空間特徴と結合する。

共通の静的空間入力は次の5チャンネルである。

| チャンネル | 内容 |
|---|---|
| `x`, `y` | 軸対称格子座標 |
| `mask_plasma` | プラズマ計算領域 |
| `distance_signed` | プラズマ境界の符号付き距離 |
| `distance_any` | 境界までの近接距離表現 |

feature profileは `geom_v1_mainline`、geometry providerは `fixed` である。コイル形状画像は直接入力せず、規則配置の全構造情報を寸法ベクトルで与える。

### 3.2 表現できる構造

コイル数を \(N\)、共通断面寸法を \(l\) とすると、中心半径は既定の規則配置生成則で決まり、全コイルが同一高さ・同一サイズになる。

- 可変：`llcoil`, `rrc`, `nncoil`, `rrce`, `zzc`
- 固定契約：等間隔、同一高さ、同一断面寸法
- 不可：個別コイルの任意位置、個別高さ、個別サイズ

## 4. SDF入力モデル

### 4.1 入力契約

SDFモデルに直接与えるスカラー条件はプロセス変数だけである。

\[
c_{sdf}=(pp, pp0)
\]

`nncoil`、寸法値、コイル順序はスカラーとして与えない。構造情報は空間場に埋め込む。

| チャンネル | 種別 | 内容 |
|---|---|---|
| `x`, `y` | 静的 | 軸対称格子座標 |
| `mask_plasma` | 静的 | プラズマ領域 |
| `distance_signed` | 静的 | プラズマ境界の符号付き距離 |
| `distance_any` | 静的 | 境界近接度 |
| `part_sdf_union` | ケース依存 | 全コイル和集合のSDF |
| `part_source_mean` | ケース依存 | 全コイルの平均近接source場 |

feature profileは `icp_coil_sdf_source_mean_v3`、geometry providerは `parametric_parts` である。

### 4.2 union SDF

各コイル断面を二値マスク \(M_i(r,z)\)、その和集合を \(M=\cup_iM_i\) とし、和集合境界までの符号付き格子距離を `part_sdf_union` とする。実装上はコイル内部が負側、外部が正側になる。距離単位は格子セルである。

\[
d_{union}(r,z)=\operatorname{SDF}\!\left(\bigcup_{i=1}^{N}M_i\right)
\]

この表現は次の性質を持つ。

- コイル番号と入力順序に依存しない
- コイル数、位置、間隔、断面寸法、高さが同じ空間場として表れる
- 同じ生成器を微分可能推論へ接続できる
- 自由画素編集ではなく、製造制約付き構造生成器からSDFを生成できる

### 4.3 count-neutral source場

SDFだけでは、離れた複数コイルの存在がencoderの縮小後に弱くなるため、各コイルまでの外部距離 \(d_i\) に対する滑らかな近接場を平均する。

\[
S_{mean}(r,z)=\frac{1}{N}\sum_{i=1}^{N}
\exp\!\left(-\frac{d_i(r,z)}{\tau}\right),
\qquad \tau=4\ \text{grid cells}
\]

和ではなく平均を使うため、コイル数増加だけで入力振幅が自動増加しない。これにより配置・近接情報を残しながら、モデルが単純なsource振幅からコイル数を誤って物性スケールへ転写することを抑える。

### 4.4 学習時生成器と最適化時生成器

学習前処理はハードなコイルマスクからSDFとsource場を生成する。最適化では、矩形コイルの中心・高さ・サイズから同じ符号規約と \(\tau=4\) の微分可能場を生成し、train splitで保存した空間scalerを適用する。

規則配置のサンプルで両生成器を照合した結果、SDF相関は約0.999996～0.999999、source相関は約0.992～0.995であった。したがって既知の規則形状では生成契約はほぼ一致する。ただし、この一致は柔軟形状に対する教師データ支持を意味しない。

## 5. 共通モデル構造

両モデルは `ICP Axisymmetric Response-Scale U-Net v4` 系列であり、入力チャンネル以外は揃えている。

| 項目 | 設定 |
|---|---|
| backend | PyTorch |
| architecture | `response_scale`、skip-free encoder-decoder |
| base channels | 32 |
| depth | 2 |
| upsampling | `resize_conv` |
| output head | shared |
| native response | 1/4格子で生成後、固定bilinearで `440 x 600` に復元 |
| outputs | `ne`, `ni`, `Te`, `phi` |
| radial padding | `axisymmetric_neumann` |
| outer-r / z padding | zero padding |
| density imbalance bound | 0.05 |

入力結合後の実効チャンネル数と学習可能パラメータ数は次の通りである。構造表現以外の骨格は同一だが、入力チャンネル数の差により第1畳み込みのパラメータ数だけが異なる。

| モデル | scalar条件 | spatial場 | 実効入力ch | 学習可能parameter |
|---|---:|---:|---:|---:|
| 寸法 | 7 | 5 | 12 | 972,453 |
| SDF | 2 | 7 | 9 | 971,589 |

skip connectionを使わず、コイルSDF境界を物性出力へ直接コピーしにくい粗視化response decoderとする。これは滑らかなプラズマ応答を優先するためである。

### 5.1 r=0の軸対称境界

半径方向の左境界は反射paddingで偶関数拡張し、軸対称Neumann条件に対応する。

\[
\left.\frac{\partial q}{\partial r}\right|_{r=0}=0
\]

セル中心格子の最初のセルをghost側へ反射することで、r=0近傍の不自然な低下や線を抑える。

### 5.2 response-scale密度head

`ne` と `ni` を完全に独立な場として出力せず、正の共通密度振幅・空間shape・有界な荷電不均衡から再構成する。

\[
\langle S\rangle_{plasma}=1,
\quad n_e=A S(1-\delta),
\quad n_i=A S(1+\delta),
\quad |\delta|<0.05
\]

これにより、正密度、準中性、ケース全体の密度スケールと空間shapeの分離をモデル構造で支援する。`Te` と `phi` は共有response featureから直接推論する。

## 6. 変換、Loss、学習設定

### 6.1 ターゲット変換

4物理量すべてについて、物理値を対数化せず、線形z-scoreだけを適用する。

| 設定 | 値 |
|---|---|
| `value_transform` | `identity` |
| `scaler` | `zscore` |
| fit scope | `plasma_only` |
| clip | `none` |
| scaler fit data | structure-holdout trainのみ |

密度のlog変換やquantile clipは使用しない。評価では必ず逆変換後の物理空間も確認する。

### 6.2 教師Loss

共通条件は次の通りである。

- plasma mask内だけを評価
- transformed z-score空間のHuber loss、`delta=1`
- `sample_mean`：各ケース内で平均後、ケースを等重みで集約
- `ne`, `ni`, `Te`, `phi` の固定重みはすべて1
- gradient loss = 0
- multiscale loss = 0（設定上のscale `[2, 4]` は非活性）
- physics / Poisson / boundary loss = 0

`Te`, `phi` は通常のpointwise Huberを用いる。`ne`, `ni` は物理線形空間の密度をshapeとinventoryに分ける。

\[
L_n=L_{shape}+L_{inventory},
\qquad w_{shape}=w_{inventory}=1
\]

概念的には、mask内平均で正規化した分布shapeと、ケース全体の密度inventoryの両方を合わせる。

\[
L_{shape}=Huber\!\left(
\frac{\hat n}{\langle\hat n\rangle}-
\frac{n}{\langle n\rangle}
\right)
\]

\[
L_{inventory}=Huber\!\left(
\frac{2(\langle\hat n\rangle-\langle n\rangle)}
{|\langle\hat n\rangle|+|\langle n\rangle|+\epsilon}
\right),
\qquad \epsilon\text{ fraction}=10^{-6}
\]

この分解により、滑らかなshapeだけを合わせて絶対密度が低くなる解と、平均密度だけを合わせて局所分布を失う解を同時に抑える。

### 6.3 学習ハイパーパラメータ

| 項目 | 寸法 | SDF |
|---|---:|---:|
| epochs | 120 | 120 |
| batch size | 16 cases | 16 cases |
| optimizer | AdamW | AdamW |
| learning rate | `3e-4` | `3e-4` |
| betas | `(0.9, 0.999)` | `(0.9, 0.999)` |
| epsilon | `1e-8` | `1e-8` |
| weight decay | `1e-4` | `1e-4` |
| schedule | cosine | cosine |
| warmup | 0 | 0 |
| model seed | 411 | 411 |
| checkpoint selection | minimum validation loss | minimum validation loss |

実測学習時間は、同じ実行環境で寸法約73.9分、SDF約94.7分であった。SDFはケース依存空間特徴の生成・転送を含むため長い。これは当該ハードウェアでの参考値である。

### 6.4 選択checkpoint

| 項目 | 寸法 | SDF |
|---|---:|---:|
| selected epoch（0始まり） | 90 | 105 |
| best validation loss | 0.0490472 | 0.0636716 |
| epoch 119 train loss | 0.0220920 | 0.0366091 |
| epoch 119 validation loss | 0.0530331 | 0.0649677 |

最終epochではなく、validation loss最小checkpointを評価と最適化に使用する。

## 7. 空間分布の評価方法

### 7.1 評価原則

testは未学習の基本構造36ケースである。全画素一括のR2だけで判定せず、各物理量・各ケースについて次を出力する。

- plasma内 physical relative L2
- transformed-space Huber
- gradient relative L2
- 2倍、4倍スケールrelative L2
- 平均値・積分値の相対誤差
- radial/axial profile RMSE
- shape correlation
- median、p90、worst
- median、p90、worstケースの真値・予測値・誤差図

モデル選択はvalidation loss、最終報告は独立testの空間指標で行う。

### 7.2 test結果

#### Plasma内R2

| 物理量 | 寸法 | SDF |
|---|---:|---:|
| `ne` | 0.98585 | 0.97132 |
| `ni` | 0.98584 | 0.97149 |
| `Te` | 0.92017 | 0.98954 |
| `phi` | 0.96937 | 0.98091 |

#### Physical relative L2

| 物理量 | 寸法 median | 寸法 p90 | SDF median | SDF p90 |
|---|---:|---:|---:|---:|
| `ne` | 0.0909 | 0.1753 | 0.1492 | 0.1886 |
| `ni` | 0.0902 | 0.1761 | 0.1493 | 0.1876 |
| `Te` | 0.0501 | 0.1009 | 0.0417 | 0.0668 |
| `phi` | 0.0429 | 0.0733 | 0.0516 | 0.0693 |

#### Gradient relative L2 median

| 物理量 | 寸法 | SDF |
|---|---:|---:|
| `ne` | 0.2470 | 0.2753 |
| `ni` | 0.2438 | 0.2711 |
| `Te` | 2.5706 | 1.5876 |
| `phi` | 0.7167 | 0.6562 |

#### ケース均等quality score

評価用 `spatial_huber_case_balanced_v2` は、pointwise Huberにgradient 0.10、2/4-scale 0.05、p90 0.25、worst 0.10を加える。これは学習Lossではない。

| 寸法 | SDF |
|---:|---:|
| 0.0424002 | 0.0231019 |

低い方が良い。SDFはTeと総合scoreで優れる一方、密度のrelative L2は寸法モデルが良い。したがって「SDFが全物理量で高精度」とは結論しない。

### 7.3 既知の難ケース

両モデルとも低密度・消灯近傍の外挿に弱い。SDFモデルの `ne` worstケースではphysical relative L2が約1.779であり、高いshape correlationだけで絶対密度精度を判断してはいけない。最適化では密度閾値直上の候補ほど校正誤差の影響を強く受ける。

## 8. Bohmフラックス最適化問題

### 8.1 推論物理量

予測した `ni` と `Te` からAr+のBohmイオンフラックスを計算する。

\[
\Gamma_B(r,z)=n_i(r,z)
\sqrt{\frac{e\,\max(T_e(r,z),0.05\ \mathrm{eV})}{m_{Ar^+}}}
\]

\[
m_{Ar^+}=39.948\times1.66053906660\times10^{-27}\ \mathrm{kg}
\]

数値安定化のため `ni >= 1e8 m^-3`、`Te >= 0.05 eV` にclampする。

### 8.2 評価領域とサンプリング

- ウェハ直上の10格子層を選択
- 各半径位置で高さ方向に平均
- 評価半径：`r=0–20`
- 200個のuniform-radius bin、幅0.1
- 各bin内は軸対称環面積に対応する重み `w(r) proportional to r`
- r=0近傍も最初のbinに含める

bin平均フラックスを \(\Gamma_b\)、面積重み付き平均を \(\bar\Gamma\) とする。

\[
\bar\Gamma=
\frac{\sum_b A_b\Gamma_b}{\sum_b A_b}
\]

### 8.3 目的指標

報告・順位付けに用いる目的は最大局所偏差である。

\[
D_{max}=\max_b\left|\frac{\Gamma_b}{\bar\Gamma}-1\right|
\]

CVや初期値比の改善率ではなく、最終候補の絶対的な最大偏差で比較する。例えば `Dmax=0.05` は、評価範囲内の全binが平均から概ね±5%以内であることを表す。

### 8.4 密度実行可能条件

最適化が低密度化だけで均一性を得ないよう、平均プラズマ密度に下限を設ける。

\[
\bar n=\left\langle\frac{n_e+n_i}{2}\right\rangle_A
\ge 1.0\times10^{17}\ \mathrm{m^{-3}}
\]

密度平均は完全なウェハprofileに対する面積重み付き平均であり、Bohm目的の `r=0–20` 切り出しによって変更しない。

### 8.5 最適化用の滑らかなLossと順位

勾配最適化用にはmaxのsmooth近似を使う。

\[
L_{smooth}=\frac{1}{\beta}
\left[\log\sum_b\exp(\beta d_b)-\log B\right]
\]

\[
d_b=\left|\Gamma_b/\bar\Gamma-1\right|,
\qquad
\Delta_n=\max\left(0,\frac{n_{min}-\bar n}{n_{min}}\right)
\]

\[
L=L_{smooth}+20\Delta_n^2
\]

CMA-ESのcandidate順位と最終選択は、実行可能なら厳密な `Dmax`、実行不能なら `1000 + Delta_n` とする。これにより、smooth近似値が低いだけの閾値違反候補を最良解にしない。

## 9. 最適化変数と構造制約

### 9.1 共通の連続範囲

最適化には外れ値を除いた学習データ支持範囲を使う。

| 変数 | 下限 | 上限 |
|---|---:|---:|
| `llcoil` | 0.55344 | 1.44492 |
| `rrc` | 2.49330 | 9.52599 |
| `rrce` | 20.59640 | 29.38050 |
| `zzc` | 0.29864 | 4.69076 |
| `pp` | 586.652 | 2903.40 |
| `pp0` | 0.0038814 | 0.0867448 |

隣接コイルの最小clearanceは、代表サイズに対して20%のgapを持つようにする。

### 9.2 寸法方式の探索空間

コイル数2～6を離散カテゴリとして別々に最適化し、各数の最良解から全体最良を選ぶ。各コイル数の連続設計次元は6である。

\[
x_{dim}=(llcoil,rrc,rrce,zzc,pp,pp0)
\]

- 等間隔
- 同一中心高さ
- 同一断面寸法
- `nncoil` は各subproblemで固定

この方式は学習構造契約と一致するため、幾何学的には内挿として扱いやすい。

### 9.3 SDF方式の探索空間

SDF画素を直接編集せず、製造可能な構造生成器の変数からSDFを生成する。コイル数 \(N\) の設計次元は `N+9` である。

\[
x_{sdf}=(llcoil,rrc,rrce,zzc,pp,pp0,
a_0,\ldots,a_N,h_s,l_s)
\]

- `N+1`個のallocation logits `a_i`
  - 左余白、`N-1`個のコイル間余剰gap、右余白へ利用可能slackをsoftmax配分
  - 順序を保持
  - コイルサイズを考慮した最小clearanceを厳密に維持
- 高さ傾斜 `h_s`
  - 全コイル中心を一本の直線上に配置
  - 中央高さは `zzc` から決定
  - 両端振幅は最大1.5、したがって最大height spanは3.0
- サイズ傾斜 `l_s`
  - 順序位置 `u_i in [-1,1]` に対して `l_i=l0+Delta_l u_i`
  - 全サイズを `llcoil` 範囲内へ制限
- trust fraction = 1.0
  - 規則配置との補間を行わず、全ての実行可能なslack配分を探索

これにより不等間隔、一定傾斜に沿った高さ変化、一定傾斜に沿ったサイズ変化を、同一のunion SDF入力へ変換できる。

## 10. サンプル初期化と最適化手法

### 10.1 初期サンプル

各コイル数について、現データセット内の実構造行から開始点を選ぶ。

- 初期process中心：`pp=1753.353515625`, `pp0=0.017528499476611614`
- 利用可能な同一コイル数の構造行を並べ、restart数に応じて等間隔indexで抽出
- SDF allocationは対応する規則配置をlogitへencode
- 2回目以降のSDF restartではallocationへ平均0のGaussian摂動を加える
- 高さ・サイズ傾斜は0および正負境界方向の開始patternを循環
- optimizer seedはrun seed、コイル数、restart、representationから決定

これは単純な一様乱数だけで始めず、既知の学習構造を足場にしながら非対称解と境界解も探索する設計である。

### 10.2 二段階optimizer

1. CMA-ES：非凸・高次元・離れたbasinを探索
2. L-BFGS：上位候補を、微分可能SDF生成器とU-Netの勾配で局所polish

CMA-ESの基本sigmaは1.6。L-BFGSは各候補について `beta=30`、`beta=60` の二段階で実施し、各段20 iteration、learning rate 0.3、history size 20、strong-Wolfe line search、`tolerance_grad=1e-7`、`tolerance_change=1e-9` を使う。内部無制約変数にはbound guardを加える。

### 10.3 寸法方式の探索予算

2 seed（411、823）を使用する。

| coils | dimension | population | generations | restarts | CMA eval/seed | L-BFGS候補/seed |
|---:|---:|---:|---:|---:|---:|---:|
| 2～6 | 6 | 48 | 35 | 4 | 6,720 | 6 |

全コイル数・全seedのCMA評価は67,200である。

### 10.4 SDF方式のcount-scaled探索予算

組み合わせ数と連続次元がコイル数とともに増えるため、population、generation、restart、局所候補数を増加させる。

| coils | dimension | population | generations | restarts | CMA eval/seed | L-BFGS候補/seed |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 11 | 48 | 35 | 4 | 6,720 | 6 |
| 3 | 12 | 56 | 45 | 5 | 12,600 | 7 |
| 4 | 13 | 64 | 55 | 6 | 21,120 | 8 |
| 5 | 14 | 72 | 65 | 7 | 32,760 | 9 |
| 6 | 15 | 80 | 75 | 8 | 48,000 | 10 |

seed 411は2～6、seed 823と1237は3～6を探索した。全CMA評価は350,160である。予算は表現間で無理に同数へ揃えず、SDF側の設計次元に対応させた。

## 11. 最適化結果

### 11.1 コイル数別結果

| coils | 寸法 Dmax | 寸法 mean density | SDF Dmax | SDF mean density |
|---:|---:|---:|---:|---:|
| 2 | 13.172% | 4.8305e17 | 5.387% | 1.1247e17 |
| 3 | 15.186% | 4.1658e17 | 6.356% | 1.0429e17 |
| 4 | 15.851% | 1.0470e17 | 6.914% | 1.0138e17 |
| 5 | 16.086% | 1.0451e17 | **5.281%** | 1.9116e17 |
| 6 | 17.402% | 1.1464e17 | 7.731% | 1.0101e17 |

全体最良は、寸法が2コイルで13.1716%、SDFが5コイルで5.2810%である。サロゲート予測上のSDFの相対的Dmax低減は約59.9%である。

### 11.2 寸法方式の最良候補

| 項目 | 値 |
|---|---:|
| coils | 2 |
| selected seed | 823 |
| `Dmax` | 0.1317156 |
| mean Bohm flux | 7.6326e20 m^-2 s^-1 |
| mean density | 4.8305e17 m^-3 |
| `llcoil` | 0.554308 |
| `rrc` | 9.523246 |
| `rrce` | 20.779846 |
| `zzc` | 0.300914 |
| `pp` | 2839.5479 |
| `pp0` | 0.0867275 |

コイル中心は `(r,z)=(9.80040,14.57807)`、`(15.42870,14.57807)`、サイズは両方0.554308である。`llcoil`下限、`rrc`上限、`zzc`下限、`pp0`上限近傍であり、境界activeな解である。

### 11.3 SDF方式の最良候補

| 項目 | 値 |
|---|---:|
| coils | 5 |
| selected seed | 823 |
| `Dmax` | 0.0528104 |
| mean Bohm flux | 3.2971e20 m^-2 s^-1 |
| mean density | 1.9116e17 m^-3 |
| base `llcoil` | 0.999181 |
| `rrc` | 2.518202 |
| `rrce` | 22.194031 |
| `zzc` | 4.690185 |
| `pp` | 1681.0017 |
| `pp0` | 0.0867033 |
| height span | 2.995687 |
| size span | 0.890828 |
| spacing std | 2.837290 |

| coil | r center | z center | size |
|---:|---:|---:|---:|
| 1 | 3.245565 | 17.692434 | 1.444595 |
| 2 | 6.330167 | 18.381067 | 1.221888 |
| 3 | 7.731167 | 18.693840 | 0.999181 |
| 4 | 15.792021 | 20.493416 | 0.776474 |
| 5 | 16.664165 | 20.688122 | 0.553767 |

この候補は不等間隔、外向きに高くなるコイル中心、外向きに小さくなる断面を組み合わせる。`rrc`下限、`zzc`上限、`pp0`上限、高さspan上限、最小・最大サイズ境界近傍である。

## 12. 結果の解釈

### 12.1 このケースから言えること

- 同一の現行データセットでも、SDF生成器を用いることで寸法ベクトルでは表せない不等間隔・高さ傾斜・サイズ傾斜の候補をサロゲートへ入力できる。
- count-scaled CMA-ESとL-BFGSを組み合わせると、SDFサロゲート上では寸法方式より低い `Dmax` の候補を得た。
- 120 epoch、物理線形z-score、密度shape+inventory Loss、r=0反射paddingの組み合わせにより、過去の不連続・低振幅問題より滑らかな空間分布を得た。
- 寸法モデルは密度場のstructure-holdout relative L2でSDFモデルより良く、規則配置内の密度補間では依然として強いbaselineである。

### 12.2 まだ言えないこと

- `5.281%` はICP真値ではなくSDFサロゲートの予測値である。
- 柔軟SDF候補は、独立な不等間隔・高さ・サイズ変化を含む教師データで学習されていない。
- 寸法モデルとSDFモデルは候補依存の校正誤差が異なる。両モデルの予測値をそのまま同一真値として比較できない。
- コイル数増加に対して `Dmax` が単調改善しないことは、物理最適性だけでなく、探索難度、密度閾値、モデル外挿、表現校正の影響を含む。
- ICP検証誤差、最適化regret、実機性能は未測定である。

### 12.3 重要な校正監査

同じ規則配置候補を両モデルへ入力した過去の監査では、`r=0–15` の予測偏差が寸法モデル約3.03%、SDFモデル約32.1%となった例がある。これは表現別モデルの目的値が候補によって大きくずれる可能性を示す。

したがって、SDFの優位性を学会・論文で主張する条件は次である。

1. 寸法・SDFそれぞれの上位候補を同じICP条件で再解析する
2. ICPで `Dmax`、平均密度、予測誤差を再計算する
3. 各サロゲートのabsolute validation errorを比較する
4. 各方式の最良ICP値に対するoptimization regretを比較する
5. 複数初期値・複数seedで構造傾向の再現性を確認する

## 13. 高忠実度ICP検証プロトコル

各representationについて、最低限次を再解析する。

- 各コイル数2～6の最良候補
- 全体上位候補を追加し、合計8候補以上
- 境界activeな候補
- 密度閾値に近い候補

同じ格子、ガス、周波数、境界条件、収束判定を使用し、次を保存する。

| 指標 | 定義 |
|---|---|
| ICP `Dmax` | ICP再解析場から同じ200 bin・10層で再計算 |
| validation error | `abs(Dmax_surrogate - Dmax_ICP)` |
| density feasibility | ICPの平均密度が1e17以上か |
| regret | 各比較集合の最良ICP `Dmax` との差 |
| field error | `ne/ni/Te` のウェハ近傍profile誤差と2D relative L2 |

現在の `icp_validation_manifest.csv` は入力候補一覧まで生成済みだが、`icp_status` はpendingである。

## 14. 再現手順

### 14.1 設定生成

```powershell
.venv-torch\Scripts\python.exe experiments\icp_stage4\scripts\generate_icp_stage4_axisymmetric_neumann_v4.py
.venv-torch\Scripts\python.exe experiments\icp_stage4\scripts\generate_icp_stage4_axisymmetric_dimension_v4.py
```

### 14.2 学習

```powershell
.venv-torch\Scripts\plasma-surrogate.exe benchmark run `
  --config configs\experimental\icp_stage4\generated_axisymmetric_neumann_v4\benchmark_icp_stage4_axisymmetric_neumann_v4.yaml

.venv-torch\Scripts\plasma-surrogate.exe benchmark run `
  --config configs\experimental\icp_stage4\generated_axisymmetric_dimension_v4\benchmark_icp_stage4_axisymmetric_dimension_v4.yaml
```

再現性の基準はrun内の `resolved_config.yaml` とcheckpoint metadataである。

### 14.3 最適化

実行器は次である。

```powershell
.venv-torch\Scripts\python.exe experiments\icp_stage4\scripts\optimize_bohm_flux_hybrid_cmaes_lbfgs_v1.py `
  --dimension-run runs\icp_stage4_axisymmetric_dimension_v4 `
  --sdf-run runs\icp_stage4_axisymmetric_neumann_v4 `
  --coil-counts 2 3 4 5 6 `
  --wafer-layers 10 `
  --radial-min 0 --radial-max 20 `
  --radial-bins 200 --radial-binning uniform_radius
```

本比較のmultiseed・count-scaled予算は単一コマンドの既定値ではない。第10節の予算でseed別runを実行し、各コイル数のbest feasible candidateを集約している。

## 15. 参照成果物

### 学習設定とcheckpoint

- [寸法モデル resolved config](../runs/icp_stage4_axisymmetric_dimension_v4/resolved_config.yaml)
- [SDFモデル resolved config](../runs/icp_stage4_axisymmetric_neumann_v4/resolved_config.yaml)
- [寸法 checkpoint metadata](../runs/icp_stage4_axisymmetric_dimension_v4/models/unet/eval_protocol/structure_holdout/checkpoints/meta.json)
- [SDF checkpoint metadata](../runs/icp_stage4_axisymmetric_neumann_v4/models/unet/eval_protocol/structure_holdout/checkpoints/meta.json)

### 空間分布評価

- [寸法 ne空間レポート](../runs/icp_stage4_axisymmetric_dimension_v4/models/unet/eval_protocol/structure_holdout/eval/ne_spatial_report/index.md)
- [SDF ne空間レポート](../runs/icp_stage4_axisymmetric_neumann_v4/models/unet/eval_protocol/structure_holdout/eval/ne_spatial_report/index.md)
- [寸法 全物理量集約CSV](../runs/icp_stage4_axisymmetric_dimension_v4/models/unet/eval_protocol/structure_holdout/eval/spatial_distribution_summary.csv)
- [SDF 全物理量集約CSV](../runs/icp_stage4_axisymmetric_neumann_v4/models/unet/eval_protocol/structure_holdout/eval/spatial_distribution_summary.csv)

### 最適化

- [寸法 r=0–20 最適化](../runs/icp_stage4_axisymmetric_dimension_r0_20_multiseed_v2/index.md)
- [SDF r=0–20 最適化](../runs/icp_stage4_axisymmetric_flexible_size_sdf_count_scaled_multiseed_v1/index.md)
- [寸法/SDF比較](../runs/icp_stage4_axisymmetric_dimension_vs_sdf_r0_20_v2/index.md)
- [寸法 ICP validation manifest](../runs/icp_stage4_axisymmetric_dimension_r0_20_multiseed_v2/icp_validation_manifest.csv)
- [SDF ICP validation manifest](../runs/icp_stage4_axisymmetric_flexible_size_sdf_count_scaled_multiseed_v1/icp_validation_manifest.csv)

### ICP学会本番用SDF図

- [SDF最良候補の物理パーツ・計算領域・モデル入力union SDF](../reports/icp_conference_materials/axisymmetric_dimension_sdf_bohm_optimization_model_case_v1/index.md)

## 16. 後続検証で変更時に必ず記録する項目

このモデルケースを派生させる場合は、少なくとも次をrun metadataへ残す。

- dataset hash / index、ignited/off-state policy
- split case IDs、group IDs、seed
- target transformとscaler fit scope
- 構造チャンネル名、順序、単位、符号規約、sourceのtau
- モデルarchitecture、r=0 padding、密度head
- Lossの物理量別内訳とケース集約法
- epoch、optimizer、checkpoint選択値
- testのcase-macro median/p90/worst
- 最適化半径・高さ範囲、binning、面積重み
- 密度閾値、smooth objective、最終rankの定義
- 探索変数、bounds、製造制約、設計次元
- coil count別のpopulation/generation/restart/seed数
- surrogate最適値とICP再解析値を別列で保存
- 境界active、training-support距離、OOD判定

この記録を満たすことで、単なる「Lossが低い」「最適化値が良い」ではなく、入力表現、推論品質、探索能力、物理検証を分離して比較できる。
