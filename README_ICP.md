# ICP正式版U-Net仕様

## 正式版の識別子

| 項目 | 正式値 |
|---|---|
| 正式名称 | ICP Axisymmetric Response-Scale U-Net v4 |
| case名 | `icp_stage4_axisymmetric_neumann_v4` |
| 構造特徴プロファイル | `icp_coil_sdf_source_mean_v3` |
| 設定 | `runs/rebuild_20261221/production/icp/configs/unet/union_sdf.yaml`（[生成手順](#10-現行基盤での再実行)） |
| 今回の学習済run | `runs/rebuild_20261221/production/icp/unet/union_sdf` |
| 比較基準 | `icp_stage4_count_neutral_sdf_v3` |

この文書を、現行ICP U-Netの目的、入力契約、学習設定、評価方法の正式な参照先とする。

寸法表現とSDF表現の学習条件、空間評価、`r=0--20` Bohmフラックス最適化、探索予算、結果、適用限界を一つの再利用可能なケースとしてまとめた詳細仕様は、[ICP軸対称U-Net：寸法／SDF表現とBohm最適化のモデルケース](docs/icp_axisymmetric_dimension_sdf_bohm_model_case.md)を参照する。

U-Net固定対照からUNO/CNO/FFNO/FNOへ展開した現行operatorケース、とくにSDFを
使った構造最適化用UNOのデータ契約、物理head、軸対称境界、coarse response、
学習・選抜・評価・最適化接続を第三者が再現するための正式な補足仕様は、
[ICP SDF構造最適化用operator学習：再現仕様](docs/icp_sdf_operator_training_for_structure_optimization.md)
を参照する。
同仕様書にはUNO、CNO、FNO、FFNO各backboneのblock数式、spectral filter、
factorization、multiresolution経路、実装version、および共通物理response headの
厳密な変換式も含む。

ICP学会発表で採用する最適化結果は、
[ICP学会採用版：UNO Dimension–SDF Bohm最適化](reports/icp_conference_materials/adopted_optimization/index.md)
を正式な入口とする。採用ケースはtraining seed 1237、optimizer seed 8191、
コイル数2–6、一辺`1.0–1.44492`、Dimension 7,040 trial、SDF 56,320 trialである。
図、平均0%偏差アニメーション、数値CSV、machine-readable manifest、再現元runを
同入口から参照する。

ICP学会で正式採用するUNOのDimension / SDF学習結果、SDF説明、最適化結果を
横断して探す場合は、[ICP学会正式採用資料](reports/icp_conference_materials/ADOPTED_MATERIALS.md)
を最上位入口とする。学習曲線と電子密度の真値・予測・符号付き誤差については、
[UNO Dimension / SDF学習結果：正式採用版](reports/icp_conference_materials/uno_representation_model_details/index.md)
を参照する。
NN系とNO系のモデル精度を物性別に比較する場合は、
[ICP Dimension / SDF モデルファミリー別RMSE](reports/icp_conference_materials/model_family_rmse/index.md)
を参照する。同ページではGEC-CCP正式図と同じ色・記号規則を使用し、
Dimension入力とSDF入力を別図としている。
DimensionとSDFの総合学習精度を簡潔に示す正式主図と発表用説明文は、
[Dimension / SDF学習精度・学会正式採用ガイド](reports/icp_conference_materials/model_family_rmse/ADOPTION_GUIDE.md)
を参照する。

同一条件で学習した寸法パラメータ版との比較は、[寸法表現とSDF表現の比較レポート](runs/icp_stage4_axisymmetric_representation_v4_comparison/index.md)を参照する。規則配置内の密度補間では寸法版、生成構造を扱う最適化ではSDF版という利用範囲を区別する。

不等間隔・高さ傾斜・サイズ傾斜を許容し、コイル数に応じて探索予算を増やした最適化比較は、[flexible-SDF最適化比較](runs/icp_stage4_axisymmetric_flexible_size_sdf_vs_dimension_v1/index.md)に分離する。これは学習範囲外候補を含む探索実験であり、正式採用にはICP再解析を必要とする。
旧runは再現記録として残すが、新しい推論・構造最適化の既定値には使用しない。

## 1. 目的

本モデルは、コイル構造とプロセス条件からICPプラズマの二次元定常分布を推論するサロゲートである。

\[
(p_p,p_{p0},G(r,z))
\xrightarrow{F_\theta}
(n_e(r,z),n_i(r,z),T_e(r,z),\phi(r,z))
\]

主な利用目的は次の二つである。

1. 未学習の構造グループに対するプラズマ空間分布の高速推論
2. 学習済みモデルとSDF構造生成器を接続した、製造可能なコイル配置・プロセス条件の候補探索

下流の正式な最適化問題は、ウェハ近傍のBohmフラックス最大局所偏差の最小化である。

\[
\Gamma_B(r)=n_i(r)\sqrt{\frac{eT_e(r)}{m_{Ar^+}}},\qquad
D_{\max}=\max_r\left|\frac{\Gamma_B(r)}{\langle\Gamma_B\rangle_A}-1\right|
\]

ここで `r=0--20`、ウェハ近傍10層を評価し、平均密度
`>= 1e17 m^-3`を実行可能条件とする。Bohm目的関数は学習Lossには混ぜず、学習済み分布から計算する。

### 対象外

- 時間発展・放電着火過程の推論
- 学習データにないガス種・周波数・装置トポロジーの保証
- ICP高忠実度解析を省略した物理最適解の確定
- SDF画素の自由編集による製造不能形状の生成

## 2. データ契約

| 項目 | 内容 |
|---|---|
| データセット | `data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1` |
| 使用index | `index_ignited.csv` |
| 使用ケース | ignited 359ケース |
| グリッド | `440 x 600`、軸対称 `r-z` セル中心格子 |
| 出力 | `ne [m^-3]`, `ni [m^-3]`, `Te [eV]`, `phi [V]` |
| プロセス入力 | `pp`, `pp0` |
| 構造入力 | union SDFとcount-neutral source場 |
| split | 構造グループ単位の`structure_holdout` |
| split seed | 51 |
| ケース数（structure_holdout） | train 287 / validation 36 / test 36 |
| 構造グループ数 | train 48 / validation 6 / test 6 |

`case_g012_op01`の消灯状態は正式学習集合から除き、別のoff-state監査対象とする。
画素ランダム分割や同一構造のoperationだけを分ける分割は、構造一般化性能を過大評価するため使用しない。

## 3. 構造特徴量化

正式入力チャンネルは次の7チャンネルである。

| チャンネル | 種別 | 意味 |
|---|---|---|
| `x`, `y` | 静的 | 物理座標 |
| `mask_plasma` | 静的 | プラズマ計算領域 |
| `distance_signed` | 静的 | プラズマ境界の符号付き距離 |
| `distance_any` | 静的 | 境界近接距離 |
| `part_sdf_union` | ケース依存 | 全有効コイルの和集合SDF |
| `part_source_mean` | ケース依存 | 等強度コイルの平均近接場 |

### 3.1 union SDF

各コイルマスクの和集合から符号付き格子距離を生成する。
部品番号や入力順序に依存せず、境界位置、コイル数、間隔、連結成分を同一の空間場として表現する。
寸法ベクトル`llcoil, rrc, rrce, zzc, nncoil`はモデルへ直接入力しない。

### 3.2 count-neutral source場

コイルごとの距離を`d_i(r,z)`、有効コイル数を`N`として、次の滑らかな場を使用する。

\[
S_{mean}(r,z)=\frac{1}{N}\sum_{i=1}^{N}\exp\left(-\frac{d_i(r,z)}{\tau}\right),
\qquad \tau=4\ \text{grid cells}
\]

union SDFだけではencoderの縮小後に近接部品数の違いが見えにくくなる。
一方、単純和`part_source_sum`はコイル数を増やすだけで入力振幅が増える。
正式版では平均場を使い、配置情報を残しながらコイル数による自動的な振幅増加を除く。

### 3.3 スケーリング

- 座標・距離・SDFの統計量はtrain splitだけでfitする。
- 空間特徴はプラズマ領域と境界bandを対象にz-score化する。
- `pp`, `pp0`はtrain splitでrobust scalingする。
- ケース間で構造チャンネルが実際に変化すること、有限値、チャンネル順、SDF符号を前処理時に検証する。

## 4. モデル構造

正式モデルはベンチマーク上はU-Netとして登録されるが、実体は
`response_scale`型のskip-free encoder-decoderである。

- backend: PyTorch
- base channels: 32
- encoder channels: 32, 64, 128, 128
- 3x3 convolutionとGELU
- stride 2を4段使用
- skip connectionなし
- 低解像度responseを1/4格子までdecode
- 最終出力は固定bilinear補間で元の`440 x 600`へ復元

skip connectionを使用しない理由は、SDF境界や部品線を物性分布へ直接転写しにくくし、
プラズマ応答の長波長・連続分布を優先するためである。

### 4.1 密度head

`ne`, `ni`は独立な任意実数場として出力しない。
正の共通密度振幅`A`、正規化shape`S`、5%以内の荷電不均衡`delta`から構成する。

\[
\langle S\rangle_{plasma}=1,\qquad
n_e=A S(1-\delta),\qquad
n_i=A S(1+\delta),\qquad |\delta|<0.05
\]

これにより正密度、準中性、ケース全体の密度スケールと空間shapeの分離をモデル構造で表現する。
`Te`, `phi`は共有featureから直接出力する。

### 4.2 軸対称境界

セル中心格子の最初の半径位置は`r=0.025`である。
`r=0`側の全3x3 convolutionは、`r=-0.025`のghost cellへ最初の内部セルを反射する。

\[
\left.\frac{\partial q}{\partial r}\right|_{r=0}=0
\]

これは軸対称Neumann条件のセル中心離散化である。
外側r境界と上下z境界は従来どおりzero paddingとする。

## 5. 物理量変換とLoss

### 5.1 ターゲット変換

`ne`, `ni`, `Te`, `phi`はすべて物理値のまま線形z-score化する。

- `value_transform: identity`
- `scaler: zscore`
- `fit_scope: plasma_only`
- `clip.mode: none`
- 対数変換なし
- quantile clipなし

逆変換後の物理空間評価を必須とし、標準化空間Lossだけで精度を判断しない。

### 5.2 教師Loss

- plasma mask内だけを評価
- Huber Loss、`delta=1`
- ケースごとの平均を取ってからbatch平均する`sample_mean`
- 4物性の固定重みはすべて1
- physics lossなし
- gradient/multiscale training lossは0

`Te`, `phi`は標準化空間のpointwise Huberを使う。
`ne`, `ni`は物理線形空間でshapeとinventoryへ分解する。

\[
L_n=L_{shape}+L_{inventory}
\]

\[
L_{shape}=Huber\left(\frac{\hat n}{\langle\hat n\rangle}
-\frac{n}{\langle n\rangle}\right)
\]

\[
L_{inventory}=Huber\left(
\frac{2(\langle\hat n\rangle-\langle n\rangle)}
{|\langle\hat n\rangle|+|\langle n\rangle|+\epsilon}
\right)
\]

shapeとinventoryの重みは1:1である。
これにより、滑らかな平均分布だけを出して低Lossになることと、分布shapeだけ合って絶対密度がずれることを同時に防ぐ。

## 6. 学習設定

| 項目 | 正式値 |
|---|---:|
| epoch | 120 |
| batch size | 16 cases |
| optimizer | AdamW |
| learning rate | `3e-4` |
| betas | `(0.9, 0.999)` |
| weight decay | `1e-4` |
| schedule | cosine |
| warmup | 0 |
| model seed | 411 |
| checkpoint選択 | validation loss最小 |

正式runではログ上epoch 105、すなわち106回目の学習passが選択され、
best validation lossは`0.0636716`であった。

## 7. 評価方法

### 7.1 checkpoint選択とtestの分離

checkpointはvalidation lossだけで選択し、test scoreをモデル選択に使用しない。
最終評価は未学習構造グループのtest 35ケースに対して行う。

### 7.2 標準指標

全画素一括R2だけでなく、各物性・各ケースについて次を計算する。

- plasma内physical relative L2
- 変換空間Huber
- gradient relative L2
- 2倍・4倍スケールrelative L2
- 平均値・積分値の相対誤差
- shape correlation
- 物理上下限への張り付き率

集約はケース別`median`, `p90`, `worst`を使用する。
各物性についてmedian、p90、worstケースの真値・予測値・絶対誤差図を保存する。

leaderboardの補助quality scoreは、pointwise Huberにgradient weight 0.10、
2/4スケール平均pool weight 0.05、p90 weight 0.25、worst weight 0.10を加えた
`spatial_huber_case_balanced_v2`である。これは評価指標であり、学習Lossではない。

### 7.3 今回の再学習結果

保留構造6群36件に対するSDF入力U-Netの結果。検証損失でepoch 102を選択した。

| 物性 | plasma内R² | physical rel. L2 median | p90 | worst |
|---|---:|---:|---:|---:|
| `ne` | 0.96069 | 0.17336 | 0.24243 | 1.99241 |
| `ni` | 0.96082 | 0.17084 | 0.24371 | 1.98712 |
| `Te` | 0.98851 | 0.04435 | 0.06682 | 0.09564 |
| `phi` | 0.97634 | 0.05577 | 0.07313 | 0.09881 |

電子密度の勾配相対L2は中央値0.31451、p90が0.35927。
`case_g039_op02` では電子密度の相対L2が1.99241と大きい。
同じ格子と分割で再学習した寸法入力U-Netは電子密度の相対L2中央値0.09473、
最悪1.14687。同じ設定での再学習でも数値が変わるため、保存物と対応させて読む。

### 7.4 旧正式runの記録

| 物性 | plasma内R2 | physical rel. L2 median | p90 | worst |
|---|---:|---:|---:|---:|
| `ne` | 0.9713 | 0.1492 | 0.1886 | 1.7792 |
| `ni` | 0.9715 | 0.1493 | 0.1876 | 1.7754 |
| `Te` | 0.9895 | 0.0417 | 0.0668 | 0.0914 |
| `phi` | 0.9809 | 0.0516 | 0.0693 | 0.0860 |

電子密度のgradient relative L2はmedian `0.2753`、p90 `0.3429`である。
旧v3に対して電子密度physical relative L2はmedianで18.7%、p90で25.6%、
gradient relative L2はmedianで33.9%改善した。

一方、低密度worstケース`case_g039_op02`では電子密度physical relative L2が`1.7792`である。
shape correlationが高くても絶対密度を過大予測するため、低密度・消灯近傍では正式モデルを無条件に採用しない。

## 8. 正式な利用範囲

### 採用する用途

- 現行ICPデータセット内の`pp`, `pp0`補間
- コイル数2--6、等強度・共通高さを基本とする構造の分布推論
- SDF構造生成器を介した候補探索
- ICP再解析へ渡す上位候補の絞り込み

### 必ずICP再解析する用途

- 学習集合にない不等間隔配置
- 訓練範囲境界付近の`pp`, `pp0`
- 平均密度閾値ぎりぎりの候補
- 低密度状態
- 最終的な物理性能、検証誤差、optimization regretの報告

### 現時点で対応しない構造自由度

- コイルごとの独立電流・ON/OFF
- コイルごとの独立高さ
- 傾斜・非矩形断面・異なる断面寸法

これらを最適化変数へ追加する場合は、対応する教師データと入力表現を先に追加する。

## 9. 旧正式runの最適化結果

正式U-Netを固定し、`r=0--20`、200 uniform-radius bins、3 seedで
コイル数2--6を探索した。最良は5コイルで、予測最大偏差`10.21%`、
平均密度`1.0035e17 m^-3`である。

ただし密度閾値に対する余裕が0.35%しかないため、5コイルと、
偏差`10.39%`・平均密度`1.0600e17 m^-3`の6コイル候補をICPで再解析する。

## 10. 現行基盤での再実行

旧結果と区別できる保存先を使う。以下はリポジトリ直下の PowerShell で GPU 版 PyTorch と
`cmaes` を導入した環境を使う例。学習と最適化には教師データのルートを指定した実験設定を使う。

```powershell
$py = ".venv-torch/Scripts/python.exe"
$scripts = "experiments/icp_stage4/scripts"
$icp = "runs/rebuild_20261221/production/icp"
$roots = @("--config-root", "$icp/configs", "--run-root", "$icp/operators", "--unet-root", "$icp/unet")
& $py "$scripts/run_icp_axisymmetric_operator_case_v1.py" @roots --stage generate
& $py "$scripts/run_icp_axisymmetric_operator_case_v1.py" @roots --stage all
```

`--unet-root` を指定すると両表現の U-Net も先に学習する。各学習はソース・設定を `.records` に保存して実行し、再開時は完了記録と設定・ソースの保存内容を照合する。

`all` は UNO、CNO、FFNO、FNO の両表現で候補を選び、本学習の seed 411、823、1237 を比較する。
各表現・方式の検証集合の `validation_selection_value` が最小の保存モデルで、
コイル数に応じて探索予算を増やす Bohm 最適化を行う。同点では小さい seed を使う。
学習までを `--stage final` で完了した場合は `--stage optimize` で最適化を開始する。既存の探索結果がある場合は上書きしない。結果は `operators/optimization/<方式>` に保存する。
最適化では `Predictor.load` が検証した格子、条件順、固定特徴、変換と凍結モデルを再利用し、
設計変数からの勾配が必要なコイル特徴と送出は PyTorch で計算する。

本学習の24件が揃ったら、検証値で選んだ8件の保留テスト図をまとめられる。
`final_manifest.json` と各実行記録を照合し、保存済みの中央値付近と誤差の大きなケースを新しいフォルダに集める。

```powershell
& $py "$scripts/collect_operator_case_spatial_plots.py" --config-root "$icp/configs" --run-root "$icp/operators" --out-root "$icp/spatial"
```

ICP の r、z とコイル寸法は cm。軸対称の半径区間 0〜20 は 0〜20 cm に対応する。
この学習条件の保存格子で座標単位欄が空の場合も、m と仮定した物理演算には使わない。

学会採用時の探索条件を再実行する場合は、両表現で UNO の学習 seed 1237 を固定する。
次の 2 回は探索予算が異なる。通常の 4 方式比較とは別の実験として扱う。

```powershell
$out = "$icp/optimization_size_min1_uno_train1237_optseed8191"
$search = @(
  "--dimension-run", "$icp/operators/final/dimension/u_no/seed_1237",
  "--sdf-run", "$icp/operators/final/union_sdf/u_no/seed_1237", "--out-dir", $out,
  "--coil-counts", 2, 3, 4, 5, 6, "--wafer-layers", 10, "--radial-min", 0, "--radial-max", 20,
  "--radial-bins", 200, "--radial-binning", "uniform_radius", "--density-threshold", "1e17",
  "--search-strategy", "sobol_bipop", "--population-size", 16, "--cma-restarts", 4,
  "--lbfgs-steps-per-stage", 20, "--min-edge-gap-size-fraction", 0.5, "--coil-size-min", 1.0, "--seed", 8191
)
& $py "$scripts/optimize_bohm_flux_hybrid_cmaes_lbfgs_v1.py" @search --representations dimension `
  --sobol-candidates 128 --cma-generations 20 --lbfgs-candidates 6 --trust-fraction 0
& $py "$scripts/optimize_bohm_flux_hybrid_cmaes_lbfgs_v1.py" @search --representations union_sdf `
  --sobol-candidates 1024 --cma-generations 160 --lbfgs-candidates 24 --trust-fraction 0.25 --enable-size-slope
```

各表現の `summary.json` にモデル・実効 seed・重みのハッシュ、探索条件、最良予測を記録する。
`density_feasible` と `boundary_flags` を確認し、`icp_validation_manifest.csv` に挙げた候補を
外部の高忠実度計算で検証するまではサロゲート上の予測として扱う。

### U-Net v4 による正式条件の再計算

前記の `--unet-root` で学習した2モデルを使う。寸法側は等間隔・共通高さ、SDF側は
共通高さで半径方向の配置を個別に探索する。両者は探索空間・予算が異なる。
SDFの直接座標探索では過去の最良候補を読み込まない。
別条件の `spacing_modes` で既知の物理設計を初期候補に含める場合のみ
`--incumbents` でコイル数ごとに1行の `best_by_coil_count.csv` を指定する。
コイル中心、寸法・処理条件、傾斜の実値が必要となる。

```powershell
$v4 = "$icp/unet"
$domain = @("--coil-counts", 2, 3, 4, 5, 6, "--wafer-layers", 10,
  "--radial-min", 0, "--radial-max", 20, "--radial-bins", 200,
  "--radial-binning", "uniform_radius", "--density-threshold", "1e17")
& $py "$scripts/optimize_bohm_flux_hybrid_cmaes_lbfgs_v1.py" @domain `
  --dimension-run "$v4/dimension" --sdf-run "$v4/union_sdf" --representations dimension `
  --out-dir "$v4/optimization" --population-size 32 --cma-generations 25 --cma-restarts 3 `
  --lbfgs-candidates 4 --lbfgs-steps-per-stage 20 --seed 411
& $py "$scripts/optimize_bohm_flux_sdf_hierarchical_layout_v1.py" @domain `
  --run-dir "$v4/union_sdf" --out-dir "$v4/optimization/union_sdf" --seeds 411 823 1237 `
  --center-parameterization direct_ordered --max-height-offset 0
$results = @("--dimension-result", "$v4/optimization/dimension", "--sdf-result", "$v4/optimization/union_sdf")
& $py "$scripts/plot_best_bohm_profile_high_resolution.py" @results --out-dir "$v4/profiles"
& $py "$scripts/summarize_bohm_representation_validation.py" @results --out-dir "$v4/comparison"
```

順位には10層のBohmフラックスを半径方向200等分で面積加重した最大偏差を使う。
`profiles` の全格子表示および等面積128分割は分布の確認用。
外部再解析の候補と未測定の誤差を `comparison/optimized_candidate_icp_validation_manifest.csv`
で確認する。今回の各結果は[基盤レビュー](docs/foundation_review.md)にまとめる。

## 11. 旧正式runの成果物

- [resolved設定](runs/icp_stage4_axisymmetric_neumann_v4/resolved_config.yaml)
- [leaderboard](runs/icp_stage4_axisymmetric_neumann_v4/leaderboard.csv)
- [電子密度空間分布評価](runs/icp_stage4_axisymmetric_neumann_v4/models/unet/eval_protocol/structure_holdout/eval/ne_spatial_report/index.md)
- [全ケース空間評価](runs/icp_stage4_axisymmetric_neumann_v4/models/unet/eval_protocol/structure_holdout/eval/spatial_distribution_by_case.csv)
- [正式Bohm最適化](runs/icp_stage4_axisymmetric_neumann_v4/bohm_flux_optimization_r01_r0_20_n2_6_v1/index.md)
- [寸法モデルとの1D分布比較](runs/icp_stage4_axisymmetric_neumann_v4/dimension_vs_sdf_1d_profile_r0_20_v1/index.md)

旧比較では寸法側とSDF側で学習時点が異なる。今回のU-Net比較は両側を同じ境界条件・分割で
各120 epoch学習し直した。[基盤レビュー](docs/foundation_review.md)に保留評価を示す。
設計探索の自由度・予算は両側で異なるため、最適値の差から入力表現だけの効果は判断できない。
