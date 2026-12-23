# 学習とモデル

## 実行名、種別、共通設定

[導入手順](../README_mainline.md)に従い、プロジェクト直下で次の例を試せます。

```sh
python -m plasma_surrogate models --json
python -m plasma_surrogate fit --config configs/examples/table.yaml
python -m plasma_surrogate predict --config configs/examples/table.yaml
python -m plasma_surrogate evaluate --config configs/examples/table.yaml
```

`models` の各キーは実行名です。種別を示す `kind` を省略すると実行名を種別に使います。別名を付ければ同じ種別で設定の異なる学習を比較できます。次の抜粋は表入力の設定に対し、隠れ層の異なる二つのモデルを指定する例です。複数対象の比較では、対象・領域に適した主要指標を `eval.primary_metric` に明示してください。

```yaml
seed: 7
train:
  epochs: 20
  lr: 0.001
models:
  narrow:
    kind: global_mlp
    model_cfg:
      hidden: [16]
    selection:
      mode: best_val_loss
  wide:
    kind: global_mlp
    model_cfg:
      hidden: [64]
    selection:
      mode: best_val_loss
```

- `seed` はモデルの初期化に使います。データ生成や分割の seed はそれぞれ独立です。
- `train` は学習の共通設定です。損失は `train.loss`、物理項は `train.physics`、格子と POD のバッチは `train.unet_like.batch_size_cases` で指定します。
- 各 `models.<実行名>` に学習回数 `epochs`、学習率 `lr`、検証による選択 `selection`、数値構造 `model_cfg`、必要な場合は `input_features`、`phi_mode`、`phi_hybrid_steps` を置きます。個別に指定した値が優先されます。SIREN 座標 MLP と POD 残差座標 MLP は学習回数・学習率に固有の既定値を持つため、比較条件を揃える場合は個別に明示してください。
- 学習全体で最低 1 epoch が必要です。段階学習は個別の段階を 0 epoch で省けます。未対応のキーやバックエンドを指定した場合は、エラーに示された種別と設定箇所を確認してください。

## モデルの選択

`core/model_specs.py` の `ModelSpec` が使用可能な条件、入力形式、必要な特徴、予測の引数とバックエンドを定めます。`models --json` で実際の登録を確認できます。`global_mlp` は NumPy、他の種別は任意依存の Torch を使います。Torch では CUDA が利用可能なら GPU を選びます。

| 種別 | 入力と計算の違い |
| --- | --- |
| `global_mlp`、`global_resmlp`、`global_densemlp` | `table_only` で条件から全格子を出力します。後二者はそれぞれ固定幅の残差結合と中間特徴の連結を使います。 |
| `unet`、`unetpp`、`unet_operator_v2` | 条件と格子特徴を使います。`unetpp` は `model_cfg.conv_cfg.attention_cfg.enabled` で注意機構を選択します。演算子版は各解像度の `use_film` に対応し、`final_normalization` は `none` または `group` です。 |
| `fno`、`ffno`、`u_no`、`cno`、`cno_operator_unet` | 条件と格子特徴を使う演算子です。周波数モード、フィルタ、畳み込み、解像度の扱いは種別ごとに異なります。 |
| `coord_mlp_fourier`、`coord_mlp_siren`、`coord_mlp_pod_residual` | `coord_pack` の各点と条件を結びます。`preprocessing.coord_features.scaling.enabled: true` が必要です。POD 残差版は基底再構成に局所補正を加えます。 |
| `geom_deeponet_siren` | 座標ごとの幹ネットワークに、条件と構造記述子を処理した枝を組み合わせます。 |
| `deeponet_pod` | 表のみ、または条件に構造記述子を加えて係数を予測します。後者は `runtime.structure.adapter_mode: descriptor_branch` と記述子プロファイルを指定します。 |
| `deeponet_plasma` | 条件、座標、局所特徴を使います。非局所の構造差を伝える場合は `model_cfg.branch_mode` と `sensor_pool_mode` をともに `set_mlp_pool` にします。固定形状では `cond_only` と `moments` の組合せも選べます。 |

格子入力は `grid_pack`、座標 MLP と `deeponet_plasma` は `coord_pack` を使います。入力チャンネルと並びは保存済みの前処理と一致させます。モデルへ渡す変換済み特徴とは別に、損失・検証・評価が使う領域と境界距離は生の値で保持します。表入力だけのモデルにも `supervision_only` で領域を渡せます。ケース別の特徴と記述子はデータの `case_id` 順で対応付けます。ケースごとに領域が異なる場合は対象ケースのマスクと距離が必要です。

### POD

`model_cfg.basis.rank` で最大ランクを指定します。`energy_threshold` を使うと、対象別に累積エネルギーからランクを選び、`min_rank` で下限を設定できます。`coeff_std_floor_rel` は同じ対象の最大の係数尺度に対して下限を定め、微小なモードの寄与が過大になるのを防ぎます。これらの適合には学習集合だけを使います。係数損失の重みは `model_cfg.coeff_loss_weight` で指定し、場の損失と係数損失を分けて確認できます。

`deeponet_pod` は `branch.activate_last_hidden: true` で最終隠れ層にも活性化を適用します。記述子の `train_zscore` は学習ケースの行で適合します。

### 出力ヘッド

共通出力の既定は `model_cfg.output_heads.mode: shared` です。`fno`、`ffno`、`unet`、`unetpp`、`u_no`、`cno` では幹を共有し、出力側を分けられます。

- `role_grouped` は対象の `field_family` から群を決めます。
- `custom_groups` は `output_heads.groups.<群名>.targets` で対象を割り当てます。既定の `strict: true` では各対象が一つの群に属する必要があります。
- 群ごとに `output_heads.group_options.<群名>.head` を指定できます。`default` は 1×1 畳み込み、`spatial_refine` はその前に 3×3 畳み込みと GELU を置きます。
- `unet` の `causal_em` は指定した駆動量から応答を求める別の出力経路です。

## 損失と検証

`train.loss.protocol: plasma_surrogate_v3` はプラズマ領域の Huber 損失に勾配、複数解像度、境界項を加えます。`sample_mean` では先にケースごとに集約するため、領域の面積に比例してケースの寄与が増えるのを防げます。領域内の非有限値はエラーです。

- `train.loss.supervised.spatial.boundary_distance_channels` の既定は `[distance_any]` です。指定した全チャンネルの生の距離が必要で、絶対値の最小値で境界帯を決めます。
- `gradient_normalization: target_rms` は、勾配残差を同じケースの真値勾配の領域内 RMS で割ります。`gradient_epsilon` は分母の正の下限です。検証にも適用する場合は `selection.spatial` にも指定します。
- `train.loss.group_weighting.mode` の既定 `uniform_by_group` は対象群に均等配分し、群内の対象で等分します。`weighted_by_group` は全群の正の重みを `weights` で指定します。`uniform_by_target` は対象ごとの均等平均、`none` は単位重みの合計です。群を使う場合は対象ロールの定義が必要です。履歴の `loss_supervised_group_<群名>` で群別の寄与を確認できます。
- `positive` は評価時の符号診断に使います。損失へ正値制約を追加する設定ではありません。

`selection.mode` は次のいずれかです。

| 値 | 保存する状態 |
| --- | --- |
| `last` | 最後の epoch |
| `best_val_loss` | 検証損失が最小の epoch |
| `best_val_spatial_objective` | 学習集合で適合した変換後に、点・勾配・境界の RMSE とケース集計の中央値、90 パーセンタイル、最悪値から求めた検証目的が最小の epoch |

空間目的は既定で 5 epoch の準備期間があります。1 epoch の確認では `selection.warmup_epochs: 0`、`selection.eval_every_n_epochs: 1` を指定してください。最良値を選ぶ設定で有限な測定がなければ失敗します。

検証の `selection.group_weights` は群の比率、`selection.weights` は群内での対象の比率です。群を使わないときは対象への直接の比率になります。例えば密度 2 対象と温度・電位各 1 対象で群と群内の重みを等しくすると、対象別の実効重みは 1/6、1/6、1/3、1/3 です。4 対象を均等にするには群の重みを 2 対 1 対 1 にします。

`train/scalars/metrics.csv` の `selection_evaluated` と `val_balance_score` で測定した空間目的を確認します。`selected_epoch_flag` が立つ行にだけ `selected_epoch_score` を記録します。選定にテスト集合を使わず、選択した重みに戻してからテスト評価を行います。

## 物理項と電位

`train.physics.enabled` を有効にして、`train.physics.terms` に各項の正の重みを指定します。必要な対象は `train.physics.symbols` または一意な対象ロールから解決します。固定領域を前提にする物理項はケースごとに異なる領域では使えません。

| 項 | 必要な情報と計算 |
| --- | --- |
| `poisson` | 通常の正則化は変換後の電位に対する単位格子のラプラシアンの二乗平均です。端を複製し、プラズママスクでステンシル中心を選びます。連成 DeepONet の Poisson ヘッドは予測した補助ソースを利用できます。 |
| `boundary` | 固定格子で空でない Dirichlet マスクと境界電位を与えます。学習時の電位変換を適用します。 |
| `boundary_operator` | 電位、密度、温度、境界帯が必要です。配列勾配経路は `proxy`、または `prior_coeffs.E_n: 0` で外部演算子なしの `operator_prior` に対応します。連成 DeepONet は線形代理式または共有の教師格子を使います。教師 NPZ は指定キーを含む必要があります。 |
| `rho` | 格子モデルで `model_cfg.rho_eff_head: true` を使います。変換後の電位の負の単位格子ラプラシアンが教師です。 |

POD-DeepONet と `plain` の DeepONet は有効な物理項に対応しません。物理単位での PDE 残差には座標、単位、ソース、境界データの定義が必要です。

電位の後処理はモデルごとに `phi_mode` で指定します。`poisson_hybrid` は物理電位から導いた格子ソースを使い、学習した `rho_eff` はモデル空間の値として区別します。`hard_bc_embed` は有効領域内の空でない Dirichlet マスクと、指定点の有限な電位を必要とします。

## 保存と再利用

単独と比較の学習は `train.execution.train_split` を共有します。単独学習では `run_dir`、比較では `run_dir/models/<実行名>` 以下の分割ごとの場所が保存先です。

- `checkpoints/meta.json` に実行名 `model_id`、種別 `model_type`、実装固有の設定、実効 seed、選択した学習設定、予測条件、入力・対象のスキーマハッシュ、適合分割と前処理のハッシュが残ります。
- `checkpoints/weights.npz` に選択した状態を保存します。Torch のパラメータとバッファをまとめて復元し、POD の基底と平均、係数尺度も再利用します。復元時は保存状態のハッシュと、構築したモデルのキーや形状を照合します。
- `eval` にテストケースの ID、物理値の予測・真値、領域と評価結果が保存されます。内部の `evaluate_test=False` は候補選定時のテスト予測・採点を延期します。`retain_test_predictions=False` は評価済みの組を保存しない指定です。
- 新しい入力には保存したモデル、特徴、変換を一緒に使います。[推論と評価](05_inference_and_evaluation.md)に再利用の手順があります。以前の形式で完了した実験の再現には、その実験に対応するソースと設定を使ってください。
