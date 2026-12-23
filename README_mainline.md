# Plasma Surrogate

宣言した入力と予測対象から固定2次元格子のサロゲートを学習し、保存モデルで推論し、同じ評価条件で複数手法を比較する基盤です。条件表、空間入力、記述子、時刻・位相スナップショットを扱います。履歴を使う時系列モデルと新しい物理制約は将来範囲です。

## インストールと機能選択

Python 3.10 以上の仮想環境を使い、リポジトリ直下で以下を実行します。インストール後は `plasma-surrogate` と `python -m plasma_surrogate` のどちらでも同じコマンドを使えます。wheel を配布する場合は `python -m pip wheel . --no-deps -w dist` で作成します。別環境でその wheel をインストールし、利用するYAMLと入力データを別途用意してください。

```powershell
python -m pip install -e ".[dev]"
python -m plasma_surrogate models
```

一覧の入力区分・予測入力・バックエンド・提供状態からモデルを選びます。TorchモデルとOptuna探索を使う場合は追加依存をインストールします。モデル選択時に読み込むため、有効化のための環境変数は不要です。

```powershell
python -m pip install -e ".[torch,optuna,dev]"
python -m plasma_surrogate models --json
```

`table_only`は条件表、`table_plus_structure`は条件表と宣言した空間入力・記述子です。モデル一覧は静的な入力能力を示します。領域・境界値・物理係数などの必要性は、実際に選ぶ特徴、損失、評価、処理によって決まります。

## 実行方法

設定の最上位に `run_dir` と `models` を置きます。単独学習・比較・探索はすべて `fit` です。複数の実行名、`eval_protocol` または `eval` で比較、`sweep` で検証選定を行います。複数モデルの探索は `sweep.objective.model_id` で選定対象を指定します。検証と別軸テストが重なる場合、探索を軸ごとに実行してください。

旧YAMLとチェックポイントは旧ソースで再現できます。新しい実験には空の `run_dir` を選び、学習または下記の例から始めてください。新しい `run` は単独モデルに推論要求があるときに `fit → predict → evaluate` を実行します。順序を指定するなら `steps: [audit, prepare, fit, predict, evaluate, plot]` を使えます。

## 最初の実行

自己完結する合成例で、前処理・学習・推論・再評価を実行します。小規模な操作例であり、本番精度を示す設定ではありません。

```powershell
python -m plasma_surrogate run --config configs/examples/table.yaml
python -m plasma_surrogate plot --config configs/examples/table.yaml
```

結果は `runs/examples/table/` に保存されます。段階を分ける場合も同じ設定を使います。

```powershell
python -m plasma_surrogate audit --config configs/examples/table.yaml
python -m plasma_surrogate features --config configs/examples/table.yaml
python -m plasma_surrogate prepare --config configs/examples/table.yaml
python -m plasma_surrogate fit --config configs/examples/table.yaml
python -m plasma_surrogate predict --config configs/examples/table.yaml
python -m plasma_surrogate evaluate --config configs/examples/table.yaml
```

`audit`は入力の点検、`features`は幾何・特徴の生成です。使う特徴がなければ、`features`は理由付きの `skipped` を返します。点検でデータの修正や削除は行いません。`prepare`が必要な準備を組み合わせ、`fit`は前処理がなければ一度実行します。既存の前処理と入力が変わった場合は、明示的に前処理をやり直します。

本番・再現でパッケージソースと使用YAMLの本体も保存して実行する場合は、明示的に次の入口を使えます。`--config`を自分のYAMLへ置き換えてください。

```powershell
python experiments/foundation/run_frozen_task.py --task run --config configs/examples/table.yaml --output-root runs/recorded_example
```

`--task`は `run`、`fit`、`prepare` です。公開CLIと同じ処理を、保存したパッケージ・実行スクリプト・設定の実体から子プロセスで呼びます。`--output-root`は新規または空のディレクトリとし、ソース等を `execution_source/`、成果物を `run/` へ分けて保存します。YAML内の出力先はこの `run/` へ置き換え、入力パスは元YAMLの場所を基準に解決します。既存の記録先は上書きしません。

`execution.json`には実際のパッケージ読込元、依存版とハードウェア情報、同じCLI実行プロセスの前後設定を、`execution.log`には出力を残します。環境変数の記録は計算・並列数に関わる項目に限ります。Torchを使わない処理では未読込と記録し、実行境界の観測と各更新ステップの設定は区別します。データ本体と依存パッケージ本体は同梱せず、解決した外部パスと観測した版を記録します。

## 自分のCSVとNPZを使う

入力形式の最小例を生成できます。既存の出力先は上書きしません。

```powershell
python examples/create_temperature_dataset.py
python -m plasma_surrogate run --config configs/examples/own_csv_npz.yaml
python -m plasma_surrogate plot --config configs/examples/own_csv_npz.yaml
```

例の教師値は `temperature = 280 + 0.1 * power + 5 * x - 2 * y` [K] です。CSVには `case_id,axis,power,fields_npz`、各NPZには `[H,W]` の `temperature` を保存します。自分のデータでは次を置き換えます。

- `dataset.root`、CSV列、宣言した対象の名前・NPZキー・単位。
- `preprocessing` の分割、対象ごとの変換・適合領域。
- `models` に実行名と学習条件を書きます。実行名が実装名と異なるときは `kind` を指定し、数値実装に渡す値を `model_cfg` にまとめます。
- 推論時に取得できる条件と、選択したモデルが消費する空間入力。

全格子を対象にする条件表学習では、不要なplasmaマスクや誘電率を作る必要はありません。領域内で適合・学習・評価する場合は、その実領域を供給します。空間入力は既存のプロファイルをレシピとして選ぶか、順序付きチャンネルと `case_input_fields` の単位を宣言します。[データと入力](docs/02_data_contract.md)を参照してください。

条件とケース別の物性分布を入力する例は[own_material_field.yaml](configs/examples/own_material_field.yaml)です。CSV列を`case_id,axis,drive,fields_npz,structure_npz`とし、教師NPZへ`temperature_kelvin` [K]と`pressure_pa` [Pa]、入力NPZへ`conductivity` [S/m]を同じ`[H,W]`で保存します。固定の全格子を使う例なので、入力NPZへ領域マスクを重複保存する必要はありません。推論用`new_material.npz`も導電率だけを持ちます。実データの場所と推論条件を設定して通常の`run`入口で実行してください。座標は明示した正規化座標で、小さいUNetと80epochは操作例です。実問題の精度は用途に応じた保留条件で別に確認します。

YAMLの `run_dir`、データルート はYAMLの場所を基準に解決します。データ内の相対パスはデータルート、推論CSV内の構造パスはCSV、`checkpoint_dir`は`run_dir`が基準です。実行時の作業ディレクトリによって意味を変えません。

単独学習の分割は `preprocessing.scalers.fit_split`、比較の分割は `eval_protocol` で選びます。前処理は使用する分割だけを生成し、それぞれの学習ケースで変換を適合します。形状保留とCSVのグループ列の指定例は[YAML参照](docs/06_yaml_reference.md)にあります。

## 保存モデルから推論・再評価する

学習用YAMLを複製せず、要求する入力だけを指定できます。

```yaml
run_dir: /path/to/training_run
checkpoint_dir: checkpoints
inference:
  single:
    cond: {power: 250.0}
  qoi: {enabled: false}
```

操作ブロックがあれば実行し、`enabled: false`なら除外します。条件やバッチ入力を省略するとエラーになります。単一、条件列、ケース列、CSV、時刻・位相、窓集約、最適化の例は [YAML参照](docs/06_yaml_reference.md)にあります。

```powershell
python -m plasma_surrogate predict --config predict.yaml
python -m plasma_surrogate evaluate --config predict.yaml
python -m plasma_surrogate plot --config predict.yaml
```

比較のモデルを選ぶ場合は、同じ `checkpoint_dir` を `models/ffno/eval_protocol/interp/checkpoints` のように指定します。通常の比較で後から `evaluate` する場合は事前に `eval.save_test_predictions: true` を指定してください。探索で選定したtrialの評価対は常に保存します。推論は保存済みの対象順・特徴順・分割別変換を使い、元の教師や学習用CSVを必要としません。使用する参照幾何や新しい構造は必要に応じて供給します。

再評価する予測・真値のアーカイブを別の場所へ保存している場合は、要求YAMLへ次を加えます。

```yaml
evaluation:
  predictions_path: saved_pairs/winner_predictions.npz
```

このパスもYAML基準です。省略時は選択モデルの `eval/test_predictions.npz` を使います。`evaluate`は保存された対象順・ケース・領域・チェックポイントとの対応を検証し、元アーカイブを変更せず、選択モデルの `eval/summary.json` へ再計算結果と実際の入力パスを保存します。

Pythonでも同じ読込と計算を使えます。

```python
from plasma_surrogate.infer import Predictor

engine = Predictor.load("runs/examples/temperature", inference={"qoi": {"enabled": False}})
result = engine.predict(
    cond={"power": 250.0}, geom={"geom_id": "default"},
    axis={"mode": "steady", "value": 0.0}, save_outputs=False,
)
temperature_kelvin = result.fields_phys["temperature"]
# 単一ケースの各スカラー場は [1, H, W]。2D表示には temperature_kelvin[0] を使う。
```

`save_outputs=False`では配列だけを取得できます。既存の配列と保存モデルで評価できる場合、再学習しません。

## 結果を読む

- `inference/summary.json`：実行状態、保存モデル・重み・使用分割。
- `inference/cases_summary.json`：要求ケースと実入力、物理場・幾何・単位・診断の保存先。比較モデルの場合は選択したモデルの `predictions/` にあります。
- ケースごとの `fields_phys.npz`：逆変換後の値。`metadata.json` と `geometry.npz` が対象単位、座標、実領域、使用設定を示します。
- `eval/test_predictions.npz`：チェックポイントに対応する保留予測と真値。`evaluate`は保存値から指標を再計算します。
- `optimize/trials.json` と `trials.csv`：候補・目的値・制約・保存場への参照。可行解なしは `no_feasible`、計算失敗は `failed` とし、存在しない最良解を作りません。
- `leaderboard.csv`：共通条件での比較。調整と選択は検証集合、最終報告は保留テスト集合を使います。

比較する予測対象が一つなら、その評価領域のRMSEを既定の主要指標に使います。複数なら `eval.primary_metric` を明示してください。単位の異なるRMSEを暗黙に合算しません。必要な主要指標が無効な比較・探索は `invalid` となり、CLIも非ゼロで終了します。

未定義・適用外の指標は理由付きの欠損です。保存JSONとCLIのJSONでは `null` とし、ゼロ点とは区別します。Pythonの数値計算ではNaNを使います。格子添字上の勾配・ラプラシアンの代理指標と、単位・離散化が定義された物理量を区別してください。詳しくは[推論と評価](docs/05_inference_and_evaluation.md)に記します。

## 比較・探索と開発資料

```powershell
python -m plasma_surrogate fit --config configs/foundation/benchmark_gec_table.yaml
python -m plasma_surrogate fit --config configs/foundation/benchmark_gec_structure.yaml
python -m plasma_surrogate fit --config experiments/foundation/routes/sweep.yaml
python -m pytest
python -m pytest -o addopts= --import-mode=importlib -q -rs
```

`sweep.params` を指定した `fit` は、全候補を学習・検証した後で、選定trialの保存モデルを復元してテスト評価します。選定後の再学習は行いません。指標の定義・重み・対象変換・単位・分割・評価領域が異なる値は同じ順位付けへ混ぜず、差がある箇所を示すエラーにします。構造や入力特徴、学習率は比較条件が同じなら変更できます。

`sweep/summary.csv`は検証値の順位、`winner_lock.json`はテスト前の選定記録、`locked_best_result.json`は最終状態と保存先です。最終leaderboardと予測は選定trial内に保存し、各モデル・分割の再評価には `sweep/selected_requests/*.yaml` を `evaluate --config`へ渡します。選定trialに明示した複数モデルはすべて報告します。探索先は新しいディレクトリを使ってください。詳細は[比較と探索](docs/05_inference_and_evaluation.md#validation-only-sweeps)を参照してください。

上のGEC例には `data/outputs_merged_td_csv_periodic_ext0520_v2/index_27.csv` と対応する場・幾何が必要です。結果は `runs/examples/gec/{table,structure}/` に保存します。表入力と構造入力を同じ分割・領域で比べるには、各 `leaderboard.csv` の `primary_metric_value` と対象別列を確認します。推論・再評価では上で示した `checkpoint_dir` を指定します。後者の学習には Torch が必要です。

合成データの探索例は単独で動きます。再実行時は `run_dir` を新しい場所にしてください。最初の pytest コマンドは既定の試験、次は全マーカーを含める試験です。Torch を含めスキップ理由を点検する場合は `scripts/test_matrix.ps1` または `scripts/test_matrix.sh` を利用できます。

現行機能の確認範囲と残る精度・データ上の課題は[基盤レビュー](docs/foundation_review.md)を参照してください。小規模な操作例の成功と、実問題での精度の受入は区別します。

UNet系の実学習による選定例は[固定3候補の比較](experiments/foundation/unet_comparison/README.md)です。GECの13ケースでは4対象の従来RMSE基準を満たしましたが、密度の局所負値・勾配誤差は残ります。[分布と独立評価](docs/work_notes/unet_foundation_20261123.md)に適用範囲を記録しています。データ固有の学習条件は実験レシピに置き、別問題では自分の入力・対象・分割・受入条件を設定します。

後続の[空間精度の比較](experiments/foundation/gec_spatial_accuracy/README.md)では、検証だけで選んだL2が既知13ケースの密度負値を0にし、両密度の物理勾配誤差も改善しました。neの相対RMSEは1.986%から2.074%へ少し増え、他3対象は改善しています。[公開要求](experiments/foundation/gec_spatial_accuracy/request.yaml)で保存モデルを推論・再評価でき、[実行と適用限界](docs/work_notes/spatial_accuracy_repair_20261123.md)へ図・数値・独立確認を記録しています。

別々に保存した実行は `python scripts/compare_selected_models.py --config experiments/foundation/routes/compare.yaml` で比較できます。例は `configs/foundation/benchmark_gec_{table,structure}.yaml` の2実行、4モデルを参照します。手元の実行では `compare.rows` に各モデル名と `leaderboard_csv` を指定してください。比較する設定と、照合する条件・保存予測の有無による確認範囲は[保存結果の比較](external_tools/ext0520/README.md)を参照してください。

他形状での改良比較には、[COMSOL実教師の準備](docs/work_notes/teacher_preparation_20261123.md)を利用できます。既存600件から内容が独立した分割を整え、新規40件を実計算しました。条件表／物理SDF入力に対応する[参照viewと設定](runs/foundation_teacher_preparation_20261123/prepared_external_views/README.md)があり、形状のみ新規の10件と形状・運転条件の外挿30件を分けて評価できます。これは改良前のデータ準備で、本番モデルの精度受入とは区別します。

実教師を使う[ICPの本学習と公開利用例](experiments/foundation/icp_production/README.md)では、条件表PODとSDFの本学習・4区分評価、通常CLIの推論・再評価・可視化を完了しました。SDFは既存75件の点誤差を改善しましたが、両モデルとも低密度ケースを大きく外し、ICPの精度受入は未達です。[図・数値・残る性能課題](reports/foundation_spatial_accuracy_20261123/index.md)では、処理の成立とモデルの有用性を区別します。

[学会ICPとの再照合と基盤改良方針](docs/work_notes/icp_foundation_reassessment_20261124.md)では、有効だった入力・数値表現・学習条件を保持して一般化する手順と、現行コードの改良箇所を整理しています。採用済みの旧保存形式は現行の公開読込で停止することを実確認しました。現行での再推論成功や精度回復を示す資料ではありません。

責務と追加・削減の手順は[基盤方針](docs/00_product_foundation_policy.md)、[構成](docs/01_architecture.md)、[拡張ガイド](docs/07_extension_guide.md)を参照してください。過去の実験記録は当時の条件を保持し、現行の実行用設定とは分けています。
