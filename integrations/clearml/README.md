# pl-field-clearml

チームでデータ版、計算、候補群、後日届く参照を引き継ぐための別配布物です。場の定義・単位・入力形式・選定条件・探索は [pl-field 本体](../../fieldkit/README.md) と共通です。本体のみで利用する場合は `python -m pip install ./fieldkit` と `pl-field` を使います。SDK、認証、Agent は不要です。

## 手元で計算を行い Server に記録する

以降はリポジトリ直下、新しい Python 3.10 以上の仮想環境、bash の例です。ClearML Server の検証用プロジェクト、全実行環境から読める保存先、SDK の認証が必要です。各コマンドは実際に登録・転送・投入します。`run` では手元の CPU で計算し、Agent は使いません。`CLEARML_OFFLINE_MODE` の記録や通信失敗時のローカル自動再実行は行いません。

```bash
python -m pip install ./fieldkit ./integrations/clearml
clearml-init                 # SDK 未設定の環境で実施
pl-field-clearml --help
python fieldkit/examples/capacitor.py work/plate
pl-field-clearml training-data work/plate/train.json --name capacitor --test-project pl-test
```

プロジェクト名の既定値は `pl-field` です。変更時は操作名の前に `--project 名前` を付けます。ログ中の JSON にある ID を以降の変数へ転記します。ID で固定し、同名の最新版は検索しません。

- `training-data` は学習 JSON、そこから相対参照する CSV・入力配列・教師を取り込みます。登録時に全教師を用意してください。ファイルは JSON のディレクトリ以下に置き、絶対パス、`..`、シンボリックリンクを避けます。直書きの教師は数値 NPZ に分けます。
- 開発版 `dataset_id` は入力全体と訓練・検証教師を含みます。`test` の教師だけを別版 `test_dataset_id` に保存します。保留ケースがなければ後者は `null` で、`evaluate` は使いません。独立試験にする場合は、管理者が `--test-project` および必要なら `--test-output-uri` を指定し、プロジェクト、保存先、キャッシュとキューの権限を分けます。学習側には保留教師の読取権限を与えず、評価側には両方を許可します。ID やプロジェクトを分けるだけではアクセス制御になりません。
- `dataset` は指定した専用ディレクトリのファイルをまとめて新規登録します。予測要求と参照は別々に用意し、開示範囲外のデータを混ぜないでください。既定の保存先は SDK 設定に従い、`--output-uri` で共有先を選べます。資格情報は SDK・ワーカー側で管理し、JSON、URL、Git 差分、ログに含めません。

```bash
DEV='dataset_id を転記'
HELD='test_dataset_id を転記'
echo "{\"Inputs\":{\"dataset_id\":\"$DEV\",\"source_rel\":\"train.json\"},\"Runtime\":{\"threads\":1}}" > work/fit.json
pl-field-clearml run audit work/fit.json
pl-field-clearml run fit work/fit.json --work work/local-fit

FIT='fit の task_id を転記'
MODEL='fit の model_id を転記'
pl-field-clearml export-result "$FIT" validation -o work/val
pl-field-clearml export-model "$MODEL" -o work/model
pl-field predict work/model work/plate/request.json -o work/local-result
```

`--work` 指定時は新規の専用ディレクトリに作業ファイルを残します。省略時は一時領域です。`export-*` も新規の出力先を指定します。`work/val/summary.json` の `selected` と各候補の `validation.json` から選定理由を読みます。全候補を一度の学習で扱い、`model.json` と候補ごとの `weights.npz` を一つの Model にまとめます。検証基準を満たす候補がなく `selected` が `null` なら保留評価は実行しません。明示した候補の研究用の再現と採用判断を分けます。

画面の `Candidates` は候補・量ごとに全有効域と選定域のRMSE、単位、実際に割った尺度を示します。選定域の `input` は物理入力、`truth` は検証教師側のマスクです。予測や探索では実行名と検証選定名を照合し、選定外の調査実行は `exploratory`、選定記録がない旧結果は `unknown` と表示します。画面では判定を再計算しません。

```bash
# 選定後、保留評価の担当者が実行
echo "{\"Inputs\":{\"fit_task_id\":\"$FIT\",\"test_dataset_id\":\"$HELD\"}}" > work/test.json
pl-field-clearml run evaluate work/test.json

# 新しい要求のみで推論
mkdir work/request work/reference
cp work/plate/request.json work/request/
cp work/plate/reference.json work/reference/
pl-field-clearml dataset work/request --name requests
REQ='requests の dataset_id を転記'
echo "{\"Inputs\":{\"dataset_id\":\"$REQ\",\"source_rel\":\"request.json\",\"model_id\":\"$MODEL\"}}" > work/predict.json
pl-field-clearml run predict work/predict.json
PRED='predict の task_id を転記'
pl-field-clearml export-result "$PRED" predictions -o work/remote-result

# 後から得た教師で採点
pl-field-clearml dataset work/reference --name references
REF='references の dataset_id を転記'
echo "{\"Inputs\":{\"dataset_id\":\"$REF\",\"source_rel\":\"reference.json\",\"result_task_id\":\"$PRED\"}}" > work/score.json
pl-field-clearml run score work/score.json
```

平行平板の解析解は電圧に `x/0.01` を掛けた値です。`index.json` の対応する NPZ で 4.5 V 時の中央を 2.25 V と比較します。12 V は訓練範囲外です。参照のないケースは `unmatched` に残ります。保留 4 V・8 V の結果は選定に戻しません。手元のモデルを直接登録する場合は `pl-field-clearml import-model work/local-fit/run --name from-local` を使います。再学習は行いません。元の学習データと分割の対応を証明できないため、移入した Model のみでは `evaluate` は行えません。

## 自分のデータで操作を選ぶ

`run 操作 設定.json` の `Inputs` は下表の項目です。「入力版」は `dataset_id` とそのルートからの相対 JSON 名 `source_rel` です。`Runtime.threads` は正整数で既定値 1。実行ごとに新規 Task を作成します。`export-result TASK_ID キー -o 保存先` で完了した結果を取り出せます。

| 操作 | Inputs とファイルの内容 | 結果キーと使い方 |
|---|---|---|
| `features` | 入力版。格子・単位・ケースを含む入力専用 JSON。分割・教師を除く | `features` で生成チャネルと配列を確認。学習の前提にはしない |
| `audit` | 開発版の学習 JSON | `audit` で件数・特徴・範囲・形状を確認 |
| `fit` | 開発版の学習 JSON。任意の `training_config` は後述 | `validation` と Model。`outputs` に ID、設定元、選定、照合値。差替え時は `effective_input` に実際の設定 |
| `evaluate` | `fit_task_id` と対応した `test_dataset_id` のみ | `test_results` で確定設定・選定済み候補の保留誤差を読む |
| `predict` | 教師なし要求の入力版と `model_id` または `fit_task_id` の一方。任意で `label` | `predictions` の場、単位、適用範囲 |
| `score` | 参照の入力版と推論の `result_task_id` | `paired` で誤差と未対応を分ける |
| `search` | 探索計画の入力版。モデル指定は `predict` と同じ | `designs` の候補、各負荷の場、`requests.json` を確認担当へ渡す |
| `confirm` | 独立参照の入力版と探索の `result_task_id` | `confirmation` で順位・違反・未確認を調べる。`confirm/physical` は探索時の除外条件によらない制約の比較。判定基準を変えるときは参照入力に [`criteria`](../../fieldkit/observations.md) を加える |
| `measure` | 観測定義の入力版と `result_task_id`。`result_key` は `predictions`（既定）、`test_results`、`designs` | `measurements` で保存済みの場を再計測。例は `{"observations":{"peak":{"field":"phi","spatial":"max"}}}` |

`measure` で `result_key` を `external` にすると、`result_task_id` を省略し、入力版ルートの `fields.json` とそこから参照する配列を観測します。`source_rel` はこの場合も観測定義を指します。

同じケースで手法を変える場合は `pl-field-clearml export-dataset "$DEV" -o work/dev` の `train.json` をコピーし、`models`、`physics` などを編集します。`cases` は参照と順序を含めて保持します。CSV なら同じ相対名のままです。`fit` の `Inputs.training_config` に `TrainingJSON` を指定し、`run fit` または `submit fit` に `--training-json 編集済み.json` を追加します。設定ファイル全体が Task に記録され、実際に使ったファイルは `effective_input` として保留評価にも再利用されます。設定画面へ開示できる場合だけ使います。既定の `dataset` モードは登録原本を読みます。

### 学習に使った設定を手元へ戻す

```bash
pl-field-clearml export-result "$FIT" outputs -o work/receipt
pl-field-clearml export-dataset "$DEV" -o work/replay
```

`work/receipt/outputs.json` の `dev_dataset_id` が `$DEV` と合い、`source_rel` が開発版内の学習JSONを指すことを確認します。`config_origin` が `dataset` なら開発版のファイルをそのまま使います。`TrainingJSON` の場合だけ、次の操作で実効設定を取得し、復元用コピーの同じ相対位置に置きます。以下は `source_rel` が `train.json` の例です。

```bash
pl-field-clearml export-result "$FIT" effective_input -o work/effective
cp work/effective/effective_input.json work/replay/train.json
```

復元先の学習JSONの SHA-256 を `outputs.json` の `source_digest` と照合し、`pl-field audit work/replay/train.json` で入力を確認します。保留教師は不要です。再推論には同じ記録の `model_id` で移出したモデルと元の予測要求を使います。

### 熱回路で別環境から設計を確認する例

`python fieldkit/examples/thermal.py work/heat` で入力を作り、先ほどと同様に `train.json` の `training-data` と `fit` を行います。`search.json` を専用ディレクトリにコピーし `dataset` で登録します。次の例では必要な ID を JSON に転記します。

```bash
echo '{"Inputs":{"dataset_id":"探索入力ID","source_rel":"search.json","fit_task_id":"熱の学習Task ID"}}' > work/plan.json
pl-field-clearml run search work/plan.json
pl-field-clearml export-result '探索Task ID' designs -o work/design
python fieldkit/examples/thermal.py work/heat --confirm work/design
mkdir work/answer
cp work/heat/truths.json work/answer/
pl-field-clearml dataset work/answer --name answers
echo '{"Inputs":{"dataset_id":"参照ID","source_rel":"truths.json","result_task_id":"探索Task ID"}}' > work/check.json
pl-field-clearml run confirm work/check.json
```

材料・接触・二電源を変えた 36 案を各 2 負荷で比較します。独立解と照合した標本時刻の判定から、標本間の連続時間ピークの安全性までは保証できません。実データでは参照とその全相対ファイルを同じ構造で登録します。

## Agent へ投入する

Agent が読める Git リポジトリに対象コミットを用意します。`python -m pip wheel --no-deps ./fieldkit ./integrations/clearml -w dist` で作った両 wheel を管理下のパッケージ配布先に置き、Agent からインストール可能にします。対象 Agent と同じ環境で両 wheel と依存を導入し、`python -m pip list --format=freeze > work/agent.txt` などで依存版を固定します。`pl-field==0.2.10`、`pl-field-clearml==0.2.3`、`clearml==2.4.2`、使用する CPU 版または CUDA 版 Torch 等を確認します。同じ版の wheel が複数ある場合は配布前に SHA-256 で実体を確認してください。秘密を含む URL や作成者 PC 上のファイルパスは使えません。

```bash
release=(--repo "$(git remote get-url origin)" --commit "$(git rev-parse HEAD)" --requirements work/agent.txt)
pl-field-clearml template fit "${release[@]}"
pl-field-clearml template evaluate "${release[@]}"
pl-field-clearml submit fit work/fit.json --template 'fit の template_id' --queue cpu
```

`template` は操作ごとの下書き Task を作成します。`submit` は同じ操作のテンプレートを複製し、設定を適用してキューに投入します。両操作で Git リポジトリ、40 桁のコミット ID と、上記 4 パッケージを各 1 行の `名前==版` で指定した pip 要件を確認します。未コミット差分のあるテンプレートは使えません。キューへの投入が確認できなければ、表示された Task ID を調べてから再試行してください。投入後の計算結果は完了した Task で確認します。`Inputs` と `Runtime` は UI でも編集できます。

### 二工程を連続実行する場合

`pl-field-clearml pipeline fit-evaluate work/flow.json` の例です。各工程に `template`、`queue` と `Inputs` の中身を直接書きます。学習設定は Dataset 原本を使います。後段の親 ID は自動設定し、選定候補なしの場合は保留評価を見送ります。手法選択のたびに保留分を開く使い方は避けます。

```json
{
  "fit": {"template":"学習テンプレートID","queue":"cpu","dataset_id":"開発ID","source_rel":"train.json"},
  "evaluate": {"template":"評価テンプレートID","queue":"test","test_dataset_id":"保留ID"}
}
```

`pl-field-clearml pipeline predict-score work/pair.json` では `template predict` と `template score` を用意します。

```json
{
  "predict": {"template":"推論テンプレートID","queue":"cpu","dataset_id":"要求ID","source_rel":"request.json","model_id":"モデルID"},
  "score": {"template":"採点テンプレートID","queue":"cpu","dataset_id":"参照ID","source_rel":"reference.json"}
}
```

既定の Controller は手元で待機し、子 Task は指定した Agent で実行します。`--controller-queue services "${release[@]}"` を付けると Controller も遠隔投入します。サービス用キューと計算用キューを分けてください。`Workflow` は Controller 用の設定です。子 Task は単独実行と同じ入口を使います。

開始前に両工程のテンプレートと、遠隔投入する場合は Controller の指定について、リポジトリ、コミット、上記 4 パッケージの版を照合します。Torch の `+cpu` なども含めてそろえてください。これで確認するのは投入設定です。実行先では Task の `Versions` と、同じ重み・要求からの予測結果も照合してください。

## 保守と確認

`worker.py` は Task と作業場所、`assets.py` は Dataset・Model・Artifact の受渡し、`operations.py` は公開計算の呼出し、`reporting.py` は計算済みの値の表示、`pipelines.py` は複製と実行順を担当します。新しい手法の数値処理は本体に置きます。新しい用途に別の入出力が必要になったときだけ操作を追加します。必須転送に失敗した Task や不整合な親を再利用しません。UI の補助表示の失敗は警告です。公開・採用の判断は担当者が行います。

`python -m unittest discover -s integrations/clearml/tests -v` は通信境界を代替し、保留分離、誤った親・破損、モデルの移送と復元を確認します。Server と Agent の動作確認には、上記の検証用プロジェクトで学習キューからの保留教師の取得拒否、複製投入、異なるワーカーからの再取得、手元と再取得後のケース・単位・予測差、転送失敗時の後段停止を別途確認してください。
