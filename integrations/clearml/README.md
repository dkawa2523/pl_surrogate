# pl-field-clearml

チームでデータ版、計算、候補群、後日届く参照を引き継ぐための別配布物です。場の定義・単位・入力形式・選定条件・探索は [pl-field 本体](../../fieldkit/README.md) と共通です。本体のみで利用する場合は `python -m pip install ./fieldkit` と `pl-field` を使います。SDK、認証、Agent は不要です。

入力名と単位は [本体の設定](../../fieldkit/README.md#入力名と数値の尺度を決める) をそのまま渡します。開発用の登録前に本体が保留行を含む条件名と NPZ の配列名を検査します。結果表の `unit unspecified` は単位未指定です。参照表では出所と `units checked` を別々に確認してください。

## 手元で計算を行い Server に記録する

以降は Python 3.10 以上の仮想環境と bash の例です。初回導入はリポジトリのルートで `python -m pip install ./fieldkit ./integrations/clearml` を実行します。以後は本体の例と同じく、[利用例をコピーした案件フォルダ](../../fieldkit/README.md#最初の予測)で作業します。

ClearML Server の検証用プロジェクト、全実行環境から読める保存先、SDK の認証が必要です。各コマンドは実際に登録・転送・投入します。`run` では手元の CPU で計算し、Agent は使いません。`CLEARML_OFFLINE_MODE` の記録や通信失敗時のローカル自動再実行は行いません。

```bash
clearml-init                 # SDK 未設定の環境で実施
pl-field-clearml --help
python examples/capacitor.py work/plate
pl-field-clearml training-data work/plate/train.json --name capacitor --test-project pl-test
```

ローカルの `run` で SDK の依存解析に時間がかかる場合は、専用環境で `python -m pip freeze` が使え、出力に秘密情報がないことを確認してから、検証用の `clearml.conf` で `sdk.development.detect_with_pip_freeze: true` を指定できます。環境内の他のパッケージも記録されます。完了した Task の依存一覧と `Versions` の両方を確認してください。

プロジェクト名の既定値は `pl-field` です。変更時は操作名の前に `--project 名前` を付けます。ログ中の JSON にある ID を以降の変数へ転記します。ID で固定し、同名の最新版は検索しません。

- `training-data` は学習 JSON、そこから相対参照する CSV・入力配列・教師を取り込みます。登録時に全教師を用意してください。ファイルは JSON のディレクトリ以下に置き、絶対パス、`..`、シンボリックリンクを避けます。直書きの教師は数値 NPZ に分けます。線や面の教師、1D・2D・3D格子の配列も同じ手順です。配列の次元や単位は本体で検査します。部品と接続は `geometry` に原本を残します。外部の符号付き距離は `geometry.sdf` で指定し、値を `maps` の NPZ に入れます。格子と符号・対象境界の定義を含む JSON も一緒に移送します。
- 開発版 `dataset_id` は入力全体と訓練・検証教師を含みます。`test` の教師だけを別版 `test_dataset_id` に保存します。保留ケースがなければ後者は `null` で、`evaluate` は使いません。独立試験にする場合は、管理者が `--test-project` および必要なら `--test-output-uri` を指定し、プロジェクト、保存先、キャッシュとキューの権限を分けます。学習側には保留教師の読取権限を与えず、評価側には両方を許可します。ID やプロジェクトを分けるだけではアクセス制御になりません。
- `dataset` は指定した専用ディレクトリのファイルをまとめて新規登録します。予測要求と参照は別々に用意し、開示範囲外のデータを混ぜないでください。既定の保存先は SDK 設定に従い、`--output-uri` で共有先を選べます。資格情報は SDK・ワーカー側で管理し、JSON、URL、Git 差分、ログに含めません。
- `training-data` と `dataset` は登録対象に同じファイルへのハードリンクが複数あると、複製後の CV や独立確認で別の資料に見えるため登録前に停止します。同じ参照を使う行は一つの相対パスを指定し、登録用フォルダにはその別名を含めません。既に別ファイルへ複製した資料は出所に戻って照合してください。値が同じという理由だけで別の計測を除外することはありません。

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

`audit` は最初の訓練ケースの格子配列の軸順と各軸の点数を表示します。別格子に置いた入力は格子名ごとに、配列入力（maps）と部品から生成する列（geometry）を分けて示します。別格子で `measure` を指定した場合はその値も表示します。外部 SDF は配列名、内部の符号、対象境界を確認できます。体積を経由して面に戻す候補は、使用した体積格子名が記録されていれば表示します。面配置が指定されていれば、面上の u・v と世界座標の対応を原点（m）と基底で示します。予測の例には定常か時刻列（秒）を示し、有効点の被覆率が本体の集計にあれば `coverage` として記録します。3Dの保存予測は `export-result` で取り出してから、例えば `pl-field plot predictions --case probe --field T --frame 0 --axis z --at 0.25 -o slice.png` で z=0.25 m の断面を描けます。1D、2Dでは `--axis` と `--at` を省略します。

学習専用の設定は各候補の `validation.json` の `options` で確認します。画面の `Candidates` は学習方式と、候補・量ごとの全有効域と選定域の RMSE、単位、実際に割った尺度を示します。線上の教師では観測名と線上の誤差を表示します。直接解は損失と検証スコアを単一の値で記録し、反復学習では履歴と採用した epoch を記録します。選定域の `input` は物理入力、`truth` は検証教師側のマスクです。予測や探索では実行名と検証選定名を照合し、選定外の調査実行は `exploratory`、選定記録がない旧結果は `unknown` と表示します。画面では判定を再計算しません。

```bash
# 選定後、保留評価の担当者が実行
# 直書きの教師は登録時に NPZ に分けるため、元の JSON では教師のパスが一致しない。
# 学習タスクと保留版の ID を使えば、登録した分割のまま評価できる。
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

保存した教師位置で全場参照を採点する場合、`reference.json` に本体の `score` と同じ `"teachers":["scan"]` などを指定します。ワーカーにもこの指定に対応した本体を使用してください。独立した実測線を提出したときは実測値を優先します。

### 保存済みの重みから学習するとき

本体 0.2.47、連携 0.2.24 以降では、転移先の学習 JSON と同じディレクトリに転移元の予測器を格納したフォルダーを置きます。例えば `work/next/train.json` から使うなら、手元の学習結果を `work/next/prior` に置くか、`pl-field-clearml export-model "$MODEL" -o work/next/prior` で取得します。転移先の候補設定に `"initialize_from": {"run": "prior", "model": "smooth"}` を追加します。`model` には転移元の候補名を指定します。

`training-data` は転移元から `prior/model.json` と指定した候補の `weights.npz` だけを開発版に収めます。`TrainingJSON` で別の重みを使うには、その重みも登録時の設定で参照しておきます。未登録ならデータ版を分けます。通常どおり `audit`、`fit` を実行し、学習後は転移先の Model だけで予測できます。

### 検証用の教師がまだないとき

上の平行平板の `train_only.json` で、教師を使わずに境界条件と方程式から学習できます。学習 JSON の最上位に `"train_only": true` を置き、全ケースを `"split": "train"` として `selection` を省きます。候補には場の学習を行う方式を使います。訓練教師があれば併用できます。`training-data` と `run fit` の操作は共通で、保留版は不要です。

```bash
pl-field-clearml training-data work/plate/train_only.json --name plate-training
TRAIN='この登録の dataset_id を転記'
echo "{\"Inputs\":{\"dataset_id\":\"$TRAIN\",\"source_rel\":\"train_only.json\"}}" > work/train-fit.json
pl-field-clearml run fit work/train-fit.json
TRIAL='この fit の task_id を転記'
pl-field-clearml export-result "$TRIAL" training -o work/training

# 上で登録した要求と独立参照を再利用
echo "{\"Inputs\":{\"dataset_id\":\"$REQ\",\"source_rel\":\"request.json\",\"fit_task_id\":\"$TRIAL\",\"label\":\"smooth\"}}" > work/trial-predict.json
pl-field-clearml run predict work/trial-predict.json
FORECAST='この predict の task_id を転記'
echo "{\"Inputs\":{\"dataset_id\":\"$REF\",\"source_rel\":\"reference.json\",\"result_task_id\":\"$FORECAST\"}}" > work/trial-score.json
pl-field-clearml run score work/trial-score.json
```

`outputs` に `train_only: true` と `selected: null` が残り、検証・選定を行っていないことが分かります。`training` の `summary.json` と候補別の `training.json` に最終 epoch と設定・損失履歴を記録し、Model には各候補の最終重みを収めます。画面には `final_epoch` と訓練損失を表示します。候補が一つでも `predict` と `search` の `Inputs.label` が必要です。`evaluate` は使えません。後日 `score` で得た誤差を選定結果に書き戻すことはありません。

訓練のみのモデルを使う探索では、制約適否 `feasibility` は記録し、予測順位は付けません。`unvalidated` は検証を経ていないため順位から外れた案です。独立確認には `confirm` を使います。モデルの検証有無にかかわらず、予測要求や探索計画で `"physics": []` を明示すると、その実行で物理残差の検算を省略し、`physics_skipped: true` が残ります。探索で省略指定がなければモデルに保存した式で検算します。

## 自分のデータで操作を選ぶ

`run 操作 設定.json` の `Inputs` は下表の項目です。「入力版」は `dataset_id` とそのルートからの相対 JSON 名 `source_rel` です。`Runtime.threads` は正整数で既定値 1。実行ごとに新規 Task を作成します。`export-result TASK_ID キー -o 保存先` で完了した結果を取り出せます。

| 操作 | Inputs とファイルの内容 | 結果キーと使い方 |
|---|---|---|
| `features` | 入力専用 JSON または開発版の学習 JSON。保留教師は不要 | `features` で全行の生入力を確認。教師と分割は出力しない |
| `audit` | 開発版の学習 JSON | `audit` で件数・特徴・範囲・形状を確認 |
| `fit` | 開発版の学習 JSON。任意の `training_config` は後述 | `validation`（訓練のみなら `training`）と Model。`outputs` に ID、設定元、選定、照合値。差替え時は `effective_input` に実際の設定。選定時だけ `validation/selected_score` に採用時点の値を表示。履歴 `validation/score` は条件未達の時点も含む |
| `evaluate` | `fit_task_id` と対応した `test_dataset_id` のみ | `test_results` で確定設定・選定済み候補の保留誤差を読む |
| `predict` | 教師なし要求の入力版と `model_id` または `fit_task_id` の一方。選定済みの候補がないときは `label` が必須 | `predictions` の場、単位、適用範囲 |
| `score` | 参照の入力版と推論の `result_task_id` | `paired` で誤差と未対応を分け、`score/independent` で独立参照の成績を確認 |
| `search` | 探索計画の入力版。モデル指定は `predict` と同じ | `designs` の候補、各負荷の場、`requests.json` を確認担当へ渡す。`Linked changes` は単独で戻せない変数と、組で戻した際のモデル入力差を示す。`unknown` は組でも比較不能。個別の原因は `summary.json` の `individual_unavailable` を参照 |
| `confirm` | 参照の入力版と探索の `result_task_id` | `confirmation` で順位・違反・未確認を調べる。`confirm/independent` は独立確認、`confirm/independent/physical` は探索時の除外条件によらない独立確認。基準を変えるときは参照入力に [`criteria`](../../fieldkit/observations.md) を加える |
| `measure` | 観測定義の入力版と `result_task_id`。`result_key` は `predictions`（既定）、`test_results`、`designs` | `measurements` で保存済みの場を再計測。例は `{"observations":{"peak":{"field":"phi","spatial":"max"}}}` |

`score` と `confirm` は本体と同じ [参照の出所](../../fieldkit/README.md#後着の正解と独立確認) を扱います。`References` 表でケースごとの出所と独立性を確認できます。異なる入力に対する同じ参照 NPZ の割当は `conflicting_reference` となり、独立集計から外れます。ファイルを複製すると同一実体という情報が失われるため、登録前に出所と割当を確認してください。通常の集計には出所不明や自己参照も含まれます。独立参照の件数と照合件数、`independent` の誤差を確認します。全欠測で計算できない誤差はスカラーとして送信しません。

`audit` では訓練と重複する検証 ID と必須教師の不足を確認できます。`evaluate/selection`・`score/selection` はモデル選定と同じ採点域、`evaluate/new` は新規入力だけの全域の結果です。本体 0.2.52 以降で選定用マスクを使うと、`evaluate/new/selection` は新規保留入力、`score/independent/new/selection` は新規入力の独立参照について、その採点域の成績を表示します。`Indistinguishable changes` は変更を区別できなかった負荷を示します。面の位置が未照合の参照は独立集計に含めません。

本体 0.2.32 以降で [群を等重みにする選定](../../fieldkit/models.md#group-average)を使う場合、登録前に検証・保留の各行へ `group` を付けます。連携 0.2.21 以降は `audit`・`fit`・`evaluate` で本体が返した群数を表示します。後着参照の `score` はケース単位です。

本体 0.2.33 以降では、検証が全件訓練入力の再掲なら自動選定を保留します。連携 0.2.22 以降は本体の `selection_withheld` を表示します。保留評価の工程はスキップされ、候補を指定した予測と後着参照での照合は引き続き使えます。

本体 0.2.39 と連携 0.2.23 以降では、訓練にない入力だけで選定した混在検証に `selection_inputs: new` の説明が付きます。選定の RMSE と全件の誤差は別々に確認できます。観測と物理残差の個別上限は既知入力にも適用されます。

`confirm/predicted` は予測側の採否・無効件数、`confirm/confirmation` は独立確認済み、一部確認、由来未確認、未着の案数です。基準案と変更案を独立確認し、双方の変化量が得られたときは、`Changes from baseline` 表に負荷別の予測差と参照差、両者の差を物理単位で示します。誤採択は `false_accepts` を予測適合案数 `predicted_feasible` と、見逃しは `missed` を参照適合案数 `reference_feasible` と対にして読みます。両方の判定が得られた範囲の件数です。分母が 0 の場合に率は求められません。選択的に確認した結果から探索全体の率は推定できません。旧結果にない内訳や分母は表示しません。

`measure` で `result_key` を `external` にすると、`result_task_id` を省略し、入力版ルートの `fields.json` とそこから参照する配列を観測します。`source_rel` はこの場合も観測定義を指します。

[3D 場の断面・線の観測](../../fieldkit/observations.md)でも、相対パスで参照する NPZ と観測定義を同じ入力版に含めます。Task の `Measurements` 表にはケースごとの観測名・単位・完備性と、本体が返す場合は観測格子の形状を表示します。位置と値は `measurements` の `summary.json` で確認できます。

[二材料の熱伝導と壁面消費](../../fieldkit/physics.md#balances)でも同じ操作を使います。`train.json` を `training-data` で分離し、予測要求、参照、再計測定義はそれぞれ専用の入力版にします。`measure` で `measure.json` と予測 Task を指定すると、モデルなしで保存場を検算できます。検証候補ごとの `fit` と `evaluate`、`predict`、`measure` の `Physics residuals` は本体から返された項だけを表示します。`signed_integral` の単位は残差単位と測度の積です。適用点のない任意項は `not_applicable`、未取得の数値は空欄です。学習履歴にない値は補いません。

`TrainingJSON` で変更できる項目は `models`、`seed`、`selection`、`physics`、`physical_scales`、`features`、[`differences`・`reciprocals`](../../fieldkit/models.md#conditions)、`save_inputs` です。検証基準を変えた比較は区別してください。単位・格子・測度・定義域・分割・教師・出力チャンネル順（`targets` のキー順）を変える場合はデータ版を分けます。`evaluate` は親の選定とモデル、実効設定の対応を確かめてから保留版を取得します。取得後に開発版と教師の結合を照合します。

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

`python examples/thermal.py work/heat` で入力を作り、先ほどと同様に `train.json` の `training-data` と `fit` を行います。`search.json` を専用ディレクトリにコピーし `dataset` で登録します。次の例では必要な ID を JSON に転記します。

```bash
echo '{"Inputs":{"dataset_id":"探索入力ID","source_rel":"search.json","fit_task_id":"熱の学習Task ID"}}' > work/plan.json
pl-field-clearml run search work/plan.json
pl-field-clearml export-result '探索Task ID' designs -o work/design
python examples/thermal.py work/heat --confirm work/design
mkdir work/answer
cp work/heat/truths.json work/answer/
pl-field-clearml dataset work/answer --name answers
echo '{"Inputs":{"dataset_id":"参照ID","source_rel":"truths.json","result_task_id":"探索Task ID"}}' > work/check.json
pl-field-clearml run confirm work/check.json
```

材料・接触・二電源を変えた 36 案を各 2 負荷で比較します。独立解と照合した標本時刻の判定から、標本間の連続時間ピークの安全性までは保証できません。外部計算では `requests.json` の負荷 ID を `index.json` の同じ ID に対応させ、部品と指令の原本や `realized` の実現波形を確認します。供給済みの形状や既知場を使う場合は、探索計画が参照する全 NPZ を入力版に含めます。参照を返すときは `requests.json` の各 `maps` が指す配列も、`designs` に収めた相対配置のまま `truths.json` と一緒に登録します。

## Agent へ投入する

Agent が読める Git リポジトリに対象コミットを用意します。配布担当が基盤リポジトリのルートで `python -m pip wheel --no-deps ./fieldkit ./integrations/clearml -w dist` で作った両 wheel を管理下のパッケージ配布先に置き、Agent からインストール可能にします。対象 Agent と同じ環境で両 wheel と依存を導入し、`python -m pip list --format=freeze > work/agent.txt` などで依存版を固定します。作成した wheel と同じ版の `pl-field` と `pl-field-clearml`、`clearml`、使用する CPU 版または CUDA 版 Torch 等を確認します。採用スコアの表示には `pl-field-clearml` 0.2.20 以降を使用します。同じ版の wheel が複数ある場合は配布前に SHA-256 で実体を確認してください。秘密を含む URL や作成者 PC 上のファイルパスは使えません。

```bash
repo=../pl_surrogate-fieldkit  # 対象コミットの基盤リポジトリ
release=(--repo "$(git -C "$repo" remote get-url origin)" --commit "$(git -C "$repo" rev-parse HEAD)" --requirements work/agent.txt)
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

`train_only` の場合は `run fit` または `submit fit` だけで学習を終えます。`fit-evaluate` の親が訓練のみだった場合も保留教師の取得前に後段を見送ります。

`pl-field-clearml pipeline predict-score work/pair.json` では `template predict` と `template score` を用意します。選定候補がない場合は `predict` に `"label":"smooth"` のように候補名も指定します。

```json
{
  "predict": {"template":"推論テンプレートID","queue":"cpu","dataset_id":"要求ID","source_rel":"request.json","model_id":"モデルID"},
  "score": {"template":"採点テンプレートID","queue":"cpu","dataset_id":"参照ID","source_rel":"reference.json"}
}
```

既定の Controller は手元で待機し、子 Task は指定した Agent で実行します。`--controller-queue services "${release[@]}"` を付けると Controller も遠隔投入します。サービス用キューと計算用キューを分けてください。`Workflow` は Controller 用の設定です。子 Task は単独実行と同じ入口を使います。

開始前に両工程のテンプレートと、遠隔投入する場合は Controller の指定について、リポジトリ、コミット、上記 4 パッケージの版を照合します。Torch の `+cpu` なども含めてそろえてください。これで確認するのは投入設定です。実行先では Task の `Versions` と、同じ重み・要求からの予測結果も照合してください。

## 保守と確認

`worker.py` は Task と作業場所、`assets.py` は Dataset・Model・Artifact の受渡し、`operations.py` はテンプレートと実行時に共通の入力設定、公開計算の呼出し、`reporting.py` は計算済みの値の表示、`pipelines.py` は複製と実行順を担当します。新しい手法の数値処理は本体に置きます。新しい用途に別の入出力が必要になったときだけ操作を追加します。必須転送に失敗した Task や不整合な親を再利用しません。UI の補助表示の失敗は警告です。公開・採用の判断は担当者が行います。

基盤開発時にリポジトリのルートで実行する `python -m unittest discover -s integrations/clearml/tests -v` は通信境界を代替し、保留分離、誤った親・破損、モデルの移送と復元を確認します。Server と Agent の動作確認には、上記の検証用プロジェクトで学習キューからの保留教師の取得拒否、複製投入、異なるワーカーからの再取得、手元と再取得後のケース・単位・予測差、転送失敗時の後段停止を別途確認してください。
