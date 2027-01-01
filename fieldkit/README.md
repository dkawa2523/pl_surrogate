# pl-field　空間分布の予測と設計探索

解析担当が計算・計測データから物理場を学習し、設計担当が未知の部品配置や駆動の応答を予測して、再計算する案を絞るための Python パッケージです。1D・2D・3D の直交格子と 2D 軸対称断面で学習・予測し、保存場や外部場を計測できます。各ケースは定常の場、または同じ格子上の時刻列です。運転条件だけ、材料分布だけ、波形だけ、これらの組合せを扱えます。物理項とエージェント連携は任意です。

旧パッケージと別に導入できます。リポジトリの大容量データや旧ラン、外部サービスの認証は例の実行に不要です。従来版の重みや YAML の直接読込には対応しません。fieldkit で保存済みのモデルは学習時の変換を含めて復元します。

初期場からの時間発展には、[周期格子で更新全体を学ぶ方法](models.md#periodic-step)と、[閉境界で既知の拡散を計算し、未知の作用だけを学ぶ方法](models.md#diffusion-reaction)があります。

## 外部場の計測だけを使う

[3D温度場から斜面と線を取得する例](observations.md#sections) は学習済みモデルや教師を使いません。`measure` で位置、時刻、原単位の値、面積分、欠測を確認できます。Python の `observe_tensor` では同じ演算を使って損失を逆伝播できます。

## 案件フォルダから使う

データ、設定、出力、個別の解析・作図はリポジトリ外の案件フォルダに置き、そこを開いて `pl-field` または `pl_field` の公開 API を使います。案件ごとに必要な工程だけを選べます。

| やりたいこと | 使う操作と判断 |
|---|---|
| 自分のデータで学習・比較 | [予測時の入力と教師](#自分のデータへ置換する)を分け、[未知として残す条件](#何を未知とするか)を決めます。`features` で入力、`audit` で設定を調べ、[候補](models.md#dimensions)を `fit` で学習。必要なら開発分で [`cv`](models.md#cv) を使い、選定後に `evaluate` で保留分を評価します。 |
| 保存モデルで新しい条件を予測 | [`predict` または `Predictor`](#最初の予測) で予測し、使用モデルと入力範囲、欲しい位置・時刻の値を確認します。 |
| 保存場や外部計算を解析 | [`measure`](observations.md) で保存場・外部場の断面や積分を調べます。保存した予測は `plot` で描画でき、[対応する参照があれば `score`](#後着の正解と独立確認) で比較できます。 |
| 構造や波形を選ぶ | [`search`](#設計案を生成する) で変更前との差と全負荷の制約余裕を確認し、[独立計算・計測後の `confirm`](examples/thermal.md) で照合します。未確認案も区別します。 |

案件固有の入力変換や図表作成は公開入出力を使って案件側で行います。例えば未知の装置での最高温度が重要なら、同じ装置の運転をまとめて保留し、分布全体の誤差に加えて局所ピークと上限付近での誤判定を見ます。保留結果で候補を選び直した場合は、新たな独立評価が必要です。

**案件をエージェントに任せる場合**　別の作業先では基盤の [AGENTS.md](../AGENTS.md) が自動で読まれるとは限りません。案件フォルダだけを書込み対象にし、基盤は参照用にすると混入を防げます。以下は依頼文や案件側の `AGENTS.md` に使える例です。

> この案件では pl-field の公開機能を使い、設定・学習・検算・後処理・図表は案件内に置く。基盤のコード・テスト・設定には追加も変更もしない。予測時に使える情報だけでモデルを作り、未知として残したい条件を分けて評価する。足りない機能があれば、案件内でできることと基盤の改善案を示し、本体の改修は指示を待つ。

個別の依頼には「供給波形を変えたときの最大電流を比較し、未知の波形で上限超過を見逃さないか確かめて」のように、変更する条件と判断したいことを添えます。

## 最初の予測

Python 3.10 以上と CPU で実行できます。導入済みの環境を有効にしてください。初回は専用の仮想環境で配布された wheel を使うか、[リポジトリから導入](../README.md#新パッケージ-pl-field)します。

以下は平行平板の電極電圧から電位を求める例です。リポジトリと並ぶ空の案件フォルダで、同じ版の `fieldkit/examples` を初回だけ `examples` としてコピーします。下のパスは手元の配置に合わせてください。自分のデータだけを使う場合はコピー不要です。

```bash
python -c "from shutil import copytree, ignore_patterns; copytree('../pl_surrogate-fieldkit/fieldkit/examples', 'examples', ignore=ignore_patterns('__pycache__'))"
```

どの利用例でも `examples/` と `work/` は案件フォルダ内です。コマンドの相対パスは実行場所、設定で指定する CSV・NPZ の相対パスは [親 JSON の場所](table.md#自分の表への置換) が基準です。

```bash
pl-field models
python examples/capacitor.py work/plate
pl-field audit work/plate/train.json
pl-field fit work/plate/train.json -o work/run
pl-field predict work/run work/plate/request.json -o work/pred
pl-field plot work/pred --case new --field phi -o work/phi.png
pl-field measure work/pred examples/measure.json -o work/obs
pl-field score work/pred work/plate/reference.json -o work/paired
pl-field evaluate work/run work/plate/train.json -o work/test
```

`python -m pl_field` でも同じ操作ができます。`--threads 4` などはサブコマンドの前に置きます。未指定時は CPU 1 スレッドです。

出力先には新しい名前を使います。結果フォルダは処理が完了したときに確定します。途中で例外が発生した場合、原因を解消して同名で再試行できます。既存の結果は上書きしません。探索で個別の案が入力不備や判定不能になった場合は、その理由を含む結果が残ります。

少数の定常条件や構造マップには `rbf`、正値の総量と分布を学び分けるセル中心場には `cell_cnn` も比較できます。[モデル別の入力・有効域と学習方法](models.md)を確認してください。定常場で薄層などの小さな差が応答を左右するときは、[入力の分散と教師の応答を使い分ける例](models.md#response)があります。ニューラルネットでは `batch_size` が1 epochの更新回数に影響します。同じ構造や運転点の反復測定がある場合は、実際に未知となる単位を訓練から外して評価します。

| 知りたいこと | 読むファイルと判断 |
|---|---|
| どの手法を選んだか | `run/summary.json` の `selected` と各候補の検証成績。`run/実行名/validation.json` に学習履歴、選んだ時点のケース別誤差と物理残差 |
| 4.5 V での予測 | `pred/index.json` の `id=new` が参照する NPZ の `phi[0]` が 5 行 9 列の電位 [V]。左端から右端へ理論上 0〜4.5 V。`outside` は訓練時の入力範囲を出た特徴名。12 V の例も確認する |
| 場から別の値を得る | [断面と勾配](observations.md)。`obs/summary.json` の `cases.new.mean_Ex` を理論値 −450 V/m と比べる |
| 新規予測と後日取得した正解の差 | `paired/summary.json`。解析解 $V(x)=4.5x/0.01$ と対応する1件だけを比較し、正解のないもう1件は `unmatched` に残る |
| 選定後の未使用事例の精度 | `test/index.json`。訓練設定で事前に分けた 4 V と 8 V の正解で評価する。直前に指定した新規2件とは別の母集団 |
| 学習を伴わない再利用 | `run/model.json` と対象の `run/実行名/weights.npz` を同じ配置で渡す。モデル設定、適合統計、基底、選んだ重みが復元される。複数候補からは `--model operator` などで指定 |

予測を繰り返す場合は、一度だけ読み戻す Python API も使えます。入力辞書を保存する必要はありません。

```python
from pl_field import Predictor

predictor = Predictor("work/run")
p = predictor.predict(
    {"id": "probe", "conditions": {"voltage": 4.5}},
    observations={"mean_Ex": {"field": "phi", "derivative": "-dx", "spatial": "mean"}},
)
print(p["fields"]["phi"][0], p["units"], p["outside"])
print(p["observations"]["mean_Ex"])
print(p["physics"]["electrode"]["rms"])
```

`observations` は任意です。単件と保存後の `measure` に[同じ観測定義](observations.md)を渡せます。座標は `grid` [m]、時刻は `times` [s]、測度は `measure`、定義域を指定した量の有効点は `masks` で確認します。領域外の数値は観測に使いません。選定の採点域は `selection.masks` で指定し、保留評価と後日の採点でも全域の値と並べて確認できます。

## 自分のデータへ置換する

| 用途 | 出発点 |
|---|---|
| 運転表とシミュレーション結果の読込 | [CSV・NPZの最小例](table.md) |
| 部品配置・物性・接続を選ぶ | [組立の指定・対応形状・距離の単位](geometry.md)・[薄層、結線と部品分割に応じた特徴の選択](geometry.md#意味を保った特徴の選択) |
| 複数電源、指令・実測、同期とノイズ、短期・長期特徴 | [時刻、窓、一次応答、装置制限](signals.md)・[2波形の積算](signals.md#product-integral) |
| 物理の部分制約と検査 | [訓練用の正解場を使わずに電位を学ぶ](physics.md#boundary)・[検証参照もないときの保存・予測](physics.md#train-only)・[電荷、粒子収支、評価式と損失](physics.md)・[二材料の接触、壁面消費、部分教師による電熱連成](physics.md#balances) |
| 異なる配置の分布、セル内の相互作用 | [層と入射面から3D発熱を予測し、吸収電力を検算する](#absorption) |
| 組立・波形の生成から独立な照合まで | [2部品・2電源の熱回路](examples/thermal.md) ／ [3D配置・材質・結線・波形の比較](examples/thermal.md#heaters) |
| 特徴や物理損失を候補ごとに比較 | [操作する条件とモデルに渡す量](models.md#conditions)・[モデル選択と採用条件](models.md) |
| 教師の与え方や件数が異なる場合の学習、未知構造での選定 | [損失の計算空間と平均](models.md#loss-space)・[交差検証の設定と結果](models.md#cv) |
| 予測・外部場の断面、勾配、流束、別条件での再採点 | [観測量を定義する](observations.md) |
| データ・モデルをチームで引き継ぐ | [任意の ClearML 連携](../integrations/clearml/README.md) |
| 選定結果の解釈・再計算の相談 | [任意のエージェント連携](advisory.md) |

### 入力名と数値の尺度を決める

入力名だけで学習する場合は、次を `numeric.json` に保存します。運転設定 `level` から位置ごとの応答 `response` を推定する例です。位置は m、値の尺度は全ケースで共通です。

```json
{
  "grid":{"x":[0,0.5,1]}, "inputs":["level"], "targets":["response"],
  "models":{"kernel":{"kind":"rbf"}},
  "cases":[
    {"id":"a","split":"train","conditions":{"level":0},"truth":{"response":[0,0,0]}},
    {"id":"b","split":"train","conditions":{"level":2},"truth":{"response":[0,1,2]}},
    {"id":"c","split":"val","conditions":{"level":1},"truth":{"response":[0,0.5,1]}},
    {"id":"d","split":"test","conditions":{"level":1.5},"truth":{"response":[0,0.75,1.5]}}
  ]
}
```

```sh
pl-field audit numeric.json
pl-field fit numeric.json -o work/numeric
pl-field evaluate work/numeric numeric.json -o work/numeric-held
```

- `inputs` は予測時に与える条件・マップ名の一覧です。CSV の数値列や NPZ の配列を自動で許可しません。実際に各候補へ渡す列は `features` で選びます。学習に与える列は予測時に知り得るものに絞ってください。
- 単位が分かる量だけ `"units":{"level":"V"}` のように追加できます。全入力を `units` に列挙する従来の書き方では `inputs` は省けます。出力は配列の順で指定するか、`"targets":{"response":"A","other":null}` のように名前と単位を並べます。解決した入力は `audit` の `units`、結果は `index.json` の `spec.targets` と `metrics` で確認できます。
- `null` は単位未指定、`"1"` は無次元です。この例の RMSE は与えた数値の尺度で読みます。訓練データで適合する標準化と逆変換は単位を換算しません。座標・部品寸法・SDF は m、時刻は s にそろえ、同じ量に K と ℃ などを混在させないでください。明示した単位は文字列で照合します。
- 入力をマスクに使うには単位 `"1"` と二値が必要です。組立が作る占有フラグと採点専用の真値マスクはそのまま使えます。物理係数・表引数・エネルギー上限・設計の上下限と目標値には根拠となる単位を指定してください。未指定の量でも同じ尺度での最小化・最大化はできます。

### 物性マップと条件を組み合わせる

`train.json` の最小例を示します。以下のファイル名は自分の格子に対応するものへ置き換えます。相対パスは指定した JSON の場所が基準です。

```json
{
  "grid": {"x":[0,0.01,0.02],"y":[0,0.01]},
  "units": {"power":"W","conductivity":"W/(m K)"},
  "targets": {"temperature":"K"},
  "models": {"local":{"kind":"unet","epochs":60},"global":{"kind":"mlp","epochs":60}},
  "cases": [
    {"id":"a","split":"train","conditions":{"power":10},"maps":"mat_a.npz","truth":"a.npz"},
    {"id":"b","split":"train","conditions":{"power":20},"maps":"mat_b.npz","truth":"b.npz"},
    {"id":"c","split":"val","conditions":{"power":15},"maps":"mat_c.npz","truth":"c.npz"},
    {"id":"d","split":"test","conditions":{"power":18},"maps":"mat_d.npz","truth":"d.npz"}
  ]
}
```

- `grid` の軸は x、x と y、または x と y と z。各軸は単調増加する実座標 [m]、各2点以上。`measure` は既定 `cartesian`、回転対称なら `axisymmetric` とし、x を非負の半径、y を軸にする。既定は節点で、隣接点の中間から中間までを積分し、両端を最初と最後の節点で切る。軸対称では環状面積を用いる。FNO と U-NO は各軸に等間隔が必要。
- 等間隔のセル中心なら `"grid":{"x":[0.25,0.75],"y":[0.5,1.5],"x_edges":[0,0.5,1],"y_edges":[0,1,2]}` のように使用する全軸のセル面 [m] を各軸の点数＋1個指定する。中心のずれと幅の差は各軸のセル幅の 0.0001 まで許容する。面の位置は学習損失・評価・物理積分・断面・描画に共通で、元の標本位置は動かさない。`plot` は対象量の無効域を隠す。
- `units` は `conditions` のスカラー値と `maps` の各キーの単位。上例の `mat_a.npz` は `conductivity`、`a.npz` は `temperature` を持つ各 [2,3] の実数配列。複数量なら `targets` に全キーを宣言。`np.savez("a.npz", temperature=array)` で作成できる。マップと教師は JSON に数値配列を直接記述することも可能。単位の変換と座標の整列はデータ作成者が行う。
- 時刻列は `times` に昇順の秒。教師・時変マップの配列順は [t,x]、[t,y,x]、[t,z,y,x]。静的マップと1時点の教師は時間軸を省略できる。異なる入力配列順なら `grid.order` に空間軸だけを指定する（例 `xyz`）。出力は常に上記の順。時間指定を省いた定常事例と時間指定のある事例を同じモデルに混在させない。計測履歴は `signals`、初期状態や既知の外乱は条件かマップで渡す。
- `id` は一意な文字列。`split` は `train`、`val`、任意の `test`。同一計算から切った窓・反復計測には同じ `group` を指定する。構造族と波形族をそれぞれ未知とする場合は `"holdout":["structure_family","wave_family"]` とし、各行に両方の族 ID を記す。訓練・検証・試験をまたぐ共有を拒否する。族やグループの実際の独立性は利用者が決める。
- 教師がない点は浮動小数 NPZ の NaN、JSON の null とする。無効な領域を除外するには例として `"masks":{"temperature":"valid"}` とし、`maps.valid` に0/1を入れる。定義域・採点域・観測・物理式のマスクには無次元（`"1"`）の0/1を使う。電力など単位のある量は値が0/1でも使えない。必要なら `features` で入力から除外する。入力には欠損や無限値を許さない。予測・設計時にも参照できるマスクだけを使う。
- `geometry`、`signals`、`conditions`、`maps` は必要なものだけ用意する。`features` を省略すると利用可能な全入力を名前順で採用。指定時は名前の配列順に固定。全候補が列を指定した `audit`・`fit` では、どの候補や物理式、マスク、保存等にも不要なマップの時間補間と保持を省く。供給した全マップの元データと時間範囲は検査し、履歴の照合にも使う。`features` 操作、予測保存、探索には全供給マップを残す。
- 時間は時刻列があれば別に付加。`"drives":{"P":"rf"}` とすれば端子 P の空間重みに rf の実現値を掛けた `drive_P` を作る。部品からの距離重みが電磁応答をそのまま表す保証はない。
- 部品は[組立の指定](geometry.md)に従い、1D区間、2D輪郭、3D直方体を `geometry.parts` に渡します。出力が面なら `surface` と世界座標の3D部品で、各面上の実位置で距離と影響度を生成できます。面内の2成分で与えた従来の部品は面内2Dとして扱います。学習後にこの区別は変更できません。
- `pl-field features work/plate/train.json -o raw` で学習定義から全ケースの入力を確認できる。教師 NPZ は未着でもよく、分割情報と教師は出力に含めない。候補や分割の検査には `audit` を使う。従来の `grid`、入力設定、`cases` だけの JSON でもよい。`targets` を省く場合は `masks` と `physical_scales` も省く。`raw/index.json` の `cases[i].available` が全特徴、`cases[i].features` が問題側の使用列、NPZ は正規化前の値で、先頭が時刻、残りは各入力の空間軸。ケース固有の `grid` と `origin_time` は各ケースに記録し、入力で配列順を指定した場合は `array_order` が保存時の空間軸順を示します。別格子の入力は `map_grids` の座標順に従います。
- 新規予測では同じ入力定義の `{"cases":[...]}` だけを用意する。`truth` と分割指定は外す。後日 `score` を行うときは元の行を保持し、対応する `truth` を加える。入力や時刻を変更した同じ ID は拒否する。探索での[訓練・検証への使用歴](examples/thermal.md)は元軌道で判断し、出力時刻を間引いた同じ入力も使用済みとして扱う。`evaluate` は学習時の元設定を使い、全分割の入力マップとケース定義が一致することを確認し、保留分だけを復元予測して評価する。選定を見直したら同じ試験の成績を独立確認に使わない。
- `Predictor.predict` と `query` だけを使うときは保存専用の入力を省略できます。保存時には `save_inputs` を用意してください。入力列を指定しても、指令の制限や物理検算・観測に使う入力の検証は続きます。比較を再現するときは `features` に列名と順序を明記してください。

入力と教師、異なる分割の教師には別々の NPZ を使います。複素数は事前に実部・虚部などへ分けてください。`fit` は保留教師 NPZ を開きません。保留値を JSON に直接書くと設定読込時に読み込まれますが、訓練・変換・選定には渡りません。隔離する場合は `truth` に後から配置するパスを指定してください。新規学習では `evaluate` 時に教師の参照パスも照合します。同一内容の別コピーや同じパスでの中身の差し替えは検出できないため、データ版と分割も保管してください。

比較に使った実測信号のうち、選択した候補の入力・マスク・保存・物理式に不要なものは予測・探索から省けます。後日の照合には予測時に渡した信号と時刻を使います。新規設定では結合重みや静的端子に非ゼロの値を使うとき、[組立の単位](geometry.md) `geometry_units.link`、`geometry_units.drive` をそれぞれ指定します。従来の保存モデルに宣言がないときは学習時の単位を別途確認してください。

### 1D・2D・3D の定常場と時刻列

[dimensions.py](examples/dimensions.py) は同じ解析例を線・面・体積で生成します。第2引数を `1`、`2`、`3` から選び、定常なら `--transient` を省きます。以下は案件フォルダで、初期温度 T0 と別の時刻列で与える既知の発熱率 Q を使う例です。

定常例は座標型・U-Net と、同じ入力条件の RBF を圧縮なしの `kernel` と出力基底1成分の `reduced` で比較します。下の手順で `--transient` を外し、`run/summary.json` の検証誤差と採用候補を確認してください。定常例では電力による変化が全点で一様です。局所変化がある実問題では [RBF のランクとピークの検証](models.md) も行ってください。

```bash
python examples/dimensions.py work/cube 3 --transient
pl-field audit work/cube/train.json
pl-field fit work/cube/train.json -o work/cube/run
pl-field evaluate work/cube/run work/cube/train.json -o work/cube/test
pl-field predict work/cube/run work/cube/request.json -o work/cube/pred
pl-field measure work/cube/pred work/cube/measure.json -o work/cube/readings
pl-field score work/cube/pred work/cube/reference.json -o work/cube/paired
pl-field plot work/cube/pred --case probe --field T --frame 1 --axis z --at 0.25 -o work/cube/cut.png
```

`--frame` は0始まりで、ここでは 0.35 s です。3D では軸と断面位置 [m] が必要です。1D・2D では `--axis` と `--at` を省くと線・面を描きます。定常や単時点ではフレーム0を使います。

過渡例では、各時刻を予測する `points` と `grid`、固定格子をまとめて返す `compressed`、履歴を更新する `history` を同じ初期条件で比較します。この例で変化する入力分布は T0 と Q の2方向なので、`compressed` は `"kind":"mlp","input_rank":2` です。`audit` で `projected` と `scalar_inputs` を確認し、`run/summary.json` で候補別の誤差と採用理由を読みます。この例は電力と初期温度を連動させています。独立に変えたい場合は、電力だけ・初期温度だけが違う対を検証用にも確保し、両者の組合せを変えて教師を作り直してください。

- `origin_time` [s] があれば、その時点までに到着した実測と既知の指令を使います。省略時は各時刻までの履歴を使います。[実測の到着と履歴照合](signals.md#自分の入力への置換)を確認し、同じ運転の時間窓は同じ `group` にまとめます。訓練時の起点が複数なら [経過秒も自動で使います](models.md)。
- 起点を指定すると、既定で起点の入力も用意します。起点の入力がなく最初の要求時刻から計算する場合は、学習 JSON の最上位に `"forecast_start": "first_query"` を指定します。旧資産では元の計算時刻を維持します。返す時刻は `times`、起点を加えた検算用の時刻列は `physics_times` です。独立時刻のモデルは要求外の起点を検算・物理損失で必要なときだけ計算します。[初期条件と時間差分を保存後にも検算](physics.md)するには `times` に起点を含めます。GRU はケースごとにリセットし、計算フレームごとに更新します。表示だけを減らす場合は保存後にフレームを選びます。
- `map_times: {"Q":[0,0.5,1]}` は既知の連続場を実時刻で線形補間します。起点を追加するときはその点も覆います。外挿はしません。カテゴリ、マスク、未来の実測には使えません。初期分布 `T0` など時間に依存しない入力には、空間配列を一枚だけ渡します。`T0` は入力名で、初期条件の検査には式 `T-T0` も指定します。
- `cases[].grid` は同じ軸・両端の節点座標を全軸指定して解像度を変えます。使用可能な方式は[対応表](models.md#dimensions)にあります。点列、線、斜面、別の観測時刻と一部欠測には [観測と教師](observations.md) の `teachers` を使います。教師点の誤差と被覆率を確認します。

<a id="volume-surface"></a>
### 3D 入力から面を返す三つの候補

[volume_surface.py](examples/volume_surface.py) は供給済みの立方体形状、初期温度と熱源を使い、3候補を同じ面の温度だけで学習・選定します。

```bash
python examples/volume_surface.py work/plane --height 0.25
pl-field fit work/plane/train.json -o work/plane/run
pl-field evaluate work/plane/run work/plane/train.json -o work/plane/test
pl-field predict work/plane/run work/plane/request.json -o work/plane/selected
pl-field score work/plane/selected work/plane/reference.json -o work/plane/selected-score
pl-field predict work/plane/run work/plane/request.json --model direct -o work/plane/direct
pl-field predict work/plane/run work/plane/request.json --model via_volume -o work/plane/trace
pl-field measure work/plane/trace work/plane/measure.json -o work/plane/readings
pl-field score work/plane/trace work/plane/reference.json -o work/plane/paired
pl-field plot work/plane/trace --case probe --field T --frame 1 -o work/plane/trace.png
```

`map_grids.volume` は `maps` に並べた入力名に専用の節点 `grid` を与えます。元の配列順は `zyx` です。`geometry.sdf` は静的な符号付き距離 [m] のマップ名、負側が内部であること、境界の説明を記録します。推論で不要な場合は対応するマップと宣言を一緒に省けます。片方だけの指定や異なる境界は拒否します。`surface.origin` [m] と `basis` の直交単位ベクトル2本で、要求格子の x, y を面内の u, v として世界座標に写します。

部品から3D特徴を作る場合も同じ入力格子を使えます。例えば `"map_grids":{"volume":{"grid":{"x":[0,1],"y":[0,1],"z":[0,0.5,1]},"geometry":["geom_sdf","geom_port_P"],"maps":["T0"]}}` として、各ケースに端子P付きの部品と別途既知の初期分布 `maps.T0` [K] を渡します。外部の既知量がなければこの群の `maps` は省略可能です。生成列には `units` の入力を重ねません。物性や境界条件には `geometry_units` が必要です。生成列の格子は一つに限定し、`drives` を指定した端子の `geom_port_端子名` も含めます。同じ格子で時変の `drive_端子名` を生成します。別格子の入力は [`gino`・`rigno`（共通の物理座標系）](models.md#graph-operators)、[`gnot`](models.md#attention)、`mlp`、定常の `rbf`、座標型（`coordinate`、`deeponet`、`multi_deeponet`、`mionet`、1格子の分布を使う `cnn_deeponet`）に渡せます。

3D形状の静的特徴は時刻に共有し、体積では指定した列だけを薄い層に分けて計算します。float64 なら 1 列 96³ 点で 6.75 MiB です。面で十分なら体積入力を省きます。面から等距離にある部品など、面だけでは結線の違いが消える例では体積上の端子列と比較してください。供給された全体SDFだけから個別の部品・材質・結線は推定しません。

大規模な `audit`・`fit` と `cv` 内の学習では、検証済みの入力・教師・マスクや学習用の変換結果を必要に応じてOSの一時領域に保管します。一括予測・保留評価・探索の保存でも、CPU上の出力が1ケース128 MiBを超え、時刻を分けて処理できる場合に一時領域を使います。[長い履歴の計算](models.md#point-memory)は一時保存の有無にかかわらず、必要に応じて直前の状態と時刻を引き継ぎます。単件の返却と座標の自動微分で一括計算が必要な場は対象外です。データの保管が許されるローカルの一時領域と空き容量を確保してください。作成・書込みができない場合は以後の配列をメモリに保持します。一時データは参照が解放されると消え、保存した場の再採点には不要です。1ケースの読込み、全結合層や出力場などに必要なメモリは残ります。

どの候補も `T` を `[時刻,v,u]` で返します。`measure` で面平均、1D線、別時刻の点列を取得できます。保留評価は検証で選んだ候補だけに行い、別候補を調べるときは上の `--model` で明示します。

| 目的 | この例の候補と計算 |
|---|---|
| 面上の座標から直接求める | `direct`。面の局所座標で復号します |
| 3D節点の値から面を求める | `via_volume`。`volume_grid: "volume"` で入力格子を指定し、補間に必要な節点だけを重複なく復号します。各点を物理単位に戻してから面へ補間します |
| 固定した面を小さな入力から求める | `compressed`。この例では T0 の振幅だけが変わるため、体積入力を1成分に射影して MLP に渡します。SDF や熱源の変更は学習していません |

```python
from pathlib import Path
from pl_field import Predictor, read_task

root = Path("work/plane")
case = read_task(root / "request.json")["cases"][0]
p = Predictor(root / "run", "via_volume")
surface = p.predict(case, root=root)
inside = p.query(case, [[0.1, 0.5, 0.25], [0.2, 0.1, 0.5]], root=root)
print(inside["times"], inside["units"]["T"], inside["fields"]["T"])
print(surface["fields"]["T"].shape)  # (4, 6, 10)
```

`query` はマスクのない節点領域の座標型で、復号器を指定点 [m] で直接評価します。面の直接予測は `[u,v]`、体積経由では `[x,y,z]` で `internal_volume` が真です。格子点間では格子からの補間と値が異なり得ます。面だけに教師がある場合、体積内部や法線微分の正しさは別のデータで確認する必要があります。

全場や多くの点が必要な場合も、[大きな場と長い履歴の計算](models.md#point-memory)に追加設定は要りません。過渡では計算に必要な時刻列を保ち、出力を絞るときは上の `measure` で観測時刻を指定します。
保存した予測場の観測だけを行う場合、`measure` は全量の整合性を確認し、観測に使う量を保持します。物理式を検算するときは全量を使用します。

<a id="absorption"></a>
### 1D の吸収係数と 2D の入射強度から 3D の発熱を求める

[吸収の例](examples/absorption.py)では、深さ方向の4層に `alpha` [1/m]、入射面の6×8点に `beam` [W/m²] を与えます。出力は一辺1 mの立方体内の発熱率 `q[z,y,x]` [W/m³]。散乱・反射のない平行光を仮定し、層に入る強度と出る強度の差を厚さで割ったセル平均を教師にします。分割ごとに異なる層分布と強度分布を組み合わせます。

```bash
python examples/absorption.py work/beam
pl-field audit work/beam/train.json
pl-field fit work/beam/train.json -o work/beam/run
pl-field evaluate work/beam/run work/beam/train.json -o work/beam/held
pl-field predict work/beam/run work/beam/request.json -o work/beam/pred
pl-field measure work/beam/pred work/beam/measure.json -o work/beam/power
pl-field score work/beam/pred work/beam/reference.json -o work/beam/paired
```

- 元の入力配置を保つ場合、`map_grids` に固定した深さの点列と入射面の格子を別々に登録します。通常の RBF、層を固定すれば強度に対してアフィンとなる RBF、各列の特徴とペアの積を使う `multi_deeponet`（`branches`）、各列の係数を掛ける `mionet`（`product`）を比較します。強度を電場振幅に置き換えると二乗が必要になり、このアフィンの仮定は使えません。
- 同じ場所で入力の組合せを学ぶ場合は `python examples/absorption.py work/cells --cells` を実行し、上の各コマンドで `work/beam` を `work/cells` に換えます。各層は面内で一様、入射強度は光線ごとの境界値なので、ここでは両者を全セルに展開できます。伝播後の強度は与えません。`coarse` は入力を先に縮小する U-NO、`local` は元セルの特徴を残して粗格子と結合する `cell_fno` です。元の解像度で広域応答を学ぶ `fno`（`fourier`）と、同じ層に周辺セルの積分を加えた `local_fno`（`integral`）も比較します。位置の対応が不明な別空間の入力にはこの展開を使いません。

[注意機構を比較する例](models.md#attention)では、例の生成時に `--attention` を加えます。別配置を保つ場合は `gnot`（候補名 `sources`）、`--cells` を併用すると全セルで状態を共有する `transolver3`（`states`）が加わります。元の分割・比較候補を保ち、同じ手順で学習・検算できます。

`run/summary.json` の `selected` は検証で選んだ候補です。保存した各候補も `predict` で調べられます。例えば最初の例では `pl-field predict work/beam/run work/beam/request.json --model product -o work/beam/product`、セルの例では `pl-field predict work/cells/run work/cells/request.json --model integral -o work/cells/integral` を使います。`measure` と `score` の入力には各予測先を、出力には新しいフォルダーを指定します。この例はセル中心場なので、任意点の直接照会には次の節の節点格子を使います。`power/summary.json` の `cases.new.absorbed` は192セルの体積積分で、単位 `(W/m3)*m3` は W です。照会例では入射電力 1.8 W、光学的厚さ 1.05 なので、解析値は 1.8 × (1 − exp(−1.05)) ≈ 1.17011 W です。総量が合っていても層ごとの偏りは残り得ます。`paired/summary.json` の場の誤差も確認してください。自分の問題では、固定する入力と入れ替える入力を分け、訓練にない組合せと成分自体が未知のケースの両方で比較します。

<a id="point-decoders"></a>
### 初期温度と熱源を別々に変え、面上の任意点を予測する

初期温度 T0 [K] の振幅5通りと熱源 Q [K/s] の強さ3通りを交差させ、検証と保留には別の振幅・強さを使います。`--vary-source` の既定は面の任意点を直接照会できる2方式です。[`--graphs` を加える](models.md#graph-operators)と、同じ面格子で GINO・RIGNO も比較できます。`coordinate` は入力と座標を各点で結合し、`deeponet` は入力から求めた係数を各点の滑らかな基底に掛けて和をとります。どちらも時刻ごとに計算し、履歴を自動で保持しません。物理式の時間微分は従来どおり時刻列の差分です。

```bash
python examples/volume_surface.py work/cross --vary-source
pl-field fit work/cross/train.json -o work/cross/run
pl-field evaluate work/cross/run work/cross/train.json -o work/cross/test
pl-field predict work/cross/run work/cross/request.json -o work/cross/pred
pl-field score work/cross/pred work/cross/reference.json -o work/cross/paired
```

```python
from pathlib import Path
from pl_field import Predictor, read_task

root = Path("work/cross")
case = read_task(root / "request.json")["cases"][0]
p = Predictor(root / "run")  # 検証で選んだ候補。個別に見る場合は第2引数に "deeponet" などを指定
points = [[.15, .25], [.45, .75]]
direct = p.query(case, points, root=root)
rule = {"field": "T", "spatial": "profile", "unit": "K", "points": points}
sampled = p.predict(case, root=root, observations={"probe": rule})["observations"]["probe"]
for t, values, frame in zip(direct["times"], direct["fields"]["T"], sampled["values"], strict=True):
    print(t, values, frame["value"])  # 時刻 [s]、直接照会 [K]、面格子からの補間 [K]
```

`run/summary.json` の `selected` はこの例では面格子で選んだ候補です。点列の教師を使う場合も、`fit`・`evaluate` は格子上の物理場を教師位置に補間します。`query` を使う用途では両候補を検証用の同じ位置・時刻で直接照会し、その位置の参照と比べてください。上の2列の差だけでは、どちらが正確か分かりません。格子点間で候補の優劣が変わることがあります。

同じ立方体で自分の入力を使う場合は、各 NPZ の `sdf` を残して `T0` と `Q` を同じ格子順で差し替えます。学習・検証・保留の `truth.T` と照合用 `reference.json` も各入力に対応する実データと出所に更新してください。この例の `input_rank:2` は独立に変わる分布が2方向だからです。形や位置も変わる場合は、まず射影を外した候補と比べます。平均を保ったままピークを動かす例を検証に含め、必要なら[ピーク誤差に上限](models.md#selection)を設けます。中央線だけの教師で壁付近の精度を判断できません。

**入力の結び方を比較する場合**　同じ例の `train.json` の `models` に次の候補を加え、`fit` を新しい出力先で実行します。例えば `pl-field fit work/cross/train.json -o work/cross/compare` の後、`Predictor(root / "compare", "local")` で上の点を照会できます。

```json
{"local": {"kind":"cnn_deeponet", "features":["T0","Q"], "width":24, "epochs":80, "every":10, "batch_size":15, "lr":0.008}}
```

上の候補を別名で加え、`kind` を `multi_deeponet` または `mionet` に替えると、T0 と Q を別々に符号化して両者の組合せを学びます。入力同士の位置対応を必要とせず、異なる固定格子にも使えます。`cnn_deeponet` は出力と同じ固定格子か、`map_grids` の1グループにまとめた分布から近傍の組合せを学び、出力の照会点は互いに独立に扱います。条件・波形・時刻は畳み込みません。時刻ごとに入力が必要で、過去の状態は保持しません。入力の変化が少数の成分だけなら、この例の射影も有力です。設計で使う際は、同じ検証条件で位置や物性を変え、目標への近さと上限違反の両方を確認してください。

<a id="case-points"></a>
### 案ごとに異なる表面点群から共通の面を予測する

同じ位置で複数の物理量を観測する場合は一つの `map_grids` 群にまとめます。`points` に配列名を書くと、各ケースの `maps` 内で座標と値を一緒に読みます。JSON の代わりに同じキーを持つ NPZ へのパスも使えます。候補の `features` に選ぶのは `u`、`gain` などの物理量です。

| 配列 | 意味 |
|---|---|
| `points` | [N,d] の座標 [m]。群ごとに d は1〜3のいずれかで固定。ケースごとに N と位置を変えられます |
| `weights` | 任意の正の [N]。省略で等重み、単位なしは比率のみ。相対重みが選択精度でゼロになる場合は拒否します。`weight_unit` が `m`、`m2`、`m3` なら代表長さ・面積・体積の総量も入力になります |
| `parts` | 任意の整数 [N]。群内で同じ部品に属する点を同じ番号にします。番号に大小や案をまたぐ意味はありません。材質、役割、端子、接続状態などは必要な物理列で表します。保存時には行順と番号を整理し、所属の対応を残します |
| `maps` の各列 | [N] または [時刻,N]。列の時刻が異なるときは `map_times` を指定。座標・重み・所属はケース内の全時刻で共通です |

単位なしの重みでは、同じ群の `[1,2,1]` と `[4,8,4]` は同じ入力です。新規学習の履歴では読み込んだ倍精度の値が群ごとに厳密に比例するときだけ共通倍率を除きます。探索の順位付けでは、重複する固定点と可変点群の併用時も、相対重みの丸め幅内の差だけでは識別できないと扱います。予測値と適否は残ります。`weight_unit` がある場合と参照照合には元の値を使います。丸めや再標本化を含む同一運転は `group` でまとめてください。

以下の `train.json` は、部品ごとに u と gain をそれぞれ面積平均し、両平均の積を部品面積で加重平均した値を面全体に返す操作例です。部品内で u と gain が異なる b の正解は (2×2＋4×1)/2 = 4 V です。

```json
{
  "grid":{"x":[0,1],"y":[0,1]},
  "surface":{"origin":[0,0,0],"basis":[[1,0,0],[0,1,0]]},
  "units":{"u":"V","gain":"1"},"targets":{"v":"V"},
  "map_grids":{"wall":{"points":"xyz","weights":"area","weight_unit":"m2",
                       "parts":"owner","maps":["u","gain"]}},
  "models":{"regions":{"kind":"rigno","epochs":5},"attention":{"kind":"gnot","epochs":5},
            "integrals":{"kind":"part_integral","epochs":5},
            "volume":{"kind":"gino","latent_grid":[4,4,4],"modes":2,"epochs":5}},
  "cases":[
    {"id":"a","split":"train","maps":{"xyz":[[0,0,1],[1,1,1]],"area":[1,1],
     "owner":[3,7],"u":[1,3],"gain":[1,1]},"truth":{"v":[[2,2],[2,2]]}},
    {"id":"b","split":"train","maps":{"xyz":[[0,0,1],[0,1,1],[1,1,1]],"area":[0.5,0.5,1],
     "owner":[1,1,2],"u":[1,3,4],"gain":[1,3,1]},"truth":{"v":[[4,4],[4,4]]}},
    {"id":"c","split":"val","maps":{"xyz":[[0,0,1],[1,1,1]],"area":[1,1],
     "owner":[8,9],"u":[2,4],"gain":[1,1]},"truth":{"v":[[3,3],[3,3]]}}
  ]
}
```

新しい4点の `request.json` を用意します。

```json
{"cases":[{"id":"new","maps":{"xyz":[[0,0,1],[0,0.5,1],[1,0,1],[1,1,1]],"area":[0.5,0.5,0.5,0.5],"owner":[7,7,8,8],"u":[1,3,2,4],"gain":[1,2,1,1]}}]}
```

```bash
pl-field features train.json -o inputs
pl-field audit train.json
pl-field fit train.json -o run
pl-field predict run request.json -o pred
```

`inputs` の NPZ で各列と配置の対応、`run/summary.json` で選定結果、`pred/index.json` が示す NPZ の `v[0]` で 2×2 の予測 [V] を読みます。手計算は 3 V です。訓練2例・5エポックでは精度を判断できません。実データでは同じ設計の負荷違いを同じ `group` にまとめ、未使用の形状で場・変更差・制約余裕を確かめます。[部品別の積分](models.md#part-integral)は所属を持つ点群1組を使います。既知の距離積分や分布も与える場合は、同じ点群と出力格子のマップを併用できる GINO・RIGNO・GNOT と比較できます。[各方式の成立条件](models.md#graph-operators)を参照してください。

<a id="residual-from"></a>
### 予測時にも得られる簡易計算の場を補正する

同じ案・負荷の簡易計算があるときは、候補の `residual_from` に「予測量名 → 基準マップ名」を指定できます。この `train.json` では両候補に同じ温度分布を与え、`corrected` だけが T − coarse を学習します。教師はどちらも実際の温度 T [K] です。

```json
{
  "grid":{"x":[0,0.5,1]},
  "units":{"coarse":"K"},"targets":{"T":"K"},
  "models":{"direct":{"kind":"mlp","epochs":150},
            "corrected":{"kind":"mlp","epochs":150,"residual_from":{"T":"coarse"}}},
  "cases":[
    {"id":"a","split":"train","maps":{"coarse":[300,302,300]},"truth":{"T":[300,303,300]}},
    {"id":"b","split":"train","maps":{"coarse":[300,306,300]},"truth":{"T":[300,309,300]}},
    {"id":"c","split":"train","maps":{"coarse":[300,310,300]},"truth":{"T":[300,315,300]}},
    {"id":"d","split":"val","maps":{"coarse":[300,304,300]},"truth":{"T":[300,306,300]}}
  ]
}
```

新しい `request.json` にも、その条件で再計算した基準を渡します。

```json
{"cases":[{"id":"new","maps":{"coarse":[300,308,300]}}]}
```

```bash
pl-field audit train.json
pl-field fit train.json -o run
pl-field predict run request.json --model corrected -o pred
```

`run/summary.json` で検証成績と選定を比較し、明示した候補の `pred/index.json` が指す NPZ の `T[0]` を読みます。物理式・評価・保存・探索にも基準を足し戻した温度が渡ります。再加算は不要です。この例の参照は [300,312,300] K です。検証1件の操作例なので精度の保証には使えません。実際の採用時は未使用の設計で簡易計算単独とも比較してください。

基準は出力格子・評価時刻に対応し、予測量と同一の単位を明示した入力列です。別格子の結果は先に位置を合わせます。学習済みの簡易モデルを使う場合も、検証・保留の正解や未来の実測を含めないでください。探索では案・負荷ごとに基準を用意します。基盤が簡易計算を実行したり、予測を物理範囲内に切り詰めたりすることはありません。[対応する候補と制限](models.md#correction)を参照してください。

### 軸対称の入力から線上の温度を予測する

入力が回転体の断面なら、その格子の `measure` を `axisymmetric` にします。x は非負の半径、y は軸方向 [m]、配列は [y,x] です。各節点が受け持つ環状の体積で入力統計と射影を重み付けします。部品から生成した分布と端子の駆動分布も同様です。断面の接触長を回転体の接触面積に変換する設定ではありません。

次の `train.json` は発熱率 Q から温度 T を返す最小例です。最上位の `grid` と `measure` は出力側です。別格子はそれぞれ省略時に `cartesian` となります。固定点列には `measure` を付けず、必要なら [点ごとの重み](models.md#dimensions) を渡します。

```json
{
  "grid":{"x":[0,1]},
  "map_grids":{"body":{"grid":{"x":[0,0.5,1],"y":[0,1]},"maps":["Q"],"measure":"axisymmetric"}},
  "units":{"Q":"W/m3"},"targets":{"T":"K"},
  "models":{"net":{"kind":"coordinate","input_rank":1,"width":8,"epochs":20}},
  "cases":[
    {"id":"a","split":"train","maps":{"Q":[[0,0.5,1],[0,0.5,1]]},"truth":{"T":[300,301]}},
    {"id":"b","split":"train","maps":{"Q":[[0,1,2],[0,1,2]]},"truth":{"T":[300,302]}},
    {"id":"c","split":"val","maps":{"Q":[[0,0.75,1.5],[0,0.75,1.5]]},"truth":{"T":[300,301.5]}},
    {"id":"d","split":"test","maps":{"Q":[[0,0.6,1.2],[0,0.6,1.2]]},"truth":{"T":[300,301.2]}}
  ]
}
```

`request.json` には `{"cases":[{"id":"probe","maps":{"Q":[[0,0.9,1.8],[0,0.9,1.8]]}}]}` を保存します。

```bash
pl-field audit train.json
pl-field fit train.json -o run
pl-field evaluate run train.json -o test
pl-field predict run request.json -o pred
```

`audit` の `map_grids.body` と射影列、`test/index.json` の保留誤差、`pred/index.json` の予測ファイル名を確認します。半径方向の重みの比は 1:8:7 で、訓練2件の Q の平均は 1.03125 W/m³ です。直交格子では 0.75 W/m³ です。この小例は操作と重みの確認用です。

### 2D 温度場を 1D の線上だけで学習する

```sh
python examples/line_teacher.py work/line
pl-field audit work/line/train.json
pl-field fit work/line/train.json -o line-run
pl-field evaluate line-run work/line/train.json -o line-test
pl-field predict line-run work/line/request.json -o line-pred
pl-field measure line-pred work/line/measure.json -o line-read
pl-field score line-pred work/line/reference.json -o line-score
```

この例は低出力側と高出力側の2条件で、ベクトル入力、座標入力、対数温度を使う座標入力を選定します。後着の 1.5 W と保留の 2.5 W は選定に使いません。

観測点が同じ3点でも、中央線だけでは上下の温度勾配の向きを見分けられない場合があります。配置を変えて比較するには、別の出力先で `teachers.scan` と計測用の `observations.scan` の `section` を外し、両方に `"points":[[0,0.3],[0.25,0.7],[1,0.3]]` を指定します。教師と後着参照の `truth.scan` も各位置の値に差し替えます。この例の解析値は `3 + power/2 + 2*x + y` K です。実測では同じ順に測った値を使います。面内の最大値で設計を選ぶ場合は、教師から外した位置でも独立に測定・計算して確かめてください。

`targets.T` は予測する場、`teachers.scan` は実測位置です。単位は元の場から継承し、明記した場合は照合します。`section` は 2D 上の直線で、全時刻の `truth.scan` は [時刻数, u の点数]（定常なら [u の点数] でも可）です。場を物理量へ戻してから線に補間し、既定では線長と時間で重み付けします。対象は直交座標の節点格子で、座標は m、時刻は s です。訓練に線だけを使えるのは場の損失で学習する候補です。検証・保留では各教師の位置に有効な参照が必要です。`count`、`expected`、`coverage` は有効点数、要求点数、測度による被覆率です。

**訓練は線、検証は面を使う場合**　上の例の `train` 行と `teachers.scan` を残し、`val` と `test` 行の `truth.scan` を面の参照に置き換えます。最高温度の誤差も 0.5 K 以内に収めたい場合の設定例です。

```python
import json
from pathlib import Path

src = Path("work/line/train.json")
job = json.loads(src.read_bytes())
for row in job["cases"]:
    if row["split"] in ("val", "test"):
        power = row["conditions"]["power"]
        row["truth"] = {"T": [[3 + power/2 + 2*x + y for x in job["grid"]["x"]]
                              for y in job["grid"]["y"]]}
job["selection"]["observations"] = {"peak": {"field": "T", "unit": "K", "spatial": "max", "max_abs": 0.5}}
src.with_name("plane.json").write_text(json.dumps(job), encoding="utf-8")
```

```sh
pl-field audit work/line/plane.json
pl-field fit work/line/plane.json -o plane-run
pl-field evaluate plane-run work/line/plane.json -o plane-test
```

`metrics.scan` は面から抽出した線との比較です。`observation_errors.peak` は元の面から計算するため、線と面の誤差を二重に加算しません。線だけを渡すと面の最高温度の確認は未完了になり、この条件で自動選定できません。同じ行に `T` とその `scan` を併記しないでください。複数の点列・断面が同じ場を参照する場合も元の場は一つで足ります。

`train` 行の `truth.T` は格子教師になります。CV で面を検証のみに使う場合、その行は毎回 `val`、`outer`、`exclude` のいずれかに割り当てます。

線教師の比較尺度は `selection.scales.scan` です。既定では訓練で観測した T の測度付き標準偏差を使います。複数の誤差をまとめて選ぶとき、訓練値が一定の量には既存の `selection.scales` で許容できる誤差の大きさを与えます。例えば電位の比較尺度を 1 V とする場合、mV で表した入力では `"selection":{"scales":{"voltage":1000}}` とします。教師がない量だけ `physical_scales` を代用します。単一の評価量では従来の指定のまま選べます。[尺度の使い分け](models.md)も確認してください。

`loss_scales.T` は候補内の学習だけに効きます。追加の内部場は候補の `internal_targets` に `{"q":{"unit":"K/m","scale":1}}` のように指定し、`internal_physics` に `[{"name":"flux","expr":"q+dx(T)","unit":"K/m","weight":0.5}]` などの拘束を与えます。内部場は検証順位にも公開予測にも加えません。

### 後着の正解と独立確認

`score` と `confirm` は ID と物理入力が一致する参照を、行順に依存せず照合します。教師は保存した場と同じ座標・時刻・単位で用意します。同条件の反復測定には個別の ID を使い、学習時は元の軌道単位で分割してください。

<a id="reference-average"></a>

**後着の正解を装置ごとに比較する**　`score` は既定でケース等重みです。装置ごとの運転数が違うとき、参照 JSON の `cases` と同じ階層に `"average":"group"` を加え、各参照行に `"group":"装置A"` など空でない文字列を指定すると、群内、群間の順に等重みで集計します。`pl-field score pred reference.json -o paired` の `paired/summary.json` で `average` と群指定時の `groups` を確認できます。群は参照側で指定し、学習時の設定や予測索引から自動継承しません。独立参照だけの集計も、その中で有効な群を使います。最大誤差と設計案の採否は平均しません。

`evaluate` と比べるには同じケース・群・教師・採点域をそろえます。例えば選定が線教師 `scan` なら `score` にも `truth.scan` を用意します。`truth.T` に全場を渡すと全場を評価します。

|評価する入力|全有効域|選定用マスクがあるときの採点域|
|---|---|---|
|保留全件、または照合できた全件|`metrics`|`selection_metrics`|
|保留中の新規入力、または独立参照のある新規入力|`new_input_metrics`|`new_input_selection_metrics`|

たとえば未知の装置条件で電極付近だけを確かめる場合は、電極付近を `selection.masks` に指定して学習し、`evaluate` の `index.json` または `score` の `summary.json` で `new_input_selection_metrics` の件数・被覆率・RMSE を読みます。群の重みは該当ケースの中で計算します。新規入力は履歴上の区別です。未知の装置を試すには装置ごとに分割してください。該当入力なしの `{}` と有効な参照がない量の `rmse: null` は誤差ゼロを意味しません。

外部参照では、計算・計測の元記録から確認した単位を参照 JSON の `targets` に一度記載します。線教師 `scan` なら対応する場 `T` を指定します。既知の単位の不一致は両操作で止まります。`score` は単位が不明でも数値比較でき、照合結果を全体と `provenance` の各ケースの `units_checked` に返します。`independent` は出所の区別で、単位を保証しません。`confirm` は提出した量の単位を確認できなければ確定しません。旧参照を使う場合は元を保存し、別の要求ファイルに確認した単位を追記してください。モデルや予測索引を手で変更しないでください。

参照の出所が分かるときは、参照 JSON の `cases` と同じ階層に、該当する ID ごとの記録を加えます。次は平板の解析解を学習や調整に使っていない場合の抜粋です。

```json
{"targets":{"phi":"V"},
 "provenance":{"new":{"source":"capacitor.py analytic V*x/L v1",
                      "derived_from_prediction":false,"used_for_training_or_tuning":false}}}
```

- 計算版・実験番号と両方の `false` を申告します。入力と面の照合が成立し、割当に矛盾がなければ `independent` です。予測由来は `self_reference`、学習・調整済みは `reused`、情報不足は `unknown` です。
- 1 回の `score`・`confirm` で異なる条件や時刻に同じ参照ファイルを割り当てると、関係する全行を独立集計から外します。同条件の反復でも、同じファイルに学習・調整済みか予測由来の申告があれば、独立と申告した行は `conflicting_reference` になります。通常の比較は残ります。`summary.json` の `provenance` を確認し、出所を直した参照で保存場を再採点できます。ハードリンクは同じ実体です。別ファイルへの複製や直書きの由来は申告が必要です。値の一致だけでは出所を決めません。
- 予測ファイル自身や、新しい予測 NPZ をそのまま複製したものは自己参照と判別します。0.2.11 以降は NPZ の ZIP コメントに予測由来の情報を記録し、読込時にケース・物理量・単位・格子・時刻・定義域の指定が索引と合うかを照合します。旧ファイルのコピーや別形式に書き出した配列は識別できない場合があります。派生データには `derived_from_prediction:true` を明記してください。
- 検証・保留教師には予測由来の印がある NPZ を使えません。別名での保存や直書きで由来が消えた場合、生成元を自動判別できません。入力・生成列に観測教師と同じ名前は使えません。予測時に既知の実測は別名と到着時刻で区別してください。
- `index.json` の `cases[i].digests` で場と補助配列を照合します。0.2.24 から実現波形、派生入力の単位の根拠、補助配列との対応も予測 NPZ に結び付けます。新しい `prediction_digest` は使用モデル・選定情報、採点マスクの割当と各ケース記録の取り違えを検出します。フォルダ単位で移送してください。旧資産は保存当時の照合範囲で読み取れます。後日検算する派生入力は予測・探索時に `"save_inputs":["rf.value"]` のように指定します。式の記録だけでは派生入力や自動微分の計算過程は残りません。
- `score` と `confirm` で `matched_cases` と `metrics` は照合全件、`independent_cases` と `independent_metrics` は独立参照だけの集計です。`score` に観測を指定すると `observation_errors` と `independent_observation_errors` も出力します。未着の ID は `unmatched` に残ります。
- 保留評価と後着参照の `metrics` は、量ごとに未提出の `omitted_cases`、提出したが対象域が全欠測の `missing_cases`、比較できた `cases` を示します。`coverage` はその量が提出されて対象域があるケースの平均です。ほかの量への保証はありません。実際に評価した教師の `reference_digest` は `evaluate` の `index.json` の各ケース、`score`・`confirm` の `summary.json` の `provenance` に残ります。選定マスクがある場合は `selection_digest` で定義域と重ねた採点域を識別し、マスク未提出と空の領域も区別します。同じ教師でも採点域が異なる誤差は直接比較できません。参照元の独立性は別途確認します。
- 実空間上の面を照合するには、参照 JSON の最上位に元の測定から得た `surface` を指定します。原点・基底が違えば停止し、合致すれば `surface_checked=true`。省略時は予測と同じ面と仮定して採点し、`surface_checked=false` と表示します。独立の申告があっても `surface_unverified` とし、独立集計・独立順位には含めません。探索の `requests.json` にある面を外部計算や測定の位置と照合してください。`measure` の外部 `fields.json` にも同じ形式を使えます。
- `audit` と `fit` の `repeated_validation_inputs` は訓練と同じ入力の検証 ID です。0.2.39 以降の新規学習では、既知と未知が混じり、[各量に未知入力の有効な参照](models.md#selection)があれば `selection_inputs` が `new` になります。候補ごとの `metrics` は全件、`selection_metrics` は選定に使った未知入力の成績です。実測の[到着時刻と計算終端](signals.md#observation-history)を確認し、元が同じ運転は `group` や `holdout` で分けてください。
- 新規の学習・予測では部品の既定値と使用中の材料（背景を含む）、予測時点で利用できる観測を解決してから照合します。未使用材料の変更や端子の既定ゲイン 1 の明記だけでは新たな入力になりません。0.2.34 以降の学習では、[組立検査専用の配置範囲・間隔](geometry.md#assembly-history)だけを変更しても同じ入力です。旧履歴から同値性を確定できないときは `unverified` です。
- 各ケースの `input_history` は、訓練または検証で同じ物理入力を使った `known`、一致しなかった `new`、履歴のない旧資産や入力省略で照合できない `unverified` を示します。新しく測った独立参照は既知条件でも検算に使えます。`independent_input_history` が独立参照の内訳、`new_input_metrics` がそのうち `new` だけの誤差です。別格子入力で出力格子だけを変えても同じ入力です。出力格子上のマップは節点を動かすと別の入力です。0.2.33 以降の新規学習では、[段階指令の値が変わらない中間点](signals.md#command-history)の有無を同一視します。一般の波形の等価性や入力マップの再標本化までは判別しません。
- 0.2.25 からの新規学習では、独自の `map_times` がなく全計算時刻に全点が一致する分布は、静的な一枚と同じ入力です。一点でも変化すれば計算時刻も照合します。`map_times` があれば値が一定でも入力時刻を区別します。`score` と `confirm` に渡す参照は予測時の配列の形と時刻に合わせます。
- 保存済みの判定はそのまま読めます。新たな予測には現行の入力履歴（通常は `v6`、逐次観測は `v7`、相対重みでは末尾に `-relative`）を使います。旧規則・混在・不完全な履歴でも予測できますが、判定は `unverified` です。未知入力の成績には集計せず、転移元にも指定できません。
- `training_usage` でも、予測と同様に最初の照会より後の `origin_time` や `times` を欠く波形は入力エラーです。指定した元タスクから現行基準で再照合しますが、[単位なし重みを持つ可変点群](#case-points)の探索では、分割と予測時の入力が一致する行に保存済みの判定を使います。転移を含む実行では転移前の履歴も含めて保存した判定を使い、予測時の入力と照合できない行の判定は省きます。
- 同じケースの面とそこから取った線を学習や保留評価で二重計上することはできません。後から面と線の参照を照合する `score` では各量を別々に集計します。線で測った誤差が面全体にも当てはまるとは限りません。

- 選定時と同じ線で再採点するには、`score` に渡す参照 JSON の最上位で `"teachers":["scan"]` のように保存済みの教師名を指定します。`pl-field score pred reference.json -o rescored` は、元場が届いたケースから保存した位置・時刻で線を抽出し、`summary.json` の `metrics.scan` に集計します。元場自体はそのときの誤差集計から外れます。直接届いた同名の線は欠測も含めて優先します。別に提出した教師も通常どおり採点し、`observations` は提出された元場を引き続き使えます。`provenance` の各ケースの `sampled_teachers` が抽出した名前です。保留評価と比べる場合は同じケース・採点域・集約 (`average`) に揃えます。省略時は従来どおり提出量ごとの採点です。
- `confirm` の独立確認に基づく順位・誤採択・取り逃しは `independent_comparison` で確認します。最上位の `best` は出所未確認の参照を含む再採点です。探索の保存後に候補の採否と物理適否が矛盾していると、元の採否を使う確認は停止します。条件の変更には `criteria` を指定してください。全負荷を独立確認した案は `confirmation=complete`、全負荷の採点ができても独立性が不足する案は `unverified`、一部未着・欠測は `partial`、全負荷未着は `none` です。独立参照のある負荷で違反が確定すれば、他の負荷が未着でも `independent_feasibility=infeasible` です。

## 手法を選ぶ

モデルの候補名は出力フォルダ名になります。大文字小文字だけの違いと、`model.json`、`summary.json` との衝突は `audit` と `fit` が出力前に拒否します。

`models` のキーは利用者が選ぶ実行名です。同じ `kind` で幅や学習率を変えた比較もできます。単独実行なら1件だけを宣言します。[転移学習](models.md#transfer)では、`initialize_from` で重みを引き継ぎます。その中で `preserve_mapping: true` を指定すると、同じ入力に対して元の予測を再現する状態から全層を更新します。新規学習と同じ検証入力で比較できます。

決めた分割で学習・選定して予測器を保存するには `fit` を使います。分割を変えて候補や選定手続を調べるには [`pl-field cv train.json plan.json -o comparison`](models.md#cv) を使います。元の `test` は最終確認に残し、CV からは予測器を公開しません。

装置ごとの運転数が違う場合、1運転を同じ重みで評価する既定の方法と、[装置を等重みで評価する方法](models.md#group-average)を選べます。後者は各ケースに装置を識別する `group` を付け、学習設定に `"selection":{"average":"group"}` を指定します。訓練の損失や物理制約の最大違反は変わりません。

`pl-field models` で利用できる方式を一覧できます。[入力の配置と出力の制限](models.md#dimensions)を確認し、[方式の選択表](models.md#方式の選択)から比較する候補の `kind` を選びます。例えば[異なる配置の融合と全点の相互作用](models.md#attention)、[方向別の伝播と細部の再現](models.md#spectral-comparison)、[各点での直接照会](#point-decoders)、[履歴を使う予測](models.md#history)では、必要な入力と検証すべき変更が異なります。

NN の `width` は隠れ幅（既定24）、`epochs` は全訓練ケースを何巡するか（100）、`lr` は学習率（0.003）、`loss` は `mse`、`mae`、`huber`（既定 `mse`）です。`every` は検証間隔（5 epoch、初回と最終回も確認）、`seed` は設定全体の乱数種（0）です。時間方向には、各時点までの実効入力を学習時と推論時で同じ方法で特徴化します。

**訓練と検証**　変換は訓練ケースだけで決めます。通常の場の教師損失は観測点に空間・時間の重みを与え、量別に計算して平均し、指定した物理損失を加えます。NN は既定で全ケースを等重みとして1巡につき1回更新します。例えば5件を `batch_size: 2` で学習すると1巡で3回更新します。実際の累積回数は候補別の `validation.json` の `history[].updates` で確認できます。[RBFやPODの係数学習、変換と尺度の指定](models.md)は方式ごとに確認してください。

選定に使う入力と採点域で、量ごとにケース内の物理重み付き MSE を求め、ケース間で平均して平方根をとります。既定はケース等重みで、[群等重み](models.md#group-average)も選べます。その値を訓練尺度または指定尺度で割り、量間で平均した値が `score` です。採用条件を満たす中で小さい値を選びます。`metrics` の RMSE、MAE、最大絶対誤差は原単位です。有効なケースの誤差に加え、`missing_cases` と全欠測を含む [被覆率](observations.md) を確認します。観測範囲や入力情報の異なる比較は解釈を分けてください。

例えば電極付近の電位誤差に上限を設けるには、入力に単位 `1` の二値マップ `electrode` を用意し、学習設定に `"selection":{"masks":{"phi":"electrode"},"max_rmse":{"phi":1.0}}` を指定します。上限を指定した量は、検証の各ケースで対象域全体の教師が必要です。省略・欠測は `audit` と候補の `unmet` に残り、採用されません。部分教師のまま比較する量は上限を外すか、比較すべき範囲を指定します。

`evaluate` と `score` は提出された評価対象を未知だけに絞りません。`metrics` は全有効域、マスク指定時の `selection_metrics` はその採点域の値です。`predict` の保存場も同じ定義で再採点できます。実測時だけ分かるマスクは [参照側の指定](models.md) を使い、教師に同名の配列を添えます。マスクや有効な参照がないときは当該ケースの `selection_unavailable` を確認します。選定域の誤差を全域で代用しません。

モデル固有の `features`、`physics_weights`、`loss_scales` と共通の `selection` を分けて設定できます。[候補の選び方](models.md#selection)を確認してください。`selected` が `null` の場合は既定の推論・探索と保留評価が停止します。調査時は `predict`・`search` に `--model 候補名` を指定し、後着参照を `score`・`confirm` で照合できます。予測による自動順位は付きません。出力 `index.json` の `features` が実際に使った入力列で、時系列には時刻も付加されます。

`audit` で候補別の `signature.features`、射影対象 `projected`、入力形式 `input_form`、学習方式 `training` を確認できます。学習・検証では条件とマップ、時系列の定義を揃えます。予測では候補が使わない条件・マップ・観測信号を省けます。特徴の生成、駆動、物理式、マスク、観測、`save_inputs` に必要なものは渡してください。指令信号は省略できません。後の照合には予測時に実際に渡した入力を使います。

**学習記録と復元**　`audit` は設定と入力を確認します。基底や射影を求めるのに十分な変動があるかは適合時に決まります。`fit` は全候補の学習と保存が終わると出力先を作成します。適合に失敗した場合は指摘された候補の設定を直し、同じ未使用の出力先で再実行できます。`summary.json` の候補ごとの `training` は場の勾配学習（field）、係数回帰（coefficients）、直接解（direct）を区別します。直接解は適合後に一度検証し、反復数 `epoch` と更新回数 `updates` を記録しません。旧履歴も参照できます。候補の設定・学習損失とケース別の検証記録は `候補名/validation.json`、復元用の構成・訓練統計は `model.json`、重みや基底は `候補名/weights.npz` に保存します。復元に教師ファイルや学習時の最適化設定は不要です。学習損失は方式間で比較せず、同じ教師位置での原単位の誤差と共通の尺度で比較します。

**予測と選定を照合する**　単件の返却値、予測・探索の索引、その結果の採点・観測・設計確認には、実行名 `model`、検証での選定名 `selected`、規格化を含む `model.json` の SHA-256 `model_digest`、重みの `weight_id` が残ります。実行名と選定名が違う場合や未選定の場合は調査用です。旧結果の欠けた項目は不明です。ダイジェストはファイル単位で、他候補の変更や整形でも変わります。全候補を移すときは `fit` の戻り値か `model.json` を読んだ辞書を `pl_field.fit_files(info)` に渡すと、予測に必要な相対パスの一覧を得られます。検証記録の一覧は `validation=True` で取得します。再採点や確認では同じ探索の `index.json`、`summary.json`、計画と配列を一緒に保管してください。

`outside` はモデルに使う各列の原単位の訓練範囲と比較します。[案別点群](#case-points)では各群の座標の軸別範囲と、単位付き測度の総量も確認し、外れると配列名を記録します。丸めの許容幅は端点の絶対値の 1e-10 倍で、ゼロ端点ではゼロです。旧モデルの再推論でもこの判定を使い、保存結果の再観測では元の判定を維持します。訓練中に一定だった列を動かしたときの応答や、範囲内の未知の組合せの精度は保証できません。

[物理式](physics.md)を使う場合は `physics` に複数の項を設定します。予測時は `request.json` で評価式を差し替えられ、`"physics":[]` は評価しない指定です。格子演算は全方式、`method=autograd` は 座標型の空間微分に使えます（`volume_grid` を除く）。入力が条件表でも部品でも複数波形でも、対応する量・領域・係数を指定すれば同じ残差を利用できます。電位の例で座標自動微分を試すには次を実行します。

```bash
pl-field fit work/plate/pinn.json -o work/smooth
pl-field predict work/smooth work/plate/request.json -o work/pinn
pl-field predict work/run work/plate/request.json --model operator -o work/pino
```

`physical_scales` で対象ごとに正の尺度を明示できます。全訓練点で教師を持たない出力は尺度、当該量へ勾配の流れる方程式または境界項が必要で、中心をゼロとします。教師のない訓練軌道では `truth` を省略できます。**選定には全対象をカバーする独立した検証教師が必要です。** 方程式の閉じ方、一意性、単位の整合は物理担当者が確認します。式の残差だけで予測精度を主張できません。

検証参照がない場合は [訓練のみの実行例](physics.md#train-only) を参照してください。`"train_only":true` は `train` だけの設定で場を学習する候補ごとに最終更新を保存します。精度未評価のため `--model` が必要です。`fit_files(info, validation=True)` はこの場合、要約と各候補の `training.json` を返します。

### 何を未知とするか

`input_history=new` は記録した元条件に一致しなかったことを示します。`audit` の候補別 `signature.features` は選んだ列、`predict` の `outside` は訓練範囲を外れた入力、`search` の `identifiable` は目的・制約の計算に届く差です。一つの判定から他の判定を推測しないでください。

保留の単位は予測したい未知条件から決めます。未知の構造族には `"holdout":["structure_family"]`、未知の波形族には `"holdout":["wave_family"]` と各ケースの対応する族名を使います。両方を列挙するとどちらの族も分割をまたげません。既知の構造と既知の波形の**未学習の組合せ**を評価する場合は、組合せごとに同じ `group`（例 `"plate2/pulse7"`）を付け、同一運転や負荷違いを一緒に保留します。組合せと単独要因の評価を分けて `cv` で比較し、最後に選定済みモデルを `evaluate` します。

例として、流速を変える試験で純流出側の外部濃度だけが異なる記録は、同じ流速・初期場・境界履歴の組に同じ `"group":"flow-01"` を付けます。これを訓練・検証にまたがって割り当てると `audit` が `split leakage` で止まります。別の流速を組ごと検証・保留に回し、流れが逆転する試験では流入濃度も変更要因に含めます。既知の初期場から区間を更新する方式では終端の次に区間がないため、最後の指令値だけを変えた運転も独立な変更対には使えません。全入力が範囲内でも組合せが未経験の場合があります。[負荷を揃えた変更差と余裕の確認](examples/thermal.md#paired)を参照してください。

## 設計案を生成する

既定では保存した物理式を検算します。探索設定の最上位に `"physics":[]` を指定すると検算を省けます。検算だけに使う条件やマップは省略可能ですが、予測・設計制約・領域・入力保存に必要なものは残します。探索で式を差し替える場合は保存場を `measure` で検算します。予測・探索の `physics_skipped=true` は元の実行での明示的な省略を示し、違反ゼロを意味しません。

**予測で案を自動選択できる条件**　検証で選んだモデルで探索します。`--model` で別候補を指定した場合や、全候補未達・選定不明の場合も、個々の `feasibility`、得点、余裕、変更量を手動で比較できます。`counts.feasible` が正でも自動順位は `best: null`、`front: []` です。訓練のみでは従来どおり、通常なら順位に入る案は `status="unvalidated"` になります。`confirm` はモデル選定と独立に参照から順位を計算します。

変更効果を検証するときは、同じ背景の基準案と変更案を全負荷ごと同じ分割に置きます。`confirm` で負荷別の変更差とその誤差を確認し、全負荷での最小余裕と採否も照合します。両案に同じ偏りがあると、差が合っていても制約判定を誤ります。

**設計に使う前の比較**　未知にしたい構造や波形ごとに負荷をまとめて分割します。例えば「全負荷で領域平均が下限以上」が条件なら、検証用の各設計で予測場と参照場を同じ領域・測度で平均し、それぞれの最小値を求めてから差を比較します。最悪の負荷が予測と参照で違う場合もあります。比較には `predict` と `measure` を使えます。これは `fit` の自動選定とは別の検討です。手順を決めてから保留分で評価し、同じ確認件数での違反、見逃し、独立参照で得た最良案の捕捉を区別します。欠測や未確認の負荷は適合に含めません。

自分で再計算する案を自動抽出する場合は、`pl_field.can_rank_designs(summary)` で探索全体の選定条件を確かめます。引数は `search` の戻り値か探索の `summary.json` を読んだ辞書です。保存した索引も使うときは `pl_field.can_rank_designs(summary, index=index)` として `index.json` の辞書を渡し、選定情報と記録済みの照合値が一致することを確かめます。`True` でも個々の案の制約、外挿、識別可否は別に確認します。0.2.31 からこの条件を新規探索と `measure`・`confirm` の基準変更時に適用します。基準を変えずに旧探索を `confirm` した場合の `predicted_best` は当時の記録です。

[熱回路の例](examples/thermal.md)で `search.json` を生成できます。`cases` は設計を共用する負荷群。`variables` に明記した値だけを全負荷で同じように変えます。機構担当は許可する部品・配置・接触・結線を、電気担当は電源の範囲と時刻刻みを指定してください。使用できる元入力のパスを `.` で区切り、配列添字は0始まりです。

```json
{
  "variables": {
    "geometry.parts.a.material":["light","heavy"],
    "geometry.links.0.weight":[0,1],
    "signals.rf.value.0":[6,10,14],
    "signals.bias.value.1":[8,12,16]
  },
  "objectives":[{"field":"T","unit":"K","spatial":"mean","time":"final","goal":"target","target":305}],
  "constraints":[{"field":"T","unit":"K","spatial":"max","upper":306.5}]
}
```

この抜粋に実際の `cases` を加えます。位置や半径、部品ごとの材料と端子、接続、指令の値や切替時刻、運転条件を変更できます。`geometry.parts` の辞書全体を複数用意すると部品数の異なる案も生成できます。候補で有効な材料・端子・特徴名が一致するようにします。指定済みの部品対の間隔制限と必須接触は変えられません。観測チャネルが必要なモデルで未来の入力を設計することはできません。

- リストだけなら直積の全件を列挙します。`budget` を指定するとその回数の乱数試行に変わり、`{"min":0.1,"max":0.2}` の連続一様抽出も使えます。`seed` で固定できます。重複試行はあり得ます。`variables` を省けば固定案の採点です。予算付きでは `"sampling":"sobol"` により準乱数の各成分を連続値またはリストの区間に割り当てられます。2の累乗の予算が適します。どの抽出法も最適性の保証はありません。大きい直積では試行数と結果 NPZ の容量を先に見積もってください。
- `field` と `unit` が対象と一致するか確認します。`spatial` は `min/max/max_abs/mean/rms/cv/integral`。複数場の点ごとの積・断面・微分・時間積分も[観測と同じ定義](observations.md)で指定できます。`cv` は重み付き標準偏差÷絶対平均で単位は `1`。平均がゼロ付近なら未判定。CV は原点を移すと変わるため、絶対温度など原点に意味のある量で使います。`mask` は入力中の0/1の領域名。`interval:[開始秒,終了秒]` は内部の標本を両端込みで選びます。
- `time` を省くと `all` で全標本を判定。`final`、`min`、`max`、`mean` は指定した時間集約に対する要求です。平均は指定範囲内の最初と最後の標本の間を台形積分した時間平均で、1点ならその値です。設計上限を全標本に課す場合は `spatial=max` と `upper` を指定し、時間平均を使いません。標本間の保証には別の確認が必要です。
- `constraints` は一項ごとに `upper` または `lower` を指定。`margins` が負なら違反です。`worst` に最悪の負荷、時点または期間、値、点の極値なら座標も残します。`objectives` は `goal=min/max/target`。各負荷・対象時点で値、符号反転値、目標との絶対差へ変換し、それぞれ最悪のものを最小化します。複数目的は各項に正の `scale` を設定します。
- 順位を付けられる案を尺度で割った目的値で比較します。全項目で同等以上かつ1項目以上で同点幅を超えて良い案があれば、その案に支配されます。`front` は支配されない案です。`weight` が0の項目もこの比較には含めます。`best` は `front` の中で重み付き和が最小の案で、同点なら列挙順で先の案です。同点許容差は相対 1e-12 です。単一目的の単位によって微小な差が失われないよう固定の絶対幅は使いません。旧結果の予測順位は保存当時のものです。
- `summary.json` の `feasible` は指定した条件での適合です。`invalid_input` は組立・入力不可、`unassessed` は採点不能、`infeasible` は制約違反、`indistinguishable` は条件変更をモデル入力で識別できない案です。`outside` は範囲外のため標準では順位から除いた案。`allow_outside:true` で探索対象に含めても外挿の記録は残ります。範囲内でも未知の構造・組合せに対する精度保証はありません。適合がなければ `best` は null です。
- `requests.json` が再計算する設計と指令、`index.json` の `realized` が実現波形、`plan.json` が採点条件です。新しい探索では `summary.json` も `index.json` と照合し、保存した順位や採否の取り違えを検出します。負荷ごとの各行に外部で求めた `truth` を足し、`confirm` で同じ制約と目的を採点します。保存後に基準を変える場合も、[予測と参照を一緒に再採点](observations.md#recheck)できます。未着の負荷がある案は `unconfirmed`、一部だけでも上限超過などが判明した案は `infeasible`。必要な観測が欠けた案は順位から除外します。`false_accepts` は誤採択、`missed` は取り逃しです。比較に使えた数は `comparable`、全負荷の独立確認が完了していない案の数は `incomplete` です。全体の誤差は届いた有効点のみで計算します。
- `confirm` の上記の集計は、探索で `feasible` または `infeasible` と判定した案が対象です。`physical_comparison` は、範囲外や識別不能で順位から外した案も含め、予測と参照の両方で物理的な適否がわかる案を同じ方法で集計します。各案の `predicted_status` が探索時の扱い、`predicted_feasibility` が予測場の制約判定です。未確認の適合を推定せず、部分確認で確定した違反は比較に含めます。
- 独立な確認だけを根拠にするときは `independent_comparison` を使います。誤採択の分母は `predicted_feasible`、見逃しの分母は `reference_feasible`。いずれもその比較の対象に限ります。`predicted_counts` は無効案を含む予測時の内訳、`confirmation_counts` は返却対象の完了・一部・未着・由来未確認の内訳です。選んだ一部を確認した結果を全案の率に広げないでください。
- `physical_input_changed` と `model_input_changed` は、いずれかの負荷で基準案から物理入力・実効入力がそれぞれ変わったかを示します。基準案・変更を戻した対照・他候補と同じ負荷で比べ、物理的な変更を実効入力が区別できないときは `indistinguishable_loads` に元の負荷 ID が残ります。別の負荷で違いが見えてもその案は順位から外れます。物理入力が同じままの負荷は除外の理由になりません。無向の結線は両端と記載順を入れ替えても同一です。各 `loads[ケースID][基準名].delta` は同じ負荷の基準案に対する観測値の差（案−基準、原単位）です。各案で最悪の時点・位置は異なり得ます。`confirm` の `delta` は独立参照差で、`predicted_delta` と `delta_error`（予測差−参照差）を併記します。基準案自体を候補に含め、両案の全負荷を独立に確認してください。基準案が保存されていない場合、基準変更後の差や参照差は空欄です。
- `individual_unavailable` は一変数だけを元に戻せなかった理由です。該当する変数を**すべて一緒に**戻したとき、`joint_input_changed` が true なら入力差あり、false なら差なし、null なら判別できません。例えば接している部品を両方 1 mm 動かせても、片側だけでは隙間や重なりを生じます。この場合の `identifiable` は案全体についての判定で、個々の変数や複数ある連動組それぞれの寄与は分かりません。`inactive` に入るのは単独で比較できて差がない変数だけです。
- `loads` は負荷別の判定根拠、`feasibility` は物理条件への適合、`identifiable` と `inactive` はモデルに渡る入力で変更が区別できるか、`outside` は学習時の範囲外、`confirmation` は外部で確認できた範囲です。変更が相殺されて基準案と同じ実効入力になる場合は、基準を探索に含めなくても `same_input_as_base` が true になります。標準化後の単精度変換や縮約で消えた差も識別不能として扱います。入力が異なっても予測が異なる保証はありません。欠測下での `margin_upper_bound` は余裕の上限です。正でも適合とは限りません。

### 構造・波形の違いが判断に届くかを確かめる

[案別点群](#case-points)の探索では、同一点の入力列と部品所属を対応させ、点順・所属番号の変更や同じ点の測度を分割しただけの違いを判断の根拠にしません。複数部品の点位置と全選択値が完全に重なるときは、部品の対応が確かめられない重みの組替えだけで識別しません。点を取り直しただけでも位置が変われば別入力になります。同じ設計の再標本を別案に含めず、再標本に対する安定性を別に確かめてください。後着参照は全時刻と元の点群で照合します。

0.2.46 以降の新規探索は、[GINO・RIGNO](models.md#graph-operators) の局所積分や [GNOT](models.md#attention) の注意集約で差が消える案も `identifiable=false` とし、自動順位・自動抽出から外します。モデルの精度で区別できない位置も対象です。例えば、同位置で反対側の状態を表す値は役割ごとに別の入力列にします。予測場、物理適否、手動比較、`confirm` は利用できます。旧モデルで新しく探索するときもこの判定を使い、保存済みの探索は当時の判定根拠で再採点します。

0.2.37 以降の新しい `search` は、負荷ごとに目的・制約の全体と個々の判断に使う時刻を調べます。例えば 2 秒後の温度が目的で、その時刻の入力分布の差が格子縮小で消えた場合、1 秒後の制約を追加してその時刻で違いが見えても、自動順位を保留します。元の入力に変化のない時刻にまで差を要求しません。途中の時刻への線形補間は寄与する両端、積分は対象区間、履歴更新型は必要な過去を含めて比較します。`model_input_changed` が真でも、一部の判断で差が失われれば `identifiable=false` になり得ます。各目的の感度や局所精度は別に検証してください。

部品から作る距離特徴では、入力格子の全節点で距離が座標計算の丸め幅内に収まる場合も、同じ距離を使った対照で識別を確かめます。例えば面の両側にある対称な熱源を区別できないときは、端子別の入力や立体の入力格子を比較します。波形の投入順を区別するには、対象の応答に合う窓平均や緩和履歴を[同じ教師で比較](examples/thermal.md#heaters)できます。

分布を `input_rank` で[射影係数](models.md#response)に置き換える場合は 0.2.35 から、FNO・UNO の `latent_grid` で入力格子を縮小する場合は 0.2.36 から、変換後の丸め幅を探索で考慮します。ほかの入力が同じで、必要な時刻の全成分がこの幅で重なる案は自動順位から外れます。元の条件や分布、予測値は丸めません。`identifiable` は入力で区別できるかを示し、予測精度や制約を満たす確率は示しません。

例えば細い発熱部を移動した2案が縮小後に区別できない場合は、`latent_grid` を外した候補や細かい格子を使う候補を同じ分割で学習し、検証で選びます。縮小した入力から `input_rank` で係数を増やしても失われた差は戻りません。元のモデルで手動比較する場合は、`requests.json` から該当案の全負荷を取り出して独立に計算できます。

`identifiable=false` の案も予測場と `feasibility` を残します。必要な案に独立な参照を用意して `confirm` で比較できます。複数時刻の新規探索では、時刻別の入力の一致関係を `index.json` に記録します。`measure`・`confirm` で `criteria` を変更するとモデルなしで識別も再判定します。旧探索の保存結果は当時の識別判定を使います。新しい判定を使うには、元の学習済みモデルと `plan.json` で別の出力先に `search` を実行してください。元の探索の `summary.json` にある `model` を `--model` で指定すれば、学習時の `selected` と違う候補も再現できます。

### 組立と外部マップを一緒に変更する

例えば上の `variables` から `geometry.` で始まる行を除き、同じ階層の `assemblies` に名前付きの全組立を用意します。以下は負荷 ID が `nominal` と `hot` の場合の構成例です。部品やマップの内容は学習時の入力定義に合わせます。

```json
{"assemblies":{
  "A":{"geometry":{"parts":{"a":{"shape":"circle","center":[0.01,0.01],"radius":0.005}}},
       "maps":{"nominal":"A1.npz","hot":"A2.npz"}},
  "B":{"geometry":{"parts":{"a":{"shape":"circle","center":[0.02,0.01],"radius":0.005}}},
       "maps":{"nominal":"B1.npz","hot":"B2.npz"}}
}}
```

基準に `geometry` がなく、各案の全負荷に[案別点群](#case-points)を含むマップ一式を供給する場合は `{"assemblies":{"A":{"maps":{"nominal":"A1.npz","hot":"A2.npz"}}}}` のように `geometry` を省けます。座標・測度・所属・値はその案に対応するものを用意します。CAD からの再標本や接続状態の推定は行いません。

各案は全負荷に同じ組立を適用します。`cases` にはモデルに入力できる基準組立と各負荷の基準マップが必要です。境界と間隔制限は基準に合わせます。マップを使わない問題では `maps` を省けます。外部場が変更に依存するなら各組立・負荷に対応するマップを渡します。`"fixed_maps":true` は、指定した変数に対して外部場を固定できる場合だけ使います。組立ごとに異なるマップを供給し、さらに指令や運転条件も変える場合、0.2.16からはそれらの変数に対する固定の明示が必要です。例えば駆動に依存する外部磁場は指令ごとに再計算し、対応する組立とマップで計画を分けます。大きな直書きマップも探索出力の `maps/` にまとめ、複数の依頼から同じ NPZ を相対パスで参照します。フォルダごと移し、`requests.json` と同じ場所に参照 JSON を置いてください。大きな参照場は `truth` に NPZ のパスを指定すると、`confirm` が一案ずつ必要な負荷を読み出します。

`pl-field brief work/run/summary.json --question "どの仮定を先に検証するか" -o work/question.json` は、外部送信を行わず、比較に使える情報を抽出します。設計の判断や外部計算の実行権限は利用者に残ります。

## 担当範囲と拡張

開発時は [環境構築と標準コマンド](../docs/surrogate_platform_design.md#quality-phase1)と[最終比較・検証範囲](../docs/surrogate_platform_design.md#quality-phase4)を参照してください。通常の学習や推論に開発ツールや ClearML は不要です。

大きい入力を扱うとき、`blocks.py` は独立フレームの分割、履歴をまたぐ状態と時間差の受け渡し、逆伝播時の再計算を担います。どこで区切れるかは各演算が決めます。履歴の状態、グラフの受信先ごとの和、注意機構の全点の集計を分割境界でリセットしません。

| 処理 | コードと変更する理由 |
|---|---|
| 入力・状態 | `table.py` は行の展開、分割と転移元・教師の参照先を担当。`data.py` は一件の入力と教師を読み、座標・時刻・属性を対応付ける。`geometry.py` と `signals.py` は実体化と特徴化。`data.case_sources` と `input_times` を予測・履歴照合で共有し、端子と波形は `case_data` で結合。`history.py` は解決済みの入力から履歴と参照用の識別子をそれぞれ計算 |
| 表現・復元 | `transforms.py` は訓練統計・基準場と物理単位への復元。`projection.py` は入力マップの射影。`point_inputs.py` は固定点の重複と案別点群の属性・部品内の結合。`model_inputs.py` は候補の列配置、入力と照会座標の組立、探索用の保持列を担当。`models.py` は方式の選択、構築・復元、枝の融合と出力の復号。`grid_networks.py` は畳み込み・Fourier 層・格子上の再標本化と再帰演算。`graph.py` は配置間の局所積分、領域間の伝播、部品別の応答積分。`gnot.py` は配置別の入力と出力点の注意。`transolver.py` は全点で共有する状態と分割計算。`cno.py` は CNO 内の再標本化と畳み込み。`evolution.py` は起点と駆動を配置し、周期更新または[既知の拡散と未知の生成・消滅](models.md#diffusion-reaction)で場を進める。`transport.py` は[非負の輸送と複数反応](models.md#transport-reaction)の物性・流束・反応を担当し、`grid.py` から面電場を得る。両セル方式で訓練時と推論時の区間処理を共有する。`pod.py` は出力基底と係数学習 |
| 学習・再利用 | `losses.py` は点別の罰則と教師損失。`optimization.py` は勾配更新。候補の準備・学習・検証選定・保存は `training.py`。`validation.py` は同じ選定処理を使い、分割と外側の採点を担当。直接解は `rbf.py`、係数の学習と全量再適合は `pod.py`。`inference.py` は検証と推論に共通の予測・物理評価、重みの読込。`results.py` は学習不要の特徴量出力、予測資産の一覧、保存場と参照の対応 |
| 物理と採点 | `grid.py` は点の配置、測度と差分。`equations.py` は微分・方程式と引数ごとの必要点。`physics.py` は式の解釈・適用域・集計。`observables.py` は断面・積算などの算出、`measurement.py` は保存場と外部場の読出し。`metrics.py` は同じ観測から全域と選定域の誤差を別々に集計。`criteria.py` は物理量から設計の合否と順位を決定。`exploration.py` は候補生成と予測の呼出し、`input_evidence.py` は予測器に届く差の記録・圧縮・照合、`design.py` は保存案の再採点・独立確認を担当 |
| 利用入口 | `cli.py` は引数と呼出しだけ。`advisory.py` は集計の読取と任意の相談。相談機能を減らす場合は同ファイルと公開名、`brief`、対応説明と確認だけを外せる |

**拡張の確認範囲**　[本体を改良する場合の方針](../AGENTS.md#基盤を改良するとき)に沿い、追加する機能を選んだときの結果と、選ばないときの既存動作を比較します。変更した判断に関係する行だけを使ってください。

| 変更 | 利用者に届くまでに確認すること |
|---|---|
| 入力・特徴量・前処理 | 予測時にも作れるか。元条件の変更が探索にも反映され、訓練分で適合した変換と列順が復元後も一致するか。 |
| モデル・学習・損失 | 同じ分割・評価条件で既存手法と比較できるか。非既定の設定で学習した資産と既存資産から、意図した物理量が得られるか。 |
| 物理演算・制約 | 既知解や独立計算で対象位置、単位、境界、欠測の扱いが正しいか。学習に使う場合は勾配、検算にも使う場合は保存場での値を確かめる。 |
| 観測・評価・探索 | 同じ参照・測度・評価域で期待値と合うか。集計が局所違反を隠さず、報告だけの追加で選定や採否が変わらないか。 |

**同じ区分への追加**　例として残差畳み込みを追加する場合、`models.py` の `_ARCHITECTURES` で入力準備・格子条件を共有できる区分を選び、`_build_grid` で組み立てます。格子上の新しい演算は `grid_networks.py` に置きます。固有引数があれば `_option_names` と `validate` で扱います。格子入力でも U-Net と Fourier 演算では必要条件が違います。[モデルの追加方法](models.md#保存と変更範囲)を参照し、非既定の幅での復元と物性マップの一括予測を確かめます。学習・探索でモデル名を再判定しません。

**用途が異なる機能の追加**　外部正解を後日受け取る `confirm` は、モデル登録を増やさず実装しました。設計の入力 ID と照合し、負荷が欠けた候補は未確認とします。予測と参照計算の両方で `criteria.assess` を使い、モデルを復元せずに候補を再採点できます。新たな目的を加えるときも、必要な入力と結果の違いから共有範囲を決めます。

**依存を外すとき**　新規の学習受付を終了する方式は説明を外し、保存済みの構築処理と入力形式を残します。既存の変換、重み、入力順で再現できることを先に確かめます。ClearML の導入単位は `integrations/clearml` です。外すときは必要な重みを `export-model`、結果を `export-result` で退避し、ローカルで照合してから配布とキュー運用を終了できます。本体は SDK を参照しません。

**開発時の配布確認**　リポジトリの `fieldkit` で `python -m pip wheel . --no-deps -w dist` を実行します。作成した wheel を別環境に導入し、案件フォルダから上記の利用例を実行します。本体テストは開発環境に `hypothesis>=6.168.5` を導入し、`fieldkit` で `python -m unittest discover -s tests` を実行します。現時点で実装した範囲、確認結果、外部条件は[設計記録の引継ぎ](../docs/surrogate_platform_design.md#delivery)を参照してください。
