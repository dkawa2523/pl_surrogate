# pl-field　空間分布の予測と設計探索

解析担当が計算・計測データから物理場を学習し、設計担当が未知の部品配置や駆動の応答を予測して、再計算する案を絞るための Python パッケージです。平面または軸対称断面の**固定格子**を使います。各ケースは定常の場、または同じ格子上の時刻列です。運転条件だけ、材料分布だけ、波形だけ、これらの組合せを扱えます。物理項とエージェント連携は任意です。

旧パッケージと別に導入できます。リポジトリの大容量データや旧ラン、外部サービスの認証は例の実行に不要です。旧形式の重みや YAML の直接読込には対応しません。

## 最初の予測

Python 3.10 以上と CPU で動作します。リポジトリの `fieldkit` へ移動し、新しい仮想環境を有効化して実行します。組織で指定の PyTorch 環境があればその環境も使えます。以下は平行平板の電極電圧から電位を求める例です。

```bash
python -m pip install .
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

`python -m pl_field` でも同じ操作ができます。出力先は新規の名前を使います。失敗した出力は再利用せず、理由を解消して別名で再試行してください。`--threads 4` などはサブコマンドの前に置きます。未指定時は CPU 1 スレッドです。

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
p = predictor.predict({"id": "probe", "conditions": {"voltage": 4.5}})
print(p["fields"]["phi"][0], p["units"], p["outside"])
print(p["physics"]["electrode"]["rms"])
```

## 自分のデータへ置換する

| 用途 | 出発点 |
|---|---|
| 運転表とシミュレーション結果の読込 | [CSV・NPZの最小例](table.md) |
| 部品配置・物性・接続を選ぶ | [組立の指定・対応形状・距離の単位](geometry.md) |
| 複数電源、指令・実測、同期とノイズ、短期・長期特徴 | [時刻、窓、一次応答、装置制限](signals.md) |
| 物理の部分制約と検査 | [電位、電荷、粒子収支、評価式と損失](physics.md) |
| 組立・波形の生成から独立な照合まで | [2部品・2電源の実行手順](examples/thermal.md) |
| 特徴や物理損失を候補ごとに比較 | [モデル選択と採用条件](models.md) |
| 予測・外部場の断面、勾配、流束、別条件での再採点 | [観測量を定義する](observations.md) |
| データ・モデルをチームで引き継ぐ | [任意の ClearML 連携](../integrations/clearml/README.md) |
| 選定結果の解釈・再計算の相談 | [任意のエージェント連携](advisory.md) |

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

- `grid.x` と `grid.y` は単調増加する実座標 [m]、各2点以上。`measure` は既定 `cartesian`、回転対称なら `axisymmetric` とし、x を非負の半径、y を軸にする。既定は節点で、隣接点の中間から中間までを積分し、両端を最初と最後の節点で切る。軸対称では環状面積を用いる。FNO と U-NO は各軸に等間隔が必要。
- 等間隔のセル中心なら `"grid":{"x":[0.25,0.75],"y":[0.5,1.5],"x_edges":[0,0.5,1],"y_edges":[0,1,2]}` のように両軸の全セル面 [m] を各軸の点数＋1個指定する。中心のずれと幅の差は各軸のセル幅の 0.0001 まで許容する。面の位置は学習損失・評価・物理積分・断面・描画に共通で、元の標本位置は動かさない。`plot` は対象量の無効域を隠す。
- `units` は `conditions` のスカラー値と `maps` の各キーの単位。上例の `mat_a.npz` は `conductivity`、`a.npz` は `temperature` を持つ各 [2,3] の実数配列。複数量なら `targets` に全キーと単位を宣言。`np.savez("a.npz", temperature=array)` で作成できる。マップと教師は JSON に数値配列を直接記述することも可能。単位の変換と座標の整列はデータ作成者が行う。
- 時刻列は `times` に昇順の秒。T 時点、H 行、W 列の教師は [T,H,W]。1時点だけなら [H,W] でもよい。入力マップ [H,W] は全時点で共有。時変マップには [T,H,W] を渡す。時間指定を省いた定常事例と時間指定のある事例を同じモデルに混在させない。計測履歴は `signals`、初期状態や既知の外乱は条件かマップで渡す。
- `id` は一意な文字列。`split` は `train`、`val`、任意の `test`。同一計算から切った窓・反復計測には同じ `group` を指定する。構造族と波形族をそれぞれ未知とする場合は `"holdout":["structure_family","wave_family"]` とし、各行に両方の族 ID を記す。訓練・検証・試験をまたぐ共有を拒否する。族やグループの実際の独立性は利用者が決める。
- 教師がない点は浮動小数 NPZ の NaN、JSON の null とする。無効な領域を除外するには例として `"masks":{"temperature":"valid"}` とし、`maps.valid` に0/1を入れる。単位は `"1"`。必要なら `features` で入力から除外する。入力には欠損や無限値を許さない。予測・設計時にも参照できるマスクだけを使う。
- `geometry`、`signals`、`conditions`、`maps` は必要なものだけ用意する。`features` を省略すると利用可能な全入力を名前順で採用。指定時は名前の配列順に固定。時間は時刻列があれば別に付加。`"drives":{"P":"rf"}` とすれば端子 P の空間重みに rf の実現値を掛けた `drive_P` を作る。部品からの距離重みが電磁応答をそのまま表す保証はない。
- 入力特徴を単独で見るには `grid`、入力設定、教師・分割列のない `cases` を持つ JSON に `pl-field features input.json -o raw` を使う。`raw/index.json` の `cases[i].available` が全特徴、`cases[i].features` が採用対象、NPZ は正規化前の [T,H,W]。出力する物理量を指定する必要はない。`targets` を省く場合は `masks` と `physical_scales` も省く。
- 新規予測では同じ入力定義の `{"cases":[...]}` だけを用意する。`truth` と分割指定は外す。後日 `score` を行うときは元の行を保持し、対応する `truth` を加える。入力や時刻を変更した同じ ID は拒否する。`evaluate` は学習時の元設定を使い、全分割の入力マップとケース定義が一致することを確認し、保留分だけを復元予測して評価する。選定を見直したら同じ試験の成績を独立確認に使わない。

入力と教師、異なる分割の教師には別々の NPZ を使います。複素数は事前に実部・虚部などへ分けてください。`fit` は保留教師 NPZ を開きません。保留値を JSON に直接書くと設定読込時に読み込まれますが、訓練・変換・選定には渡りません。隔離する場合は `truth` に後から配置するパスを指定してください。新規学習では `evaluate` 時に教師の参照パスも照合します。同一内容の別コピーや同じパスでの中身の差し替えは検出できないため、データ版と分割も保管してください。

比較に使った実測信号のうち、選択した候補の入力・マスク・保存・物理式に不要なものは予測・探索から省けます。後日の照合には予測時に渡した信号と時刻を使います。新規設定では結合重みや静的端子に非ゼロの値を使うとき、[組立の単位](geometry.md) `geometry_units.link`、`geometry_units.drive` をそれぞれ指定します。従来の保存モデルに宣言がないときは学習時の単位を別途確認してください。

## 手法を選ぶ

`models` のキーは利用者が選ぶ実行名です。同じ `kind` で幅や学習率を変えた比較もできます。単独実行なら1件だけを宣言します。

[比較用の設定と各方式の制約](models.md)に実行可能な例があります。運転表には `vector`、小格子には `mlp`、場の低次元化には `pod`、形状や物性の局所応答には `unet`、条件による調整には `film_unet` を試せます。等間隔格子で広域の応答を扱う `fno`・`uno`、点ごとの空間自動微分に対応する `coordinate`、過去の入力から状態を更新する `gru` も選べます。

NN の `width` は隠れ幅（既定24）、`epochs` は全訓練ケースを何巡するか（100）、`lr` は学習率（0.003）、`loss` は `mse`、`mae`、`huber`（既定 `mse`）です。`every` は検証間隔（5 epoch、初回と最終回も確認）、`seed` は設定全体の乱数種（0）です。時間方向には、各時点までの実効入力を学習時と推論時で同じ方法で特徴化します。

**訓練と検証**　変換は訓練ケースだけで決めます。通常の場の教師損失は観測点に空間・時間の重みを与え、量別に計算して平均し、指定した物理損失を加えます。NN は既定で全ケースを等重みとして1巡につき1回更新します。例えば5件を `batch_size: 2` で学習すると1巡で3回更新します。実際の累積回数は候補別の `validation.json` の `history[].updates` で確認できます。[RBFやPODの係数学習、変換と尺度の指定](models.md)は方式ごとに確認してください。

検証では各量についてケース内の物理重み付き MSE をケース間で等重み平均して平方根をとります。その値を訓練尺度または指定尺度で割り、量間で平均した値が `score` です。採用条件を満たす中で小さい値を選びます。`metrics` の RMSE、MAE、最大絶対誤差は原単位です。観測範囲や入力情報の異なる比較は解釈を分けてください。

モデル固有の `features`、`physics_weights`、`loss_scales` と、共通の選定条件 `selection` を分けて設定できます。場全体の誤差に加えてピークや断面輸送量の誤差も選定に使う場合は、[`selection.observations`](models.md#observation-errors) で検証時の許容値を指定します。指定した許容値を満たす候補がなければ `selected` は null です。既定の推論・探索と保留評価は停止します。調査のための予測・探索では `--model` で候補を選べます。`evaluate` は選定した1候補に限ります。出力 `index.json` の `features` が実際に使った入力列で、時刻は時系列の場合に別に付加されます。

`audit` で候補別の `signature.features`、射影対象 `projected`、入力形式 `input_form`、学習方式 `training` を確認できます。学習・検証では条件とマップ、時系列の定義を揃えます。予測では候補が使わない条件・マップ・観測信号を省けます。特徴の生成、駆動、物理式、マスク、観測、`save_inputs` に必要なものは渡してください。指令信号は省略できません。後の照合には予測時に実際に渡した入力を使います。

**予測と選定を照合する**　単件の返却値、予測・探索の索引、その結果の採点・観測・設計確認には、実行名 `model`、検証での選定名 `selected`、規格化を含む `model.json` の SHA-256 `model_digest`、重みの `weight_id` が残ります。実行名と選定名が違う場合や未選定の場合は、探索で `best` が出ても調査用です。旧結果の欠けた項目は不明です。ダイジェストはファイル単位で、他候補の変更や整形でも変わります。全候補を移すときは `fit` の戻り値か `model.json` を読んだ辞書を `pl_field.fit_files(info)` に渡すと、予測に必要な相対パスの一覧を得られます。検証記録の一覧は `validation=True` で取得します。再採点や確認では同じ探索の `index.json`、`summary.json`、計画と配列を一緒に保管してください。

`outside` はモデルに使う各列の原単位の訓練範囲と比較します。丸めの許容幅は端点の絶対値の 1e-10 倍で、ゼロ端点ではゼロです。旧モデルの再推論でもこの判定を使い、保存結果の再観測では元の判定を維持します。訓練中に一定だった列を動かしたときの応答や、範囲内の未知の組合せの精度は保証できません。

[物理式](physics.md)を使う場合は `physics` に複数の項を設定します。予測時は `request.json` で評価式を差し替えられ、`"physics":[]` は評価しない指定です。格子演算は全方式、`method=autograd` は `coordinate` に限ります。入力が条件表でも部品でも複数波形でも、対応する量・領域・係数を指定すれば同じ残差を利用できます。電位の例で座標自動微分を試すには次を実行します。

```bash
pl-field fit work/plate/pinn.json -o work/smooth
pl-field predict work/smooth work/plate/request.json -o work/pinn
pl-field predict work/run work/plate/request.json --model operator -o work/pino
```

`physical_scales` で対象ごとに正の尺度を明示できます。全訓練点で教師を持たない出力は尺度、当該量へ勾配の流れる方程式または境界項が必要で、中心をゼロとします。教師のない訓練軌道では `truth` を省略できます。**選定には全対象をカバーする独立した検証教師が必要です。** 方程式の閉じ方、一意性、単位の整合は物理担当者が確認します。式の残差だけで予測精度を主張できません。

## 設計案を生成する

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

この抜粋に実際の `cases` を加えます。位置や半径、部品ごとの材料と端子、接続、指令の値や切替時刻、運転条件を変更できます。`geometry.parts` の辞書全体を複数用意すると部品数の異なる案も生成できます。候補で有効な材料・端子・特徴名が一致するようにします。指定済みの面対の間隔制限は変えられません。観測チャネルが必要なモデルで未来の入力を設計することはできません。

- リストだけなら直積の全件を列挙します。`budget` を指定するとその回数の乱数試行に変わり、`{"min":0.1,"max":0.2}` の連続一様抽出も使えます。`seed` で固定できます。重複試行はあり得ます。`variables` を省けば固定案の採点です。予算付きでは `"sampling":"sobol"` により準乱数の各成分を連続値またはリストの区間に割り当てられます。2の累乗の予算が適します。どの抽出法も最適性の保証はありません。大きい直積では試行数と結果 NPZ の容量を先に見積もってください。
- `field` と `unit` が対象と一致するか確認します。`spatial` は `min/max/max_abs/mean/rms/cv/integral`。複数場の点ごとの積・断面・微分・時間積分も[観測と同じ定義](observations.md)で指定できます。`cv` は重み付き標準偏差÷絶対平均で単位は `1`。平均がゼロ付近なら未判定。`mask` は入力中の0/1の領域名。`interval:[開始秒,終了秒]` は内部の標本を両端込みで選びます。
- `time` を省くと `all` で全標本を判定。`final`、`min`、`max`、`mean` は指定した時間集約に対する要求です。平均は指定範囲内の最初と最後の標本の間を台形積分した時間平均で、1点ならその値です。設計上限を全標本に課す場合は `spatial=max` と `upper` を指定し、時間平均を使いません。標本間の保証には別の確認が必要です。
- `constraints` は一項ごとに `upper` または `lower` を指定。`margins` が負なら違反です。`worst` に最悪の負荷、時点または期間、値、点の極値なら座標も残します。`objectives` は `goal=min/max/target`。各負荷・対象時点で値、符号反転値、目標との絶対差へ変換し、それぞれ最悪のものを最小化します。複数目的は各項に正の `scale` を設定します。
- 順位を付けられる案を尺度で割った目的値で比較します。全項目で同等以上かつ1項目以上で同点幅を超えて良い案があれば、その案に支配されます。`front` は支配されない案です。`weight` が0の項目もこの比較には含めます。`best` は `front` の中で重み付き和が最小の案で、同点なら列挙順で先の案です。同点許容差は絶対・相対とも 1e-12 です。
- `summary.json` の `feasible` は指定した条件での適合です。`invalid_input` は組立・入力不可、`unassessed` は採点不能、`infeasible` は制約違反、`indistinguishable` は条件変更をモデル入力で識別できない案です。`outside` は範囲外のため標準では順位から除いた案。`allow_outside:true` で探索対象に含めても外挿の記録は残ります。範囲内でも未知の構造・組合せに対する精度保証はありません。適合がなければ `best` は null です。
- `requests.json` が再計算する設計と指令、`index.json` の `realized` が実現波形、`plan.json` が採点条件です。負荷ごとの各行に外部で求めた `truth` を足し、`confirm` で同じ制約と目的を採点します。保存後に基準を変える場合も、[予測と参照を一緒に再採点](observations.md#recheck)できます。未着の負荷がある案は `unconfirmed`、一部だけでも上限超過などが判明した案は `infeasible`。未完の案は順位から除外します。`false_accepts` は誤採択、`missed` は取り逃しです。比較に使えた数は `comparable`、未完の数は `incomplete` です。全体の誤差は届いた有効点のみで計算します。
- `confirm` の上記の集計は、探索で `feasible` または `infeasible` と判定した案が対象です。`physical_comparison` は、範囲外や識別不能で順位から外した案も含め、予測と参照の両方で物理的な適否がわかる案を同じ3項目で集計します。各案の `predicted_status` が探索時の扱い、`predicted_feasibility` が予測場の制約判定です。未確認の適合を推定せず、部分確認で確定した違反は比較に含めます。
- `loads` は負荷別の判定根拠、`feasibility` は物理条件への適合、`identifiable` と `inactive` はモデルに渡る入力で変更が区別できるか、`outside` は学習時の範囲外、`confirmation` は外部で確認できた範囲です。標準化後の単精度変換や縮約で消えた差も識別不能として扱います。入力が異なっても予測が異なる保証はありません。欠測下での `margin_upper_bound` は余裕の上限です。正でも適合とは限りません。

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

各案は全負荷に同じ組立を適用します。`cases` にはモデルに入力できる基準組立と各負荷の基準マップが必要です。境界と間隔制限は基準に合わせます。マップを使わない問題では `maps` を省けます。変更によらず同じ外部場を使える場合だけ、組立ごとの指定を省いて計画に `"fixed_maps":true` を指定します。組立ごとのマップは併せて変える指令や運転条件に依存しない前提です。依存する場合は別の計画として該当する外部場を再計算します。探索出力はマップを相対パスで保持するため、フォルダごと移して `requests.json` と同じ場所に参照 JSON を置けば引き継げます。

`pl-field brief work/run/summary.json --question "どの仮定を先に検証するか" -o work/question.json` は、外部送信を行わず、比較に使える情報を抽出します。設計の判断や外部計算の実行権限は利用者に残ります。

## 担当範囲と拡張

| 処理 | コードと変更する理由 |
|---|---|
| 入力・状態 | `table.py` は行の変換、`data.py` は座標、対象、適合前の入力、教師と分割を担当。`geometry.py` と `signals.py` は実体化と特徴化。`data.case_data` でのみ端子と波形を結合 |
| 表現・復元 | `transforms.py` は訓練統計・基準場と物理単位への復元。`projection.py` は入力マップの射影。`models.py` は予測器の構築と入出力。`pod.py` は出力基底と係数学習 |
| 学習・再利用 | `losses.py` は点別の罰則と教師損失。`training.py` は更新・検証選定・保存。`inference.py` は検証と推論に共通の予測・物理評価、重みの読込、正解との対応 |
| 物理と採点 | `grid.py` は測度と差分。`equations.py` は微分・方程式と引数ごとの必要点。`physics.py` は式の解釈・適用域・集計。`observables.py` は断面・積算などの算出、`measurement.py` は保存場と外部場の読出し。`metrics.py` は対応する教師との誤差。`criteria.py` は物理量から設計の合否と順位を決定。`design.py` は候補生成、保存予測の呼出し、独立確認を担当 |
| 利用入口 | `cli.py` は引数と呼出しだけ。`advisory.py` は集計の読取と任意の相談。相談機能を減らす場合は同ファイルと公開名、`brief`、対応説明と確認だけを外せる |

**同じ区分への追加**　U-Net と FNO は同じ格子入力・出力を使用します。例えば残差畳み込みを追加する場合は `models.py` の計算、`MODELS`、`build`、固有引数があれば `validate` を変更します。共通の入出力なら学習・探索に名前分岐を足しません。非既定の幅で保存復元し、物性マップだけの一括予測と比較を通します。座標勾配や訓練専用の基底を必要とする方式は固有処理も伴います。

**用途が異なる機能の追加**　外部正解を後日受け取る `confirm` は、モデル登録を増やさず実装しました。設計の入力 ID と照合し、負荷が欠けた候補は未確認とします。予測と参照計算の両方で `criteria.assess` を使い、モデルを復元せずに候補を再採点できます。新たな目的を加えるときも、必要な入力と結果の違いから共有範囲を決めます。

**依存を外すとき**　ClearML の導入単位は `integrations/clearml` です。外すときは必要な重みを `export-model`、結果を `export-result` で退避し、ローカルで照合してから配布とキュー運用を終了できます。本体は SDK を参照しません。

配布の確認は `python -m pip wheel . --no-deps -w dist` で作った wheel を別環境へ入れ、`python -m unittest discover -s tests` と上記の利用例を実行します。現時点で実装した範囲、確認結果、外部条件は[設計記録の引継ぎ](../docs/surrogate_platform_design.md#delivery)を参照してください。
