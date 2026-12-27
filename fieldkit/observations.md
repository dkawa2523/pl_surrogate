# 保存した場から必要な量を測る

場の計算と、設計者が知りたい数値の定義を分けます。評価する面、時間範囲、製造上限を変えたら、保存済みの場を再利用できます。学習済みの重みや元の教師は使いません。

## 平行平板の例

[最初の予測](README.md)で作った `work/pred` に対して実行します。

```bash
pl-field measure work/pred examples/measure.json -o work/obs
```

`work/obs/summary.json` の `cases.new.potential.values[0]` は、y=2 mm の断面に沿った位置 `position` [m] と電位 `value` [V] です。`mean_Ex` は電位から求めた電場の x 成分の領域平均、`midplane` は x=5 mm 面の平均電位です。電極間距離 10 mm、電位差 4.5 V の理論値はそれぞれ −450 V/m、2.25 V です。`physics.new.ground.max_abs` は接地電極での 0 V からの最大のずれです。出力は予測場を使った値で、微分では小さな電位誤差が拡大することがあります。

同じ断面・電場を保存前に知りたいときは、単件予測に `observations` を渡します。結果の `observations` は、保存後に同じ設定で測った `cases.new` と同じ形式です。

```python
import json
from pathlib import Path
from pl_field import Predictor

rules = json.loads(Path("examples/measure.json").read_bytes())["observations"]
case = {"id": "new", "conditions": {"voltage": 4.5}}
p = Predictor("work/run").predict(case, observations=rules)
print(p["observations"]["mean_Ex"])
```

`p["grid"]` は座標 [m] と指定したセル境界、`p["measure"]` は `cartesian` または `axisymmetric` です。`times` は秒で、定常は `[0.0]`、`timed=False` です。`fields` と `units` は量名から値と原単位を引けます。定義域を指定した量では `p["masks"][量名]` が場と同じ [時刻,x]、[時刻,y,x] または [時刻,z,y,x] の真偽配列です。偽の点は数値が返っても使用できません。指定のない量は格子全域が対象です。観測ごとの `mask` や検証の採点域でこの定義域は変わりません。

## 計測や数値計算の場を直接読む

空の `work/external` を作り、次を `fields.json` としてそこへ保存します。格子と単位は [学習入力](README.md) と共通です。これは電位が x に対して完全に線形なデータです。

```json
{
  "grid":{"x":[0,0.005,0.01],"y":[0,0.006]},
  "targets":{"phi":"V"},
  "cases":[{"id":"exact","fields":{"phi":[[0,2.25,4.5],[0,2.25,4.5]]}}]
}
```

```bash
pl-field measure work/external examples/measure.json -o work/check
```

`fields` は物理量名に対応する配列、または同じキーの NPZ への相対パスです。予測起点 `origin_time` を記す場合は `times` が必要で、起点は最初の時刻以下の有限な秒数とします。定常は [x]、[y,x]、[z,y,x] で、時系列は `times` [s] を渡して先頭に時刻軸を加えます。補助場は各行の `maps` に置き、名前を `inputs`、既知の単位を `units` に宣言します。全量の単位を記す場合は `units` だけでも構いません。有効領域は `masks` に量名から 0/1 マップ名への対応を指定します。結果の `origin` が `external` になります。予測と同じ要求で取得した正解かどうかを確かめる操作は `score`、候補ごとの独立確認は `confirm` です。

座標は各軸2点以上の昇順、長さはm、既定の配置は節点です。空間軸順を変更したNPZでは `grid.order` に `"xyz"` などの格納順を指定します。対象と参照するマップで同じ空間軸順を使い、時間軸は含めません。時系列の元の秒列は結果の `times` にケースID別に残ります。形状だけで軸順を推定しません。`grid.unit` と `section.unit` は指定する場合 `"m"`、`grid.placement` は `"node"` または各軸の等間隔のセル境界（`x_edges` など）を指定した `"cell_center"` です。直交格子は1D・2D・3D、軸対称は半径 x が非負の2Dです。外部場の `physics` では実際にある軸と標本を使います。セル中心値だけでは境界値を検証できません。初期条件には起点の場が必要です。

<a name="sections"></a>

## 3Dの温度場から斜面と線を取り出す

`fieldkit` から新しい出力先を指定して実行します。例は体積の温度と観測設定を作成し、同じ場から勾配を求めます。外部ファイルを測るだけなら2行目から実行できます。

```bash
python examples/sections.py work/cube
pl-field measure work/cube work/cube/measure.json -o work/cuts
```

`work/cuts/summary.json` の `cases.cube` を開きます。1 mの立方体で温度は $T=300+2x+3y+5z$ K です。次の指定は $x=u, y=v, z=(1+u+2v)/4$ の面を粗い3×2点で測る例です。配布例は同じ面を6×10点で測ります。

```json
{
  "field": "T", "spatial": "profile",
  "section": {
    "origin": [0, 0, 0.25],
    "basis": [[1, 0, 0.25], [0, 1, 0.5]],
    "u": [0, 1], "v": [0, 0.5, 1]
  }
}
```

- `origin` は世界座標の原点 [m]、`basis` は u, v の順の無次元方向ベクトルです。位置は原点に各ベクトルと局所座標 [m] の積を加えたものです。線は `v` を省き、基底を1本にします。元の節点格子の次元に合わせて各ベクトルを1〜3成分にします。別の標本間隔で測る場合など、1D上の線や2D上の面も指定できます。
- `plane_profile.position` は各点の世界座標 [x,y,z] [m]、`values[0].value` は同じ並びの温度 [K] です。配列順は [v,u]、線は [u] です。`plane_mean` は305.625 K、`plane_integral` は約350.1374 K·m²、`measure_total` は約1.145644 m²です。v=0.5の線は体積から直接測り、温度は $304+3.25u$ K、長さは約1.030776 mです。
- 実座標上で多重線形補間します。面は局所座標の台形重みに基底が張る面積の倍率を掛けます。線の集約は下記の連続線分が既定です。格子外の位置を指定すると停止します。必要な節点が欠測・定義域外なら該当点は `null`、`complete` は偽になり、完全な平均や積分は返しません。明示した `mask` は補間に必要な全節点が真の位置を選びます。
- `dx`、`dy`、`dz` は元の場で微分してから切ります。`du`、`dv` は断面抽出後、対応する座標線に沿って実距離で微分します。符号反転には各指定に `-` を付けます。この例の `dx` は2 K/m、`du` は $13/\sqrt{17}$ K/mです。面しかない場合は体積の法線微分を計算できません。
- `normal` は既に法線成分になっている流束密度の向きを指定する符号です。面ごとの総量に面積をもう一度掛けないでください。セル平均や面総量の移送、ベクトルの自動投影、曲面・移動格子は対象外です。

## 点列と時刻を指定する

例えば、0.1秒と0.9秒に保存した3D温度場を2点で測り、0.25秒と0.75秒の各時刻で重み付き平均を求めます。上の温度場に毎秒4 Kの上昇を加えた場合、結果は305.25 Kと307.25 Kです。

```json
{"observations":{"sensors":{
  "field":"T", "spatial":"mean",
  "points":[[0,0.5,1],[0.25,1,0]], "weights":[1,3], "times":[0.25,0.75]
}}}
```

- `points` は節点格子上で照会する位置 [m] の列です。1Dは `[[x],...]`、2Dは `[[x,y],...]`、3Dは `[[x,y,z],...]` の順で、`section` とは併用しません。`spatial:"profile"` なら指定順に `position` と各時刻の `value` を返します。
- `weights` は各点に1個ずつの正の有限な相対重みです。省略時は点列を集約できません。指定時は平均・RMS・標準偏差・CV・極値に使えます。極値は対象点の値をそのまま比較します。点列の重みは線長・面積や接続を保証しないため、空間積分や保存則の検証には使えません。
- `times` は時系列の場で測りたい時刻 [s] を昇順で指定します。格子・断面・点列で共通です。公開出力の最初から最後までの範囲に限り、空間演算後の原単位の値を時刻間で線形補間してから集約します。出力時刻に一致すればその標本だけを使います。補間区間の両端で観測位置の選択が変わる場合は停止します。省略時は出力の全時刻を使います。`time` はこの列の集約方法、`interval` はこの列から選ぶ範囲です。初期条件の計算だけに使った起点には遡れません。
- 学習の `teachers` では、単一の場の名前 `field`、`spatial:"profile"` と `points` または `section`（`origin` と `basis` を使う形式）を指定します。`times` は省略可能です。`truth` の形状は [観測時刻,点]、[観測時刻,u] または [観測時刻,v,u] です。未測定は JSON の `null` または NPZ の NaN で残します。点列の誤差は `weights` を省くと等点、断面は線長・面積で重み付けし、時刻方向には観測時刻での台形重みを使います。学習時の `loss_measure:"points"` は空間方向だけを等点に変更します。観測した線や面だけで体積全体や法線微分を検証することはできません。

### 誤差と被覆率を読む

検証・保留・後日照合の `metrics` は、量ごとに対象ケース総数 `total_cases`、その量の教師を指定し採点域がある `requested_cases`、うち全欠測の `missing_cases`、比較できた `cases` を示します。参照キーを省いた量はそのケースで未要求です。キーを指定して全点 `null` にすると全欠測です。必須の観測教師や選定用マスク内に有効値がない場合など、評価条件を満たさない入力は引き続き停止します。

`count` と `expected` は有効点数と要求点数です。密な場では物理定義域内、`selection_metrics` の指定量ではさらに採点域内、観測教師では指定位置・時刻が対象です。`coverage` は空間・時間の重みで求めた被覆率を要求ケース間で等重み平均します。例えば2件中1件だけ全点が欠ければ被覆率は50%です。RMSE は比較できた1件から求めます。比較できたケースがない量の誤差や、要求点のない量の被覆率は集計で `null` です。

### テンソルから観測量を計算する

`observe_tensor({"T": T}, rule, grid=grid, targets={"T":"K"})` は原単位の浮動小数点テンソルを受け取り、観測後のテンソルを返します。先頭は時間で、定常・時間集約後は長さ1です。時系列には `times` [s]、定義域と選択には `masks`、`maps` を渡します。ここで直接渡すマスクは 0/1 の配列だけで使えます。軸と観測位置は固定です。モデルのパラメータや場に対する勾配は [例](examples/sections.py) のように損失まで保持します。欠測・片側限界だけの結果や、時刻で位置が変わるプロファイルは学習に渡せません。各時刻の位置と欠測の確認には `measure` を使ってください。

## 観測量の設定

[measure.json](examples/measure.json) の `observations` に好きな名前で必要な量を並べます。`field` と `spatial` が必須です。`unit` を指定すると、導いた結果の単位と一致するか確認します。`physics` だけでも使えます。

| 設定 | 何を求めるか |
|---|---|
| `derivative` | `dx`、`dy`、`dz` は元の軸、`du`、`dv` は断面上の距離に対する微分。`-` で符号反転。連続線分の `du` はセル内の補間関数を微分。それ以外は標本で差分を取り、端は片側、2点だけの軸では一次近似。界面をまたぐ微分には注意 |
| `mask` | 対象量と同じ格子の 0/1 マップ。学習入力や外部場のマップでは `units` に `"1"` を宣言。対象量の有効域で差分を取り、さらに観測域を絞る。無効な隣接点が必要なら微分値は欠測 |
| `section` | 上記の原点と基底による指定、または2Dの固定軸 `axis` と座標 `at` [m]。非格子点ではその両側の有効点から線形補間。もう一方の軸を `span:[下限,上限]` [m] で制限可能。段差をまたぐ補間の妥当性は別途確認 |
| `spatial` | `profile` は点列・断面または1D場の標本列。`min/max/max_abs` も区間内の標本だけを使う。`mean/rms/std/cv/integral` は測度で重み付けする。`std` は元の量と同じ単位の母標準偏差、`cv` は標準偏差÷平均の絶対値で無次元。符号が変わり平均がゼロになり得る量には `std` を使う |
| `interval` と `time` | 秒の閉区間内で `all`（既定）、`final`、`mean`、`min`、`max`、`integral`。`profile` は all/final のみ。積分には両端に標本が必要で、台形則を使う。平均は区間内の最初から最後の標本まで。標本間にあるピークは検出しない |

**直交節点格子の線分の集約**では、`section.quadrature` の既定は `"continuous"` です。`span` の両端（省略時は全幅）または `u` の最初と最後で決まる同じ線分なら、途中の指定点数によらず同じ値です。元格子の境目で区切り、各区間の補間関数を4点ガウス積分します。`count` と `expected` は積分点数です。例えば $T=1+2x$ K なら、下の2指定の平均はどちらも1.3 K、積分は0.13 K·mです。

```json
{"observations":{
  "axis":{"field":"T","spatial":"mean","section":{"axis":"y","at":0.5,"span":[0.1,0.2]}},
  "line":{"field":"T","spatial":"mean","section":{"origin":[0,0.5],"basis":[[1,0]],"u":[0.1,0.2]}}
}}
```

従来の離散標本で比較するときは同じ `section` に `"quadrature":"sampled"` を加えます。`axis` は標本間の中点で分けた領域を `span` で切り、`u` は指定標本の台形重みを使うため、短い区間では結果が異なり、標本間の欠測は検出しません。保存済みの旧探索計画とモデル選定条件を再利用するときは当時の標本則を使います。新たに渡す条件には既定の連続線分を使います。プロファイル、極値、平面、軸対称、セル中心にはこの設定を付けません。

面を横切る量は、面法線と同じ軸の流束密度を指定し、`section.normal` に向き +1 または −1 を指定して `spatial: "integral"` とします。符号を掛ける操作でありベクトル成分の自動選択はありません。x=r、y=z の軸対称なら水平面で環状面積、円筒面で周長×高さを使います。軸上の断面列は取得できますが、面積ゼロの面平均は定義しません。直交2次元では断面積分は奥行き当たりの値です。

例として、円板を通る電荷を求めるには `measure` が `axisymmetric` の場で、軸方向電流密度 `Jz` [A/m2] に以下の設定を使います。

```json
{"observations":{"charge":{"field":"Jz","section":{"axis":"y","at":0.003,"span":[0,0.15],"normal":1},"spatial":"integral","interval":[0,0.002],"time":"integral"}}}
```

観測・観測教師・選定・設計で使う単位は `targets` と演算から求めます。例えば、`"targets":{"T":"K"}` なら `{"field":"T","spatial":"max","upper":350}` は 350 K の上限です。`unit` は照合したいときだけ書きます。積や積分は `((A/m2)*m2)*s` のように演算順で表し、約分や換算はしません。

`"targets":["T"]` のように元単位を省いた場合、平均・微分・積分やこの場を含む積の単位は `null` です。観測側の `unit` で後付けできません。同じ尺度で用意した数値の誤差や設計案の順位（`goal:"min"`・`"max"`）は比較できます。設計上限・下限・目標値（`goal:"target"`）には観測結果の単位が必要です。無次元量は `"1"` と明示します。変動係数 `cv` は比から `"1"` と決まりますが、温度のように原点の取り方で値が変わる場合は基準の妥当性を確認してください。

欠測がある空間平均・積分や、平均がゼロ付近の CV はその時点を未判定とし、他の時点の値を残します。`complete`、`incomplete_times`、`count` と `expected` を確認してください。

場や断面の平均・積分にマスクや欠測がある場合、`measure_total` は選択前の長さ・面積・体積、`measure_unit` はその単位です。`time` を `all` または `final` にすると、各時刻で選んだ領域の `selected_measure`、欠測時は `partial` の `covered_measure` で実際に値がある範囲を確認できます。有効点があれば確認用の `partial_integral` が残ります。この部分積は `values`、時間集約、採否には使いません。

連続線分の途中が物理定義域外なら `complete` は偽です。有効域だけを積分するときは、例えば `masks.T` が `"inside"` なら観測にも `"mask":"inside"` を指定します。

部分観測の最大は真の最大の下限（`bound=lower`）、最小は上限（`bound=upper`）です。全時点で最大値かその下限が得られた場合、時間平均・時間積分にも下限が付きます。最小値の上限も同様です。時間方向の最大・最小には、分かる範囲で下限と上限の両方を返します。片側の情報だけでも制約違反が確定すれば違反とします。未確定の値で適合とは判定しません。

保存した予測には、条件、外部マップ、有効域、探索に使った追加マスクが含まれます。生成した物性や波形を後で式の係数や観測マスクに使う場合は、学習設定、または `predict`・`search` の入力の最上位に `"save_inputs":["geom_k","rf.value"]` のように指定します。要求時の指定は学習時の保存対象に追加され、モデルへの入力列は変わりません。未保存の係数や空間自動微分が必要な場合は、元の入力・モデルを使って予測から再実行します。

セル中心の断面では `at` は両端の標本の間に限ります。断面に沿った積分は `x_edges` または `y_edges` の端まで行い、`span` で切ったセルは重なる部分だけを使います。

## 複数の量から求める例

<a name="paired"></a>

濃度 `c` [mol/m3] と断面法線方向の速度 `u` [m/s] が同じ格子と時刻の出力量なら、平面問題の y=0.5 m で奥行き当たりの移流輸送量を次のように求めます。

```json
{"observations":{"flow":{"field":{"product":["c","u"]},"section":{"axis":"y","at":0.5},"spatial":"integral"}}}
```

`product` は2つ以上の対象量を共通の有効域で点ごとに掛けます。例えば等重みの2点で c=(1,3)、u=(3,1) なら積の平均は3、各平均の積は4です。微分は積全体に適用し、断面・点列の補間、指定時刻への補間、空間集約、時間集約の順に進みます。共通域内で片方が欠測なら積も欠測。面の一部が有効域外なら、その部分を含む全断面の値とは解釈できません。法線方向の選択や拡散成分の有無は利用者が確認します。

- `measure` はこの定義で値を返します。`score` は同じ `observations` を参照入力の `cases` と並べ、対応した予測と教師の差を `observation_cases`、集計を `observation_errors` に返します。`max_abs` は付けません。未突合の `unmatched` と突合後に値が欠けた `incomplete` は分けて確認します。
- [モデル選定](models.md#observation-errors)で使うなら `flow` の中に `"max_abs":0.1` を加えます。設計では同じ観測定義に `goal` または `upper`・`lower` の一方を加えます。計算したい量が点ごとの積を超える場合は、前提を確認して外部で計算した場を渡します。

旧 ICP の Bohm 粒子束では、まず同じ格子・ケース・時刻のイオン密度 ni [m⁻³] と電子温度 Te [eV] から点ごとに `J = ni * sqrt(1.602176634e-19 * Te / (39.948 * 1.66053906660e-27))` [m⁻² s⁻¹] を計算します。密度判定用に `n = (ne + ni) / 2` [m⁻³] も作り、外部場として `measure` で領域平均を確認できます。欠測、負の密度・温度や平均束ゼロを切り上げて採否を決めないでください。

この用途の評価では元の 0.5 mm 格子でウェハ上の10層（中心 z=20.25〜24.75 mm）を先に平均し、半径0〜200 mmを幅1 mmの200環に分けます。各環の束と全体平均は面積 π(r外²−r内²) で重み付けし、各環の束を全体平均で割った値と1との差の絶対値の最大を求めます。平均密度の条件は 10¹⁷ m⁻³ 以上です。この環ごとの処理と採否は個別計算です。単一場の最大や変動係数からは求められません。

<a name="recheck"></a>

## 同じ案を違う基準で採点する

[熱回路](examples/thermal.md)の探索後、上限だけを 306 K に厳しくする例です。

```bash
pl-field measure work/heat/design examples/reassess.json -o work/heat/stricter
```

`summary.json` の `design` が新しい集計です。[reassess.json](examples/reassess.json) の `criteria` には新しい目的と制約の**全項**を書きます。省いた制約は再採点から外れます。元の候補、未識別、外挿許可を保ち、場を再推論しません。

熱回路で別途計算した `truths.json` がある場合、同じ `criteria` を参照入力に加えると、`confirm` で保存予測と参照の両方に新しい条件を適用できます。`fieldkit` から以下を実行します。

```python
import json
from pathlib import Path
from pl_field import confirm

root = Path("work/heat")
labels = root / "data/truths.json"
request = json.loads(labels.read_bytes())
request["criteria"] = json.loads(Path("examples/reassess.json").read_bytes())["criteria"]
path = labels.with_name("recheck.json")
path.write_text(json.dumps(request), encoding="utf-8")
result = confirm(root / "design", path, root / "verify306")
comparison = result["independent_comparison"]
print(result["predicted_best"], comparison["best"], comparison["missed"])
```

結果には適用した `criteria` と出所 `criteria_source` が残ります。差し替え時（`replacement`）は全案の保存予測と0.2系の設計情報が必要です。省略時は元の基準（`original`）で、届いた案だけでも照合できます。旧保存物の `unverified_original` は元の基準との組合せを照合する記録がないことを表します。`plan.json` は編集しません。参照を見てから基準を選び直した場合、同じ参照での再採点は新しい独立検証にはなりません。
