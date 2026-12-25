# 保存した場から必要な量を測る

場の計算と、設計者が知りたい数値の定義を分けます。評価する面、時間範囲、製造上限を変えたら、保存済みの場を再利用できます。学習済みの重みや元の教師は使いません。

## 平行平板の例

[最初の予測](README.md)で作った `work/pred` に対して実行します。

```bash
pl-field measure work/pred examples/measure.json -o work/obs
```

`work/obs/summary.json` の `cases.new.potential.values[0]` は、y=2 mm の断面に沿った位置 `position` [m] と電位 `value` [V] です。`mean_Ex` は電位から求めた電場の x 成分の領域平均、`midplane` は x=5 mm 面の平均電位です。電極間距離 10 mm、電位差 4.5 V の理論値はそれぞれ −450 V/m、2.25 V です。`physics.new.ground.max_abs` は接地電極での 0 V からの最大のずれです。出力は予測場を使った値で、微分では小さな電位誤差が拡大することがあります。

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

`fields` は物理量名に対応する配列、または同じキーの NPZ への相対パスです。定常では [y,x]、時系列では `times` [s] と [時刻,y,x] を使います。補助場は各行の `maps` と共通の `units` を使います。有効領域は `masks` に量名から 0/1 マップ名への対応を指定します。結果の `origin` が `external` になります。予測と同じ要求で取得した正解かどうかを確かめる操作は `score`、候補ごとの独立確認は `confirm` です。

## 観測量の設定

[measure.json](examples/measure.json) の `observations` に好きな名前で必要な量を並べます。`field` と `spatial` が必須です。`physics` だけでも使えます。

| 設定 | 何を求めるか |
|---|---|
| `derivative` | `dx`、`dy`、`-dx`、`-dy`。物理座標での差分を断面抽出前に評価。端は片側差分。2点だけの軸では一次近似。界面をまたぐ微分には注意 |
| `mask` | 任意の 0/1 マップ。対象量の有効域で差分を取り、さらに観測域を絞る。無効な隣接点が必要なら微分値は欠測 |
| `section` | 固定軸 `axis` と座標 `at` [m]。非格子点ではその両側の有効点から線形補間。もう一方の軸を `span:[下限,上限]` [m] で制限可能。段差をまたぐ補間の妥当性は別途確認 |
| `spatial` | `profile` は断面上の標本列。`min/max/max_abs` も区間内の標本だけを使う。`mean/rms/cv/integral` は格子点の周囲を隣接点の中点までの領域に分けて重み付けし、指定区間で面積を切る。CV は標準偏差÷平均の絶対値 |
| `interval` と `time` | 秒の閉区間内で `all`（既定）、`final`、`mean`、`min`、`max`、`integral`。断面列は all/final のみ。積分には両端に標本が必要で、台形則を使う。平均は区間内の最初から最後の標本まで。標本間にあるピークは検出しない |

面を横切る量は、面法線と同じ軸の流束密度を指定し、`section.normal` に向き +1 または −1 を指定して `spatial: "integral"` とします。符号を掛ける操作でありベクトル成分の自動選択はありません。x=r、y=z の軸対称なら水平面で環状面積、円筒面で周長×高さを使います。軸上の断面列は取得できますが、面積ゼロの面平均は定義しません。直交2次元では断面積分は奥行き当たりの値です。

例として、円板を通る電荷を求めるには `measure` が `axisymmetric` の場で、軸方向電流密度 `Jz` [A/m2] に以下の設定を使います。

```json
{"observations":{"charge":{"field":"Jz","section":{"axis":"y","at":0.003,"span":[0,0.15],"normal":1},"spatial":"integral","interval":[0,0.002],"time":"integral"}}}
```

単位は `((A/m2)*m2)*s` のように演算順で表示し、約分や換算はしません。設計条件の `unit` にもこの文字列を使います。欠測がある空間平均・積分や、平均がゼロ付近の CV はその時点を未判定とし、他の時点の値を残します。`complete`、`incomplete_times`、`count` と `expected` を確認してください。

部分観測の最大は真の最大の下限（`bound=lower`）、最小は上限（`bound=upper`）です。全時点で最大値かその下限が得られた場合、時間平均・時間積分にも下限が付きます。最小値の上限も同様です。時間方向の最大・最小には、分かる範囲で下限と上限の両方を返します。片側の情報だけでも制約違反が確定すれば違反とします。未確定の値で適合とは判定しません。

保存した予測には、条件、外部マップ、有効域、探索に使った追加マスクが含まれます。生成した物性や波形を後で式の係数や観測マスクに使う場合は、学習設定、または `predict`・`search` の入力の最上位に `"save_inputs":["geom_k","rf.value"]` のように指定します。要求時の指定は学習時の保存対象に追加され、モデルへの入力列は変わりません。未保存の係数や空間自動微分が必要な場合は、元の入力・モデルを使って予測から再実行します。

セル中心の断面では `at` は両端の標本の間に限ります。断面に沿った積分は `x_edges` または `y_edges` の端まで行い、`span` で切ったセルは重なる部分だけを使います。

## 複数の量から求める例

<a name="paired"></a>

濃度 `c` [mol/m3] と断面法線方向の速度 `u` [m/s] が同じ格子と時刻の出力量なら、平面問題の y=0.5 m で奥行き当たりの移流輸送量を次のように求めます。

```json
{"observations":{"flow":{"field":{"product":["c","u"]},"section":{"axis":"y","at":0.5},"spatial":"integral"}}}
```

`product` は2つ以上の対象量を共通の有効域で点ごとに掛けます。例えば等重みの2点で c=(1,3)、u=(3,1) なら積の平均は3、各平均の積は4です。微分は積全体に適用し、断面補間、空間集約、時間集約の順に進みます。共通域内で片方が欠測なら積も欠測。面の一部が有効域外なら、その部分を含む全断面の値とは解釈できません。法線方向の選択や拡散成分の有無は利用者が確認します。

- `measure` はこの定義で値を返します。`score` は同じ `observations` を参照入力の `cases` と並べ、対応した予測と教師の差を `observation_cases`、集計を `observation_errors` に返します。`unit` と `max_abs` は付けません。未突合の `unmatched` と突合後に値が欠けた `incomplete` は分けて確認します。
- [モデル選定](models.md#observation-errors)で使うなら `flow` の中に `"unit":"((mol/m3)*(m/s))*m","max_abs":0.1` を加えます。設計では同じ観測定義と単位に `goal` または `upper`・`lower` の一方を加えます。計算したい量が点ごとの積を超える場合は、前提を確認して外部で計算した場を渡します。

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
print(result["predicted_best"], result["best"], result["missed"])
```

結果には適用した `criteria` と出所 `criteria_source` が残ります。差し替え時（`replacement`）は全案の保存予測と0.2系の設計情報が必要です。省略時は元の基準（`original`）で、届いた案だけでも照合できます。旧保存物の `unverified_original` は元の基準との組合せを照合する記録がないことを表します。`plan.json` は編集しません。参照を見てから基準を選び直した場合、同じ参照での再採点は新しい独立検証にはなりません。
