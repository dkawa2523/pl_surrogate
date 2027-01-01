# 2 部品・2 電源の設計を、独立の熱回路計算で確かめる

**設計課題**　部品 a の熱容量、接触状態、2 系統の加熱電力を変えます。冷却条件が 2 通りあっても同じ設計と電力指令を使い、2 秒後の空間平均温度を 305 K に近づけます。どちらの条件でも加熱中にいずれかの部品が 306.5 K を超えた案は除きます。閾値は例題用です。

両方の熱例で、独立計算側が参照ファイルに `"targets":{"T":"K"}` を出力します。`confirm` では `units_checked` で提出した量の単位、`confirmation_counts` で全負荷の独立確認の有無を別々に確認します。

## 一連の操作

[案件フォルダに利用例をコピー](../README.md#最初の予測)し、その案件フォルダで実行します。既存の結果を残すため、出力先には新しい名前を使います。

```bash
python examples/thermal.py work/heat/data
pl-field audit work/heat/data/train.json
pl-field fit work/heat/data/train.json -o work/heat/run
pl-field evaluate work/heat/run work/heat/data/train.json -o work/heat/test
pl-field predict work/heat/run work/heat/data/request.json -o work/heat/pred
pl-field plot work/heat/pred --field T --case nominal --frame 4 -o work/heat/nominal.png
pl-field search work/heat/run work/heat/data/search.json -o work/heat/design
python examples/thermal.py work/heat/data --confirm work/heat/design --screen
pl-field confirm work/heat/design work/heat/data/screen.json -o work/heat/screened
python examples/thermal.py work/heat/data --confirm work/heat/design
pl-field confirm work/heat/design work/heat/data/truths.json -o work/heat/verify
```

| ファイル | 何を確認するか |
|---|---|
| `data/train.json` | 1 ケースは 2 秒の軌道です。材料・接触・冷却の 8 通りに同じ電力対を与え、電力対を `group` として訓練 6 組、検証 1 組、保留 1 組に分けます。各 48、8、8 軌道です |
| `run/summary.json` | `selected` と、初期温度・終端平均・各時刻の最高温度の誤差条件を確認します。未達で `selected` が `null` なら、探索へ進む前に `unmet` を確認します |
| `screened/summary.json` | `--screen` で選んだ最大 4 案について両負荷を独立計算します。残りは未確認です。次に全案の結果と比較します |
| `test/index.json` | 保留した 8 軌道の温度誤差を K で読みます。材料と接触は学習側にも登場します。ここで測るのは既知の構成で新しい加熱振幅を与えたときの精度です |
| `pred/index.json` と `nominal.png` | 予測温度は各ケースで 9 時点 × 2 行 × 4 列の `T` です。図は 1.0 秒の場です。後述の解析値と左・右の温度を比較できます |
| `design/summary.json` と `design/requests.json` | 候補の変更箇所、最悪の条件、目的値と上限に対する余裕、候補別の再計算入力を取り出せます。余裕が負なら超過です。両負荷のケース ID は同じ候補 ID から始まります |
| `data/truths.json` と `verify/summary.json` | 熱回路で再計算した各負荷の出所を `provenance` で確認します。`predicted_best` と `independent_comparison.best` を比較し、同じ `independent_comparison` 内の比較可能件数 `comparable`、誤採択 `false_accepts` と取り逃し `missed` を読みます。 |

## 組立と物理の対応

1 m 四方を縦 2 行、横 4 列に分け、`grid.x`、`grid.y` にセル中心、`grid.x_edges`、`grid.y_edges` に両端を含むセル境界を指定します。各セルの面積は 0.125 m² で、空間平均は 8 点の算術平均です。境界を省くと最初と最後の中心を端とする節点格子になり、積分範囲や学習時の重みが変わります。

左半分に部品 a、右半分に部品 b を置き、各部品の温度は内部で一様とします。材料 `light` と `heavy` は同じ体積の部品で熱容量 $C$ が 1、2 J/K の仮想材料です。b は `heavy` に固定し、a を交換します。接触部の熱コンダクタンス $g$ は `geometry.links[0].weight` で 0 または 1 W/K を選びます。両部品が幾何的に接していても $g=0$ のときは熱的に絶縁されています。冷却は両部品に共通の $h=1$ または $1.3$ W/K、初期温度と外気温は 300 K です。

電源 `rf` は端子 P に接続した a を区間 $[0,1)$ 秒で、`bias` は端子 Q に接続した b を $[1,2)$ 秒で加熱します。電力の単位は W です。両系統は 2 秒で 0 W に戻ります。端子の割当は固定です。配線自体を変える場合は[ヒーター例](#heaters)のように端子の空間情報も入力します。

**履歴と空間分布**　温度は電力の切替時に連続です。各電源の履歴を、加熱前 0 W から始まる時定数 0.5 秒と 2 秒の[緩和特徴](../signals.md)で表し、冷却係数・熱容量・接触と組み合わせます。これらの時定数は入力を表すための値です。装置の応答遅れや参照計算の熱定数は変更しません。空間基底は訓練場だけを使い、面積と時間幅で重み付けした [POD](../models.md) で求めます。部品内の一様性を予測後の平均操作で強制する処理はありません。

**検証での選定**　教師損失に初期温度 `T−300` の Huber 損失を加えます。検証では初期残差 0.1 K、終端の空間平均誤差 0.15 K、各時刻の空間最大値の誤差 0.25 K をそれぞれ絶対値の上限とし、全条件を満たす時点から場の RMSE で選びます。これらは例題用の許容値です。検証は 1 組の電力対に限られ、未知の構成・任意波形の精度や設計の適合を保証しません。

例の教師と候補の再計算には次の熱収支を使います。部品 $i$ に対して $j$ はもう一方の部品です。

$$
C_i\dot{T}_i=P_i-h(T_i-300)-g(T_i-T_j)
$$

`thermal.py` は各区間で定係数の連立系を行列指数で解きます。予測器の重み、特徴量、予測温度は参照解の計算に使いません。標本間の極大を見落とさないよう、2 つの指数関数の和で表される温度の時間微分について、区間内部の符号反転も調べます。生成時にコンソールへ表示する `continuous peak` はこの連続時間のピークです。`confirm` は出力した 0.25 秒刻みの温度だけで再判定します。別の課題で標本間の上限まで保証するには、独立の確認が必要です。

**手計算できる照合点**　`nominal` は $g=0$、$h=1$、$C_a=1$ で、$P_a$ は 1 秒直前まで 10 W、1 秒ちょうどに 0 W へ切り替わります。温度は連続です。したがって左側は $300+10(1-e^{-1})\approx306.3212$ K、右側は 300 K です。これらは参照値です。学習結果との一致度は別途測ります。

## 探索の読み方

材料 2 種 × 接触 2 種 × `rf` 振幅 3 通り × `bias` 振幅 3 通りの 36 案を列挙します。2 負荷で計 72 軌道です。目的値は両負荷のうち悪い方の終端平均と 305 K との絶対差です。上限は時刻ごと・負荷ごとに判定します。

手計算との照合に使う `request.json` は両負荷とも 10 W・10 W です。探索用 `search.json` では同じ軽量材・絶縁の構成で 10 W・8 W を基準にします。この案も 36 案に含め、全件確認後の `verify/summary.json` の各案の `loads` で基準からの参照差 `delta`、予測差 `predicted_delta`、予測差から参照差を引いた `delta_error` を負荷別に読めます。基準案が独立確認に含まれないと、参照差は確定しません。接触だけの効果を知るには、材料・両電力・冷却をそろえ、接触だけが違う 2 案の値を引きます。

同梱条件の参照計算では 32 案が適合します。a が `heavy` で 14 W、16 W とした 2 案の最悪偏差はともに約 0.715206 K です。熱容量が等しい場合、収支の和から内部伝熱が消えるため平均温度は $g$ に依存しません。一方、上限に対する最小余裕は $g=0$ で約 0.204491 K、$g=1$ では約 0.014501 K です。丸め誤差ほどの順位差に注意し、局所ピークと余裕も比べてください。これらはプラズマ装置の予測精度や採用条件を示す数値ではありません。

この小さな回路は全案を直接計算できます。確認回数を制限する場合は、下の[ヒーター例](#heaters)と共通の `--screen` を使います。予測で適合した上位2案を残すため、順位が逆転した場合や目的値がほぼ同じ場合も制約の余裕を比べられます。小さな変更の向きや余裕の符号は予測誤差で逆転し得るため、必ず両負荷の参照値を確認します。選んだ負荷の依頼が欠落・重複していると計算前に停止します。部分確認では基準案が未確認なら基準差は出ません。全体の取り逃し率や真の最良値の確認には全件の参照が必要です。

<a name="paired"></a>

### 変更の効果と制約余裕を検証する

探索で個別に動かす量を訓練でも別々に変えます。例えば接触を変えるたびに必ず材料も変えると、未知の組合せでどちらの効果か切り分けられません。基準と一要因だけ変えた案を同じ負荷で比べ、組合せの効果はその後に確認します。同じ設計の負荷違いは同じ `group` に置き、選定に使う変更対と最終確認の変更対を分けます。

以下は上の全件確認後、接触だけを変えたときのピーク温度を負荷ごとに読む例です。単位は K です。

```python
import json
from pathlib import Path

root = Path("work/heat")
design = json.loads((root / "design/summary.json").read_bytes())["candidates"]
verified = json.loads((root / "verify/summary.json").read_bytes())
base = next(d["changes"] for d in design if not d["physical_input_changed"])
change = {**base, "geometry.links.0.weight": 1}
trial = next(d for d in design if d["changes"] == change)
ref = next(d for d in verified["candidates"] if d["id"] == trial["id"])
for case, values in ref["loads"].items():
    peak = values["constraints.0"]
    if "delta_error" in peak:
        print(case, peak["predicted_delta"], peak["delta"], peak["delta_error"],
              trial["loads"][case]["constraints.0"]["margin"], peak["margin"])
```

出力順は予測差、独立参照差、差の誤差、予測余裕、参照余裕です。差の向きに加えて余裕の符号を確認します。効果がゼロに近いときは原単位の絶対誤差を使います。比較するモデル間で保留条件・負荷・確認予算を揃え、`independent_comparison` の誤採択・見逃しと、予測首位の独立確認結果を別々に読みます。未確認を適合と数えません。

制約に近い案では、参照余裕の絶対値が事前に定めた範囲内にある案を集め、余裕の誤差と違反件数を併記します。同じ件数を独立確認して、全負荷で適合した案の数とその中の最良値を比較します。全案の参照がない場合、真の最良案との差は求められません。

## 自分の計算に置き換える

`train.json` で自分の格子、物理量と単位、[部品・物性・接続](../geometry.md)、入力波形、時刻、対応する教師を用意し、候補の自由度と制約を `search.json` で選びます。未知構造を評価する場合は構造族を分け、同一軌道由来のデータを別の集合に割り振らないようにします。教師の変更後は初期温度 300 K の式も適用可否を確認してください。

自分の計算では、候補一覧の `requests.json` を外部ソルバーに渡します。各ケースの入力値と ID を維持し、対応する `truth` を追加して `confirm` に渡します。`thermal.py --confirm` はこの例の 2 部品と時刻・指令規則に限り参照温度を生成します。別の構造や波形へ同じ式を誤用しないよう、それ以外の入力は拒否します。両例の `--confirm` は同じフォルダにある `_heat_reference.py` を使い、格子、単位、端子と指令の対応、出力時刻、実現波形を確認します。区間一定の指令と実現波形が一致しない場合や、一次遅れ・線形補間がある場合は参照を作りません。実現波形に対応したソルバーで計算してください。

独立確認には、`cases` と並べて `provenance` に各ケース ID ごとの計算版または実験番号 `source`、予測由来かを示す `derived_from_prediction`、学習・調整に使ったかを示す `used_for_training_or_tuning` を記録します。配布例の両フラグは `false` です。自分の計算では実際の履歴を記入してください。予測ファイルをそのまま `truth` に指定して誤差が 0 K になっても、独立確認には入りません。

照合した負荷の件数は `matched_cases`、そのうち独立な負荷の件数は `independent_cases` です。`metrics` は照合全件、`independent_metrics` は独立な負荷だけの誤差です。この例の両件数は 72 です。独立な負荷が一部でもその誤差は集計できます。案として独立に採択できるかは `independent_comparison.best` と各案の `confirmation` で確認します。

最上位の `best` や `comparable` は由来不明の旧データも含む再採点結果です。全負荷を独立に確認できた案は `confirmation=complete`、全負荷を採点できても独立性を確認できない案は `unverified` です。参照の欠落や計算不能があると `partial`、全負荷未着なら `none` です。1 負荷で独立に上限超過が確定すれば、他の負荷が未着でも `independent_feasibility=infeasible` になります。未着の負荷を残して適合とは判定しません。

<a name="heaters"></a>

## 3Dヒーターの配置と配線を変えて、確認すべき案を選ぶ

[heaters.py](heaters.py) では、2個の直方体の下にある z=0 m の板の温度を直接予測します。左の高さ、表面の変換効率、左右の端子接続、各1秒の加熱順を変更します。冷却係数が2通りあっても、2秒後の面平均を302 Kに近づけ、1秒と2秒のどの標本も307 Kを超えないことが目標です。物理量と上限はこの合成例の設定です。

案件フォルダで次を実行します。保留の精度と見逃しを評価するため、分割、目的、上限、比較するモデルを生成時に決めます。

~~~bash
python examples/heaters.py work/lamps --unknown both
pl-field audit work/lamps/train.json
pl-field fit work/lamps/train.json -o work/lamps/run
pl-field evaluate work/lamps/run work/lamps/train.json -o work/lamps/held
pl-field predict work/lamps/run work/lamps/request.json -o work/lamps/pred
pl-field search work/lamps/run work/lamps/search.json -o work/lamps/design
python examples/heaters.py work/lamps --confirm work/lamps/design --screen
pl-field confirm work/lamps/design work/lamps/screen.json -o work/lamps/screened
~~~

**特徴の選び方**　`audit` で候補の入力列、`run/summary.json` の `models.<候補名>.metrics.T.rmse` で検証誤差 [K]、`selected` で選ばれた候補を確認します。この例の選定基準は温度場の誤差です。波形を変えたときの温度差や、上限付近の案の採否は別途確認します。同じ教師とMLPの設定を使って次の2組を比較します。

- `reduced` と `wired` は冷却、距離、物性の距離重み、時定数1秒の緩和履歴を使います。`wired` はさらに端子P、Qの空間重みを使います。`reduced` では結線だけを変えた案を区別できず、物理的に適合しても順位から外れる場合があります。
- `wired` と `window` は端子情報を揃え、後者は緩和履歴を直近1秒の平均に替えます。`both` では同じ構造・冷却のまま `rf` の投入順を 8 W → 16 W と 16 W → 8 W に入れ替えた8組で検証します。どちらも `rf` は24 Jで、2秒時点の瞬時値は0 Wです。直近1秒の平均はそれぞれ16 Wと8 Wです。この例では窓幅が指令の切替間隔と一致します。別の波形では応答時間と切替間隔に合わせて比較してください。

**どの案を確認するか**　`--screen` は検証で選んだモデルを使った探索に限ります。未選定や別候補で調べる場合は `--screen` を外して全案を確認できます。`design/summary.json` で変更内容、各負荷の最高温度・時刻・位置と上限余裕を比較します。`--screen` は独立計算の前に、予測で適合した案から目的値の上位2案、違反した案から目的値の最良案と残りで上限に最も近い案を選びます。上位の比較を優先するため、適合側で上限に最も近い案が入るとは限りません。識別可能で範囲内の案に絞り、全負荷の物理入力が重複した試行をまとめて最大4案の両負荷を計算します。乱数抽出時の全件集計は試行数を分母にするため、異なる案の数とは区別してください。`screened/summary.json` の `independent_comparison.best` は届いた参照内の最良です。この段階で残りの案の採否は分かりません。

変更効果も比べる場合は、確認予算に基準案の全負荷を含めてください。`--screen` は基準案を必ず含むとは限りません。手動で確認する場合は `requests.json` から同一負荷の組を選び、変更の符号を判断する最小差を参照計算の精度や設計要求から先に決めます。比較するモデル間で確認件数をそろえ、確認できた最良案の目的値と各制約の余裕を併記します。

**全件での検算**　この例では全ての有効案を独立計算できます。上の結果を見て閾値やモデルを調整する前に実行します。

~~~bash
python examples/heaters.py work/lamps --confirm work/lamps/design
pl-field confirm work/lamps/design work/lamps/truths.json -o work/lamps/verified
pl-field search work/lamps/run work/lamps/search.json --model reduced -o work/lamps/reduced
pl-field confirm work/lamps/reduced work/lamps/truths.json -o work/lamps/compared
~~~

- `both` の有効案は高さ2種×材質2種×結線2種×指令順2種の16案です。意図的な干渉案は計算依頼から除外します。`rf` は 6 W → 18 W と 18 W → 6 W で共に24 J、`bias` は10 Wを2秒です。最後の0 Wは停止指令です。出力時刻間に駆動が切り替わる問題ではピークを見逃さないよう追加時刻も確認します。
- 同じ案を特定候補でも比較するには、上の `search` の `--model reduced` と出力先の `reduced` を、`confirm` の入力も含めて `wired` または `window` に替え、比較結果の出力先を分けます。`independent_comparison.physical_comparison` で、順位の有無によらず全負荷の予測適否を独立計算と照合できます。保留や独立確認の結果で候補を選び直した場合、性能の確認には別の未知条件を用意します。
- `--unknown structure`、`--unknown wave`、`--unknown both` を**別々の出力先**で実行できます。高さを構造族、最初の1秒の電力を波形族にします。指定した族は訓練・検証・保留間で共用しません。未経験の材質そのものや任意形状への性能は未確認です。
- `verified/summary.json` の `loads` から、基準案に対する各負荷の最終面平均とピークの参照差、予測差、差の誤差を読みます。数値誤差より小さい参照差は符号評価から除きます。全案での `independent_comparison.physical_comparison` と、順位に使える案に限った比較を区別します。

**高さ・結線の違いが面上で見えにくい場合**　別の作業先で同じ例を生成し、学習前に `train.json` の直下へ次の `map_grids` を追加できます。構造の入力だけを部品の高さを含む18点に移し、予測と教師は元の面上に保ちます。両方で同じ候補（例 `wired`）を使い、検証用の投入順を入れ替えた対で、面平均とピークの変化を比べます。入力点数を揃えて位置だけの効果を見るには、対照の z を `[0,0.05,0.10]` にします。

```json
{
  "map_grids": {
    "volume": {
      "grid": {"x": [-0.5,0,0.5], "y": [0,0.25], "z": [0.2,0.5,0.8]},
      "geometry": ["geom_sdf","geom_near_eta","geom_port_P","geom_port_Q"]
    }
  }
}
```

**参照計算の仮定**　部品中心を平行面に向けた点放射源とします。横方向距離を r、高さを z とすると、各部品の面上の熱流束は `η P z² / (π (r²+z²)²)` [W/m²] です。初期300 K、面熱容量2 J/(m² K)で、各点の `2 dT/dt = Σq − h(T−300)` を区間ごとに厳密に進めます。面内の熱拡散と遮蔽は含みません。温度は各区間で単調に変化します。面平均は指定節点での台形則です。参照は物理入力と発行時の指令を使い、距離特徴や学習済み予測に依存しません。

両方の例で、参照を作るフォルダに学習に使った `train.json` を置きます。`pl_field.training_usage(index, requests, source)` は、探索の索引・依頼行・学習定義から、各負荷の ID を訓練・検証での使用有無に対応させます。入力マップが別ファイルなら `root` に依頼側の基準フォルダを指定します。

- 使用歴は元タスクから現行基準で照合します。無向接続の端点順、部品の記載順、既定値の明記・省略、[段階指令の冗長な中間点](../signals.md#command-history)、出力格子・時刻だけが違う場合も再利用です。旧モデルの `input_history` は当時の照合基準を使います。
- 条件・マップ・実測の省略や元ファイルの取り違えで未使用を確認できない場合、独立と判定しません。旧索引では元の学習ファイルを確認してください。再標本化や別の実験での調整利用は自動判別できないため、元軌道と由来を確認して申告します。
