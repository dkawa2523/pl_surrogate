# 物理式を訓練と評価に使う

訓練設定の `physics` は同じケースの予測に適用する項の配列。省略時は教師だけを使う。各式は実単位に逆変換した予測、ケースの入力、実座標を参照する。条件、部品、駆動をどの予測器へ渡したかによらず、式に必要な量と微分方法がそろえば利用できる。

<a id="boundary"></a>
## 訓練用の正解場を使わずに電位を学ぶ

[平行平板の例](examples/capacitor.py) の `boundary.json` は 5 件の `train` に `truth` を持ちません。電荷のない一様媒質で、内部に Laplace 方程式、左右に電極電位、上下に対称条件 `dy(phi)=0` を置き、入力電圧から電位場を学びます。教師から電位の尺度を求められないため、代表電圧 9 V を `physical_scales.phi` に指定します。残差の尺度は電圧、電圧÷長さ、電圧÷長さ²をそれぞれ使います。

```sh
python examples/capacitor.py work/plate
pl-field audit work/plate/boundary.json
pl-field fit work/plate/boundary.json -o work/bc
pl-field predict work/bc work/plate/request.json -o work/bc_pred
pl-field score work/bc_pred work/plate/reference.json -o work/bc_score
pl-field evaluate work/bc work/plate/boundary.json -o work/bc_test
```

既に最新の例を生成していれば先頭行を省きます。重みの更新に正解場は使いませんが、保存する時点は 2 件の `val` の参照で選びます。`score` は新規の 4.5 V を解析解と照合し、参照のない 12 V は `unmatched` に残します。`evaluate` は選定後の保留 2 件を対象にします。

<a id="train-only"></a>
### 検証用の正解もないとき

上の平板例の `train_only.json` は同じ訓練 5 件だけを使います。訓練前に更新予算を決め、最終時点の各候補を保存します。正解ファイルは `score` で後日照合するまで不要です。

```sh
pl-field audit work/plate/train_only.json
pl-field fit work/plate/train_only.json -o work/trial
pl-field predict work/trial work/plate/request.json --model smooth -o work/trial_pred
pl-field search work/trial work/plate/explore.json --model smooth -o work/trial_design
pl-field score work/trial_pred work/plate/reference.json -o work/trial_score
```

- 自分の設定では最上位を `"train_only": true` とし、すべてのケースを `"split":"train"` にします。`selection` は省きます。既定の学習は引き続き検証参照を要求します。参照不足で自動的に訓練のみへ移行することはありません。
- `audit` の `training` が `field` の方式が対象です。教師を併用できます。教師から作る基底・変換には元の教師が必要です。RBF の直接適合と POD の係数回帰は対象外です。教師のないケースには勾配の流れる物理項が必要です。
- `summary.json` は `stage="training"`、`train_only=true`、`selected=null` です。各候補の設定と履歴は `候補名/training.json` にあります。`epoch` は最終周回、`every` は履歴の記録間隔です。検証による優劣や精度は未評価です。復元には従来と同じ `model.json` と候補の `weights.npz` を使います。
- 単件は `Predictor("work/trial", model="smooth")` のように指定します。`evaluate` は検証で選んだ候補専用です。後から `score` で参照のある範囲を測っても、元の選定記録は変わりません。そこで選び直した場合は別の参照で最終評価します。
- `explore.json` は電圧を3通り試し、検算を明示的に省いても最大電位 6 V の制約と余裕を調べます。未評価モデルの予測からは自動で推薦しません。独立に確認する場合は、探索で生成した `requests.json` の条件に沿って参照を用意します。

### 部分教師と補助場

一部の地点にだけ教師がある場合は [点列・断面の教師](observations.md#点列と時刻を指定する) または欠測を含む格子場を使います。`teachers` の観測は元の場に代わる採点量です。訓練では省略でき、検証・保留では各ケースにその観測の参照が必要です。線だけで照合した場合、線から離れた位置の精度は未確認です。

流束などを候補内部でのみ学ぶ場合は、候補の `internal_targets` に量名ごとの `unit` と `scale`、`internal_physics` に正の重み付きの式を指定します。内部量は予測にも共通検証にも出ません。後から流束自体を検算したい場合は公開する `targets` に含め、検証で比較する観測を用意します。

## 電極電位と領域内部の電荷を別々に扱う例

対象は直交二次元格子上の静電場とする。電位 `V` [V] を予測し、`drive` [V]、絶対誘電率 `eps` [F/m]、独立な正味電荷密度 `rho` [C/m³]、内部のうち式を適用する点 `bulk` [1] を入力する。例の `scale` は損失の基準量であり、装置の合否値は表さない。

```json
{
  "targets": {"V": "V"},
  "units": {"drive": "V", "eps": "F/m", "rho": "C/m^3", "bulk": "1"},
  "physics": [
    {"name": "electrode", "expr": "V-drive", "region": "left",
     "unit": "V", "scale": 20.0, "weight": 0.1},
    {"name": "charge", "expr": "poisson(V,eps,rho)", "region": "interior",
     "mask": "bulk", "method": "grid", "unit": "C/m^3", "scale": 1e-5,
     "loss": "huber", "delta": 1.0, "weight": 0.02},
    {"name": "upper_field", "expr": "-dy(V)", "region": "top",
     "unit": "V/m", "weight": 0, "tolerance": 5}
  ]
}
```

`drive` と一様な `eps` は各ケースの `conditions`、空間分布で与える `eps`、`rho`、`bulk` は `maps` に入れる。左端が指定電極で、上端の法線電場を調べたい例である。最後の項では上端の $E_y$ がゼロから 5 V/m を超えて離れる割合を報告する。浮遊電極や磁束が時間変化する系の全電場には同じ仮定を適用できない。

入力した独立源が新しい設計時に分からない場合、予測時に必ず与えられる量まで式を絞るか、明示した予測量で構成できる整合性を検査する。例えば単一の一価正イオンと電子だけなら `poisson(V,eps,1.602176634e-19*(ni-ne))` が使える。これは予測間の整合であり、電荷密度の観測誤差は別途調べる。未観測種をゼロと決めつけない。

## 項の指定

式で使う係数やマスクは予測場の位置・時刻に揃える。別の格子や点列を `map_grids` で宣言した入力は、配列の大きさが一致しても式から参照できない。例えば 3D 構造から斜面の 2D 温度を直接予測する場合、`x,y` は斜面内の座標で、`laplace(T)` は面内の微分だけを含む。面外の微分には体積場が必要になる。

`audit` と `fit` は訓練・検証の各ケースで、設定、式の構文、演算の引数と参照名を確認する。候補が選んだ特徴以外にも、実際に用意した係数・マップを式で使える。係数の値域、必要な差分点、数値の有限性と勾配は該当する点で計算する際に確かめる。

| 設定 | 意味 |
|---|---|
| `name`、`expr`、`unit` | 必須。重ならない適用名、ゼロと比較する残差式、残差の物理単位。単位は表示用の宣言。自動換算や次元推論は行わない。式の両辺と係数を同一の単位系で渡す |
| `region` | `all` が既定。外周を除く `interior`、半径 0 の軸も含む `axis_interior`、`left`・`right`（x 最小・最大）、`bottom`・`top`（y 最小・最大）、`front`・`back`（z 最小・最大）、`interface`（[対になった節点間の面](#balances)）、`initial`・`final`（初期・終端）。指定した軸が必要 |
| `mask`、`time` | 0/1 の入力マップ名と閉区間 [開始秒, 終了秒]。指定領域との共通部分で残差を採点する。微分に必要な点は式の各引数で決まる |
| `optional` | 通常は対象が空ならエラー。`true` の場合だけ、対象が空なら `status=not_applicable`、`count=0`、`reason=empty_support` とする。空でも設定・構文・参照名は検査する。数値は計算しないので適用点があるケースでも確認する。`selection.max_residual` に指定した項が空なら選定条件は未達 |
| `method` | `grid` が既定。格子上の差分。座標モデルで空間自動微分を使う場合は `autograd` |
| `measure` | `cartesian` は直交格子、`axisymmetric` は x が半径、y が軸方向の回転体。`samples` は全点を等重みとする。軸上の線に回転面積はないため対称条件の点検では `samples` を指定 |
| `relation` | `eq` は式 $r=0$、`le` は $r\le 0$、`ge` は $r\ge 0$。不等式では違反部分だけを残す。例えば電子密度の非負性には `expr="ne"`、`relation="ge"` を使う |
| `scale`、`loss` | 正の基準量（既定 1）で残差を割り、`mse`（既定）、`mae`、`huber` のいずれかを適用。`delta` は Huber の無次元の折点（既定 1） |
| `weight` | 既定 0 は評価専用。正なら尺度調整済み損失に掛けて加算し、少なくとも1件の訓練ケースで適用点が必要。`optional` の式を適用できるケースだけで平均するには [`loss_average`](models.md#loss-space) を `term` にする。残差の報告単位は変わらない |
| `tolerance` | 実単位の非負の許容差。超過率を報告する。損失の形には影響しない |

## 式と微分方法を選ぶ

- 予測や入力は識別子で指定できる。波形由来の `input('rf.value')` や `field('ion-1')` のように引用も可能。座標は格子にある `x`、`y`、`z` [m] と `t` [s]。式中では実数、四則演算、括弧、単項符号、定数べき `**`、`abs` と次表の関数だけを使用する。任意の Python、添字、属性参照は受け付けない。
- `method=grid` は FNO などの作用素の出力に残差を掛ける PINO 型学習、各予測器での物理評価に使える。座標モデルで `method=autograd` を選んだ PINN 型学習では、入力条件を固定し、各照会位置に依存する出力を実座標で微分する。空間変化する外部係数を勾配の内側で使う場合は格子差分を選ぶ。
- 物理量が定義される範囲は最上位の `masks`（例 `{"T":"solid"}`）で表す。物理量は存在して教師だけがない点は教師に NaN または JSON の null を置く。教師がなくても、その位置の予測値を方程式に使える。
- 各項の `mask` と `time` は採点位置を選ぶ。格子差分はその外側の点も使う。例えば中央列だけで `dx(T)` を採点しても左右の温度が必要。学習・予測・保存場・外部場のいずれも、必要な点が `T` の有効域外や欠測なら停止する。モデルの生の配列に有限値が残っていても域外では使わない。採点対象は必要な近傍がそろう位置に設定する。非連続面の片側流束には対応する側の観測・境界値が必要になる。
- 例えば `x>0` の点をマスクで選ぶと、`dx(u)+u/x` の除算は選んだ点だけで行う。格子の `dx(u/x)` は隣の `x=0` を使うと停止する。`dx(poisson(...))` も、差分に必要な全点で内側の式が成立するように採点域を指定する。時間差分が参照する時刻には、採点区間外でも同じ条件が必要になる。

| 関数 | 計算と適用条件 |
|---|---|
| `dx(u)`、`dy(u)`、`dz(u)` | 1 階空間微分。格子法では非一様座標の中央差分、外周は片側。軸が 2 点だけなら直線の勾配 |
| `dt(u)` | 同一軌道上の時刻差分。最低 2 時点。駆動履歴による変化を含めるため、座標モデルでも時刻差分を使う。全時刻の予測後に計算する量で、未来の計測を予測特徴に使う処理ではない |
| `dxx(u)`、`dyy(u)`、`dzz(u)`、`laplace(u)` | 2 階微分、最後は格子の全空間方向の和。格子法は隣接勾配の差を面間距離で割る。軸ごとに最低 3 点。端点は最寄り 3 点で近似するため、内部に限定した式と外周の境界式を分ける |
| `poisson(V,eps,rho)` | $-\nabla\cdot(\varepsilon\nabla V)-\rho$。格子法では正の誘電率の調和平均を隣接点間の中点に置き、面流束の差を制御体積で割る。外周を除く。自動微分では空間一定の誘電率を使用。全点で同値でも、座標から計算した式の評価点で空間勾配が非零なら停止する |
| `poisson_rz(V,eps,rho)` | 軸対称の同じ式。格子法のみ。半径方向の流束に面の半径を掛け、環状体積で割る。軸を含む場合は `x[0]=0` と `region=axis_interior` で内面の流束をゼロとする。`measure=axisymmetric` も指定する |
| `continuity(n,jx,S)`、`continuity(n,jx,jy,S)`、`continuity(n,jx,jy,jz,S)` | $\partial_t n+\nabla\cdot j-S$。直交座標の点での流束密度と正味の源項が必要。移動境界を横切る積分やセル面流量をそのまま代入しない |
| `div_rz(jr,jz)` | 軸対称格子の流束発散。半径 r=x、軸 z=y。中間の面では両側の節点流束を平均し、境界では端の節点値を使用。環状体積で割り、r=0 の内側面は面積ゼロ |
| `continuity_rz(n,jr,jz,S)` | 時間微分＋上記の発散−源。格子残差として評価し、時間微分には少なくとも2時刻が必要。軸対称測度での `continuity` は誤用防止のため拒否 |
| `normal(jx,...)` | 空間境界での外向き法線成分。次元に合わせて x、y、z の順に成分を指定 |
| `conduction(T,k)`、`conduction_rz(T,k)`、`face_flux(T,k)` | [層間の熱移動](#balances)。節点格子上の熱流束の発散（直交・軸対称）と界面の熱流束密度。格子法のみ |

<a id="origin"></a>
### 起点と時間差分

`region=initial` はケースに `origin_time` [s] があればその時刻、なければ最初の標本を検査します。定常では初期・終端の指定はできません。単時点では `dt` を使えません。

例えば起点 0 s、`times=[0.1,0.5]` で既定の `forecast_start="origin"` なら、入力と `features` は 3 時点、教師と返却場は 2 時点です。GRU は起点から更新します。各時刻を独立に予測する候補では、訓練時の入力統計と予測に補助起点を含めるかを、重みのある物理項が使う予測値で決めます。検証・推論時は実行する検算ごとに必要性を判断します。

例えば予測場 `T` と既知入力 `Q` の終端だけを検査するとき、`T` や `dt(Q)-T` なら 2 時点の予測で足ります。`dt(Q)` の差分には起点を含む 3 時点の入力を使います。同じ格子差分で `dt(T)` を求める場合は起点の予測も必要です。検算の重みが 0 でも、検算を実行するにはその入力が必要です。時変マップは全計算時刻分を渡すか、全区間を覆う `map_times` を指定します。`score` と `confirm` には元の入力と返却時刻分の正解を渡します。

起点がある学習で最初の要求時刻から計算するには、最上位に `"forecast_start": "first_query"` を指定します。実測の到着期限は変わりません。起点の値を計算しない場合、初期項は指定できません。`audit` の各モデルの `signature.forecast_start` で確認できます。この項目のない旧モデルと旧予測だけは、学習時の共通 `physics` に初期項があれば起点、なければ最初の要求からという元の扱いを維持します。

予測時の `physics_times` に含まれる起点を保存しなかった場合、`measure` はその点を必要とする時間差分を停止します。初回出力の `dt` や `continuity` を再検査する場合は `times=[0,0.1,0.5]` のように起点も指定して予測を保存してください。空間だけの検査や、必要な時刻がそろう後半の差分はそのまま使えます。

実現した指令の値の段差や傾きの折点を時間差分の参照点がまたぐときは停止します。差分の右端で値が跳ぶ場合も停止します。連続な線形指令が右端で終了する場合は差分を計算できます。`time` や `mask` を使い、必要な近傍が同じ区間内に収まる時刻を指定します。外部場で指令履歴がない場合の不連続は利用者が確認してください。

回転体には `poisson_rz`、`conduction_rz`、`continuity_rz` を選びます。場の `measure=axisymmetric` が指定されているとき、項の `measure=samples` は集計を等重みにするだけです。上記に対応する平面式を使うと停止します。平面として検算する項には `"measure":"cartesian"` を明示してください。旧モデルの保存式がこの組合せに当たる場合は、予測要求の `physics` に正しい式の一覧を渡すか、場の取得だけなら `"physics":[]` として別途検算します。保存済みの場も `measure` で再検算できます。テンソルだけを渡す `evaluate_physics` は場の幾何を推定しません。`laplace` は常に直交座標の演算です。

既存演算で書ける式は設定の `expr` に記述する。演算自体を変更する場合は [equations.py](src/pl_field/equations.py) で計算式、引数ごとの参照範囲、使える微分法と定義域を一緒に確認する。差分・体積は [grid.py](src/pl_field/grid.py)、式の構文、採点域、等式・不等式、尺度と集計は [physics.py](src/pl_field/physics.py) が担当する。実装を変えたら解析場で残差と学習勾配を確かめ、定義域外の評価を拒否することも確認する。

訓練教師のない量には `physical_scales` を与える。最初の1 epochを終えてどの訓練ケースでもその量の学習可能な場や空間微分に対する物理損失の勾配がゼロなら停止する。例えば電気伝導率が全域でゼロなら電流の式だけでは電位を学べない。勾配があっても解の一意性は保証されない。電位の絶対値が必要なら基準電位も与える。

`diffusion_reaction` と `transport_reaction` は既知の起点をそのまま返す。各訓練軌道に起点後の教師か、起点後の場を読む物理項を用意する。例えば `region: "initial"` の `A-a0` は起点の検算に使えるが、これだけでは更新できない。同じ位置での `dt(A)` は後続の値も読むため学習に使える。起点の教師と式は、他の学習情報と併用した場合も損失に含まれる。

**観測と物理項の重み**　同じ測定の点列は一つの `teachers` 項にまとめます。観測名ごとに一つの誤差を数えるので、同じ点を複数の名前に分割すると学習への寄与や検証の配分が変わります。物理項も各項の測度で平均してから足します。例えば同じ式を体積比 1:7 の二領域に分け、全域の平均と同じ効果にするには、同じ尺度・損失で重みを 1/8 と 7/8 にします。領域別の報告だけが欲しい場合は、全域の学習項を維持し、重み 0 の項または保存後の `measure` を使います。共通の検算報告の `weight` は式の設定です。候補の学習には [候補別の重みと微分方法](models.md) が優先されます。

<a id="balances"></a>
## 二材料の接触、壁面消費、電熱連成

`fieldkit` で未作成の出力先を指定します。先頭のコマンドで[生成例](examples/balances.py)を選びます。二材料なら `layers`、3D 過渡の壁面消費なら `wall`、温度の部分教師から電位も学ぶ場合は `joule` です。別の問題を試すときは新しい出力先を使います。

```sh
python examples/balances.py work/demo layers
pl-field audit work/demo/train.json
pl-field fit work/demo/train.json -o work/run
pl-field evaluate work/run work/demo/train.json -o work/test
pl-field predict work/run work/demo/request.json -o work/pred
pl-field score work/pred work/demo/reference.json -o work/paired
pl-field measure work/pred work/demo/measure.json -o work/check
```

`layers` と `wall` は教師のみと物理損失併用の候補を同じ検証条件で比較します。`predict` に `--model constrained` または `--model data` を付ければ候補を指定できます。保留評価、別条件での解析解との照合、保存値からの離散検算は別々です。`work/check/summary.json` の `physics.new` で各項を確認します。残差の小ささだけでは予測精度や設計限界を保証できません。設計の上限は探索条件に指定します。

**電熱連成**　`joule` は長さ 1 m の一様な棒の左端を接地し、右端に電圧を与え、両端を 300 K に保ちます。電気伝導率 2 S/m と熱伝導率 2 W/(m K) は一定です。候補 `coupled` は電位の勾配から発熱密度 `sigma*dx(V)**2` を求めて熱伝導式に使います。訓練 1、2、3、4 V の全件に方程式と境界条件を適用し、2、4 V にだけ温度教師を追加します。検証 1.5 V と保留 3.5 V には電位と温度の両方を用意します。

新規 2.5 V の解析解では中央の最高温度が 300.78125 K、単位断面積当たりの発熱が 12.5 W/m² です。予測した発熱と流出が釣り合っていても、両方が解析値からずれることがあります。`work/paired/summary.json` で各場の誤差も確認します。

**層間の熱移動**　節点格子で `conduction(T,k)` は内部の $-\nabla\cdot(k\nabla T)$、回転体は `conduction_rz(T,k)` と `measure=axisymmetric` を使います。熱源 $Q$ があれば `conduction(T,k)-Q` とします。正の熱伝導率と隣接点の中点にある面を使い、同じ流束が両側の収支に逆符号で入ります。

- 接触抵抗を入れる項には `"interface":{"axis":"x","position":0.5,"resistance":"Rc"}` を指定します。1項につき軸に垂直な1平面です。節点と重なる面、セル中心配置、曲面への近似、自動微分は扱いません。
- `resistance` は非負の面積熱抵抗 [m² K/W] で、省略時は 0 です。数値はこの単位に換算して渡します。入力名 `Rc` を使う場合は `"units":{"Rc":"m2 K/W"}`、材料物性 `geom_Rc` なら `"geometry_units":{"Rc":"m2 K/W"}` とします。名前付き係数を指定した場合も同じ単位を照合します。単位情報のないテンソルを `evaluate_physics` に直接渡す場合は呼出側が整合を確認します。式だけで使う物性はモデルの `features` から外せます。材料物性を保存後に再検算するには `save_inputs` に含めます。
- 面では同じ `interface` と `region=interface` で `face_flux(T,k)` を使います。座標増加方向を正に、両側の温度差を $\Delta x/(2k_-)+R_c+\Delta x/(2k_+)$ で割ります。両側の有効値が必要です。式の面座標は指定位置、流束の引数は各節点で評価します。面に置く抵抗、マスク、その他の配列値と報告の添字は小座標側の節点に対応します。積分は横断面の測度を一度だけ使います。
- 固定面の座標は時間差分や面に沿う差分の内側でも同じです。例えば `x=0.5` m の面で過渡場を検算すると、`dt(x*face_flux(T,k))` は `0.5*dt(face_flux(T,k))` と一致します。面に垂直な方向に `face_flux` を微分することはできません。
- 新規条件の解析値は $q=(400-300)/(0.5/2+0.125+0.5/4)=200$ W/m²、面での温度跳びは $qR_c=25$ K です。隣接節点間の差には層内の温度降下も含まれます。1D の `transfer.signed_integral` は単位面積あたりの熱流束です。

**気相と壁**　`continuity(c,J,0,0,-decay*c)` は気相の生成を正に取り、`normal(J,0,0)` は外向き流束です。空間次元の順に各成分を渡します。節点境界の負側（left、bottom、front）では符号を反転します。気相への表面源 $s=-k_wc$ なら壁の残差は $J\cdot n+s$ です。同じ消費を体積源にも入れると二重になります。

新規条件は気相消滅なし、$k_w=0.22$ m/s、初期濃度 2 mol/m³、体積 3 m³、壁面積 1.5 m² です。時刻 1 s までの減少量は $6(1-\exp(-0.11))$ mol。`outflow.signed_integral` は面積と時間を含むので、もう一度掛けません。解析解にも時間差分と台形積分の誤差が残ります。いずれも合成例です。

<a id="balance"></a>
**固定領域の収支を確かめる**　上の `measure` 後、`fieldkit` から [例の balance](examples/balances.py) を使います。`change` は終端在庫−初期在庫、`outward` は正味の外向き輸送、`source` は体積生成（消滅は負）、`error` は `change + outward - source` です。定常では在庫変化を 0 とし、単位時間あたりの量で計算します。

```python
import json
from pathlib import Path
from examples.balances import balance

report = json.loads(Path("work/check/summary.json").read_bytes())
```

`wall` の場合

```python
print("収支 [mol]", balance(report, "new", source="source",
                           outward=["closed", "outflow"], stock=["stock_start", "stock_end"]))
print("局所の最大絶対残差 [mol/(m³ s)]", report["physics"]["new"]["gas"]["max_abs"])
```

`joule` の場合

```python
print("収支 [W/m²]", balance(report, "new", source="heating", outward=["out_left", "out_right"]))
print("局所の最大絶対残差 [W/m³]", report["physics"]["new"]["thermal"]["max_abs"])
```

`wall` では閉鎖を指定した左端を通る実際の流束 `closed` も含めます。y、z 方向の流束は常にゼロです。解析場を同じ時刻列で積分すると、初期在庫6 mol、終端在庫約5.375005 mol、流出約0.625039 mol、収支差は約 $4.41\times10^{-5}$ mol です。`gas.signed_integral` は点ごとの微分残差の積分で、境界から求めた収支とは一般に一致しません。逆に収支だけでは局所の違反が相殺されます。両方を確認してください。

自分の保存場や外部場でも `measure` に体積生成、各外面の実流束、過渡なら初終の在庫密度を指定し、対応する項名を渡せます。

- 各項は全域または面全体を使い、`relation=eq` で生の量を積分します。生成がなければ生成項を `"expr":"0"` とします。外向きの実流束を使い、ゼロと保証できない面をすべて一度ずつ含めます。すべてゼロなら `outward=[]` とします。
- 初終の在庫密度には同じ式、単位、係数定義を使います。温度などで係数の値が変わるときも、両時点で同じ物性表や入力を参照します。各項の `unit` と `measure_unit` の積が同じ尺度になるように数値と表示単位をそろえてください。
- 例の関数は式の次元、面の網羅性、別名での同じ流束の二重計上を推定しません。軸対称の外周側面は円周を含み、半径0の軸の面積はゼロです。切断面をもつマスクや移動境界は対象外です。

途中の過不足が終端で相殺される場合は、上の `measure.json` で在庫2項の `region` を `all` に変え、例えば `"time":[0.2,0.2]` と `"time":[0.5,0.5]` にします。`closed`、`outflow`、`source` はすべて `"time":[0.2,0.5]` にそろえ、別の出力先で同じ計算をします。`time` は既存の標本を絞るため、両端の標本があり、面流束の `measure_unit` が `m2*s`、体積源が `m3*s` であることを確かめます。初期条件と収支だけでは内部の濃度と流束を一意に決められません。教師を減らす際は輸送則や内部の観測を補ってください。

**係数**　既知の量名や数値を直接使えます。項の `coefficients` で名前を付ける場合は `unit` と版を含む出典 `source`、次のいずれかを指定します。

- 定数 `"value":2` または既知の条件・物性・場 `"input":"geom_k"`。必要に応じて閉区間 `"range":[1,5]` を指定します。保存後も必要な補助場は `save_inputs` に含めます。
- `"argument":"Tw","argument_unit":"K","table":[[300,0.1],[400,0.3]]`。入力または予測量を引数とし、昇順の表を区分線形補間します。節点では左区間、先頭だけ右区間の勾配を使います。必要な近傍を含め、外挿や入力精度で区別できない表を拒否します。

係数名は各項の中で有効です。連成する項の交換量は設定生成時に同じ定義から作ります。例えば空間輸送のない等モル反応 A → B で、濃度 `A` と `B` が mol/m³、既知温度 `Tw` が K のときは、次の配列を `physics` に使えます。独立に測った総量や純流入があれば、項同士で相殺される誤差も確認できます。

```python
rate = dict(argument="Tw", argument_unit="K", unit="1/s",
            source="example v1", table=[[300, 0.5], [400, 1.5]])
exchange = "k*A"
physics = [
    dict(name=name, expr=f"dt({species}){sign}({exchange})",
         unit="mol/(m3 s)", coefficients={"k": rate}, weight=1)
    for name, species, sign in [("loss_A", "A", "+"), ("gain_B", "B", "-")]
]
```

`input` の `unit` は指定した入力と、表の `argument_unit` は実際に参照する場または入力と照合します。外部場と入力の名前が重なっても、入力の単位は外部場から引き継ぎません。温度表に波形を使うなら、例えば `"argument":"sensor.value"` とし、`sensor` に K で与えた温度が必要です。瞬時値・時間窓平均・緩和応答・端子駆動は元波形の単位、観測の経過時間は秒です。電力 W の積算は J です。ファイルから使う係数入力と表引数では、単位が未指定なら照合できないため停止します。生のテンソルでの単位と、任意の式全体の次元は利用者が確認してください。単位換算は行いません。

## 報告の読み方

項ごとの `count` は採点点数、`rms`、`mae`、`max_abs` は物理単位での誤差、最大絶対値を取る標本は軸順に `worst_index_tx`、`worst_index_tyx` または `worst_index_tzyx` で示す。時刻を含めて 0 始まりの添字。`violation_fraction` は許容差を厳密に超えた測度の割合。`loss` は重みを掛ける前の尺度調整済み損失である。対象のない項に誤差 0 は入らない。

`signed_integral` は符号付き残差と各点の測度の積の総和。`measure_total` が測度の合計、`measure_unit` がその単位。残差が W/m で測度が m なら積分は W、測度が m*s なら J です。直交座標で1Dは長さ、2Dは面積、3Dは体積、端ではその法線方向の長さを除きます。2D軸対称では環状体積または回転面積を使います。測度は座標幅を求める段階から倍精度で計算します。`samples` は各点を1と数え、積分は単純和です。不等式で集計するのは違反部分のみです。

セル中心格子で各軸の面（`x_edges` など）を指定すると、空間境界の値は標本に含まれない。`left/right/bottom/top/front/back` は使用できず、`div_rz` と `continuity_rz` の採点は `region=interior` などで外周一層を除く。軸に接するセルの中心は r=0 ではない。境界の流束は別途確認する。

時間積分は各時刻の空間積分に台形則を適用する。`mask` や `time` を適用して採点点がなくなった時刻の前後は積分しない。対象が単一時刻なら時間の重みを 1 とする。複数の対象時刻の中に孤立した時刻がある場合は、その時刻を別の式に分けるか、単純和の `measure=samples` を使う。標本間の最大値は保証しない。積分値が小さくても局所誤差が相殺され得るため、最大絶対値と各領域の誤差も確認する。

直交格子の `continuity` は点ごとの微分を使う。全点で残差がゼロでも、離散化によっては粒子数・質量などの[領域全体の収支](#balance)が合わない。

装置の許容温度や製造制約は、出力を制約内に押し込む訓練項にしない。候補を採用する前に、予測したままの温度と独立な計算で全必要時点の余裕を確認する。

## 学習せずに外部の場を検算する

[保存した場と外部計算の読出し](observations.md)では `pl-field measure` の `physics` に同じ式を渡せます。例えば n=t、jr=r、jz が z 方向に一定、S=3 の無次元試験では、時間微分1と軸を含む発散2で残差はゼロになります。

Python から `evaluate_physics` を呼ぶ場合、物理場と補助入力は名前から浮動小数点 Tensor への辞書。式で参照する量は同じ実座標・時刻で形状 `[t,x]`、`[t,y,x]`、`[t,z,y,x]` に揃える。空間座標は `axes={"x": x}`、`axes={"x": x, "y": y}`、`axes={"x": x, "y": y, "z": z}` のいずれか、時刻列は `t=times` で指定する。従来の2D位置引数も使える。座標・時刻は同じ浮動小数点型・デバイスの単調増加の一次元 Tensor で、定常なら時刻を 1 点にして `timed=False` とする。起点を指定する場合は `origin`、実現した指令の折点を確認する場合は `realized` に `realize_signals` の結果を渡す。式が使わない体積場や線上の入力は、別の形状のまま一緒に渡せる。別の場所の量を式で直接参照しても補間や次元の補完は行わない。

`evaluate_physics` はテンソルを自動転置しない。`grid.order` は省略するか、空間軸の順に `"x"`、`"yx"`、`"zyx"` を指定する。正方格子でも順序の不一致はエラーになる。例えば `[t,x,y]` の場は `v.transpose(-2, -1)` で `[t,y,x]` に直し、補助入力・マスクも同じ順に揃える。自動微分ではその順の座標テンソルから場を計算する。外部ファイルの読込と `observe_tensor` では従来どおり元の配列順を `grid.order` で指定できる。

式に使う整数の場や係数は、差分の桁あふれを防ぐため事前に `u.double()` などで浮動小数点に変換する。領域指定専用の 0/1 マップには整数や真偽値も使える。補助入力に同じ形状のマップを含め、`masks={"T":"solid"}` のように物理量の有効域を指定する。式の `mask` は採点点を絞る。採点点での微分に必要な近傍も物理量の有効域に含まれていなければならない。

`method=autograd` で空間微分する外部の場（`fields`）は、`coordinates` に渡す勾配付き実座標テンソルから計算する。例えば場と同形状の `X` を使って `U=X.square()` としたら `coordinates={"x": X}` を渡す。後から作った `X.clone()` や、`U.detach().requires_grad_()` では接続が切れる。`dx(k*U)` のような積では、対象軸に沿って値が変わる場と係数のそれぞれに、その軸との接続が必要になる。

標本がすべて同値の場でも座標との接続が必要になる。例えば `X` が 0、0.5、1 のとき、`U=X*(X-0.5)*(X-1)` は全点でゼロだが、両端の勾配は 0.5 になる。`poisson(V,eps,rho)` の誘電率の一定性を確かめるときも、`eps` の式に使う外部場の接続が必要になる。既知の定数は式の数値か補助入力（`inputs`）で与える。空間分布を持つ既知入力の和が一定なら `poisson(V,a+b,rho)` のように指定できる。

`Y` や時刻 `T` だけから作った場の `dx(U)` は、微分する `X` とともにその `Y` や `T` も `coordinates` の `"y"` や `"t"` に渡せばゼロになる。一次式の二階微分もゼロになる。時間微分 `dt` には時間差分を使う。

座標モデルは照会点ごとに独立なので出力の和を微分する。外部テンソルは他点を固定した偏微分を点ごとに計算するため、大きな格子では高コストになる。座標との接続が一部残っている場合、計算途中の切断は検出しきれない。格子全体に対する変化を調べる場合や保存値には `grid` を使う。

以下は格子を非正方にし、$V=2x^2+3y^2$ と独立な電荷密度 $-10\varepsilon$ が整合するかを確認する例。

```python
import torch
from pl_field import evaluate_physics

x = torch.linspace(0, 1, 7, dtype=torch.float64)
y = torch.linspace(0, 2, 5, dtype=torch.float64)
t = x.new_tensor([0.])
v = (2*x[None, :]**2 + 3*y[:, None]**2)[None]
terms = [{"name": "check", "expr": "poisson(V,8.85e-12,-8.85e-11)",
          "unit": "C/m^3", "region": "interior"}]
loss, report = evaluate_physics(terms, {"V": v}, {}, x, y, t)
print(report["check"]["max_abs"])
```

この例では量の尺度に対する丸め誤差程度が期待値。戻り値の `loss` は訓練重み付きの総和なので、評価専用項だけの場合は 0 になる。採否には `report` を読む。通常の予測で式だけを変えるときは `Predictor(run).predict(case, physics=terms)` を使う。自動微分には座標と演算過程が必要なため、保存済みの場だけから計算する場合は格子差分を選ぶ。
