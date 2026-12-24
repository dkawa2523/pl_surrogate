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

単位は `((A/m2)*m2)*s` のように演算順で表示し、約分や換算はしません。設計条件の `unit` にもこの文字列を使います。欠測がある平均・積分は出せません。`complete`、`incomplete_times`、`count` と `expected` を確認してください。部分観測の最大は真の最大の下限、最小は上限として `bound` が付きます。

保存した予測には、条件、外部マップ、有効域、探索に使った追加マスクが含まれます。後で式の係数に使う入力は学習設定で `"save_inputs":["geom_k","rf.value"]` のように指定してください。未保存の係数や空間自動微分が必要な場合は、元の入力・モデルを使って予測から再実行します。

## 同じ案を違う基準で採点する

[熱回路](examples/thermal.md)の探索後、上限だけを 306 K に厳しくする例です。

```bash
pl-field measure work/heat/design examples/reassess.json -o work/heat/stricter
```

`summary.json` の `design` が新しい集計です。[reassess.json](examples/reassess.json) の `criteria` には新しい目的と制約の**全項**を書きます。省いた制約は再採点から外れます。元の候補、未識別、外挿許可を保ち、場を再推論しません。予測の再採点は独立確認にはなりません。`confirm` は渡された設計フォルダの元の基準で判定します。
