# CSV で条件を一括入力する

運転条件と1時点の場を1行にする。学習時の設定、予測依頼、後日の照合、設計探索で JSON の `cases` に CSV のパスを指定できる。複数時点を1軌道として扱う学習や、複数波形・部品の直接指定には通常の JSON 配列を使う。

## 最小例

Python からは `read_task(path)` で CSV を展開できます。`task_cases(read_task(path), path.parent, inputs_only=True)` は入力と教師の参照が重ならないことを調べ、入力列に絞ったケースを返します。`path` は JSON の `Path` です。`inputs_only` 省略時は教師・分割情報を保持し、分割間の教師ファイル共有も検査します。配布用の学習設定だけを差し替える際は `check_training_override(original, replacement)` で物理問題とデータ参照を維持したか確認できます。

以下の内容をリポジトリ外の[案件フォルダ](README.md#案件フォルダから使う)で `train.json` に保存する。

```json
{
  "grid": {"x": [0, 0.01], "y": [0, 0.01]},
  "units": {"power": "W"},
  "targets": {"temperature": "K"},
  "cases": "fields.csv",
  "models": {"small": {"kind": "mlp", "width": 8, "epochs": 20}}
}
```

`fields.csv` は次の内容にする。ここでは `time_s` が出力を照会する時刻 [s] である。定常状態の予測なら学習用・予測用の両方からこの列を取り除く。

```csv
id,split,group,time_s,power,truth
A,train,runA,0.001,200,a.npz
B,train,runB,0.002,300,b.npz
C,val,runC,0.0015,250,c.npz
D,test,runD,0.0018,260,d.npz
```

次の Python を同じ場所で実行して 2×2 の教師場を用意する。ここでの簡単な温度式は入出力の照合用であり、装置の温度予測の妥当性を保証しない。

```python
import csv
import numpy as np

with open("fields.csv", encoding="utf-8-sig", newline="") as file:
    for row in csv.DictReader(file):
        base = 280 + 0.1 * float(row["power"]) + 1000 * float(row["time_s"])
        np.savez(row["truth"], temperature=base + np.array([[0, 1], [2, 3]]))
```

`new.json` と `new.csv` を次のように保存する。

```json
{"cases": "new.csv"}
```

```csv
id,time_s,power
002,0.002,250
001,0.001,250
```

```sh
pl-field features train.json -o raw
pl-field audit train.json
pl-field fit train.json -o run
pl-field predict run new.json -o pred
pl-field evaluate run train.json -o heldout
```

`features` は教師 NPZ が届く前にも実行できる。CSV の全行から時刻と入力を取り出し、この例では `raw/index.json` と各ケースの `power` [W] の配列を保存する。分割・群・教師の列は出力しない。別の行を含め、教師ファイルを `maps` にも指定すると読込前に拒否する。分割と学習候補の検査には `audit` を使う。

`pred/index.json` の各行で `id`、`times`、`conditions`、`file` を一緒に読む。`002` は2 ms、`001` は1 ms に対応する。各 NPZ の `temperature[0]` はその時点の [y, x] の温度場 [K]。上の生成式による左下の格子点 [0, 0] の参照値はそれぞれ307 K、306 K。学習済みモデルの出力とは差が生じ得る。`heldout/index.json` の誤差は D に対する値である。

## 自分の表への置換

- UTF-8、コンマ区切り、先頭行に一意な列名を指定する。`id` は毎行必須で文字列として保持する。同一運転を複数行に分けるときは一意の ID を振り、`group` を共通にして分割をまたがせない。
- `split` は学習時に `train`、`val`、`test` のいずれか。`structure_family` と `wave_family` は未知構造・未知波形の分割を指定したときに用いる。新規予測用 CSV には分割列・群列・教師列を入れない。
- `truth` は教師 NPZ、`maps` は入力分布 NPZ。**CSV と NPZ の相対パスはいずれも親 JSON のある場所を基準にする。** 各ファイルの配列キーをそれぞれ `targets` と `units` に対応させる。配列は [y, x] または [1, y, x]。教師を与えず物理式だけで学ぶ行は `truth` を空欄にできる。
- `time_s` を指定したら全行で有限値が必要。その他の列はすべて有限な数値条件として `inputs` または従来の `units` に宣言する。単位未指定の例は[入力名と数値の尺度](README.md#入力名と数値の尺度を決める)を参照。`time` や `axis` という名前から照会時刻を推測しない。単位の自動変換は行わない。
- Python からは `from pl_field import read_task` として `read_task("new.json")["cases"]` で各行の展開結果を点検できる。配列はこの時点では開かない。
