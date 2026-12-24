# 特徴・予測器・学習制約を比較する

解析者は、各ケースの入力・教師・分割を一度用意し、候補ごとに使う情報と学習法を選ぶ。設計者は保存した候補を再学習せずに読み戻し、同じ条件での予測差と適用範囲を確認できる。[自分のデータの形状・単位](README.md)と[物理式](physics.md)も参照。

## 平行平板で試す

本体だけを導入し、`fieldkit` から以下を実行する。各出力名は新しいものを使う。

```bash
python examples/capacitor.py work/compare
```

`work/compare/train.json` の `models` を次の例で置き換える。`selection` は同じ階層に追加する。全候補で格子、電位教師、検証条件と検査用の式を共有し、FNOとU-NOについて教師だけで学習する候補、内部方程式と電極境界も使う候補を比較する。電源の役割を保った条件付きU-Netと重み付きPODも比較できる。候補の一部だけを残してもよい。

```json
{
  "models": {
    "table": {"kind":"vector","features":["voltage"],"epochs":35},
    "reduced": {"kind":"pod","weighted":true,"rank":1,"epochs":35},
    "local": {"kind":"film_unet","condition":["voltage"],"width":8,"epochs":35},
    "F0": {"kind":"fno","modes":[2,3],"width":8,"epochs":35,"physics_weights":{}},
    "F1": {"kind":"fno","modes":[2,3],"width":8,"epochs":35,
           "physics_weights":{"interior":0.001,"ground":0.1,"electrode":0.1}},
    "U0": {"kind":"uno","modes":[2,3],"width":8,"epochs":35,"physics_weights":{}},
    "U1": {"kind":"uno","modes":[2,3],"width":8,"epochs":35,
           "physics_weights":{"interior":0.001,"ground":0.1,"electrode":0.1}}
  },
  "selection": {"scales":{"phi":1.0}}
}
```

```bash
pl-field audit work/compare/train.json
pl-field fit work/compare/train.json -o work/comparison
pl-field predict work/comparison work/compare/request.json --model U1 -o work/operator
pl-field score work/operator work/compare/reference.json -o work/paired
```

- `audit` の `models` から候補ごとの使用列、座標時刻の有無、訓練中の最小・最大を読む。訓練教師と検証教師は必要に応じて読む。格子の規則性・教師の充足など、学習前に判定できる条件を確認する。方程式の意味や勾配の有効性、収束は別途確認する。
- `work/comparison/summary.json` の `models` に候補別の選定時点と検証成績がある。`U1/validation.json` の `cases` では、各ケースの誤差と物理残差を原単位で読める。履歴の `loss` は更新前の訓練目的、`score` は更新後の検証値。誤差と残差の両方を比較する。学習時間や計算量は方式間で異なる。
- 保存場は `work/operator/index.json` と対応するNPZ。4.5 Vの中央列の電位の厳密解は2.25 V。12 Vはこの例の訓練範囲外で、後日参照にも含まれない。
- 独立試験はモデルを確定してから `pl-field evaluate work/comparison work/compare/train.json -o work/test` で行う。候補を選び直すために保留成績を使わない。

## 方式の選択

| kind | 入力と主な選択理由 | 注意点・固有設定 |
|---|---|---|
| `vector` | 全域で共通の運転表、時刻ごとの信号特徴から全場へ直接回帰 | 選択した全入力が各時刻で空間的に一定であること。出力全結合層の大きさは格子点数に比例 |
| `mlp` | 小さい格子上の構造やマップも含む比較基準 | 全入力を格子展開して全結合 |
| `pod` | 固定格子の場に共通する空間基底を訓練から求め、係数を回帰 | 訓練教師は全量・全点必須。`rank` は上限で既定16。`weighted` は既定false |
| `unet` | 局所形状と広い範囲の特徴を畳み込みで結合 | 位置は実座標から規格化、畳み込み近傍は格子添字上 |
| `film_unet` | 材料場と圧力・電源など。二解像度の残差ブロックを条件別に調整 | `condition` に各時刻で空間的に一定の特徴名を指定。選択した特徴に含める。ほかの特徴と座標は空間経路へ |
| `fno` | 規則格子上の広域連成。局所経路とFourierモードの混合 | x、y各軸に等間隔が必要 |
| `uno` | 細格子と粗格子にFourier層を置き、細格子の経路と再結合する二解像度のU-NO型 | 等間隔が必要。潜在特徴の粗視化は物理場の保存補間を保証しない |
| `coordinate` | 全入力を圧縮し、点別の滑らかな座標復号で空間自動微分を使うPINN型 | 問い合わせ格子は学習時と共通。点の任意再配置には対応しない |
| `gru` | 畳み込み、時刻差と格子点ごとに共有するGRUによる因果的な履歴学習 | `times` と複数時刻を含む訓練軌道が必要。初期状態はケースごとにゼロ |

**POD**　`weighted:true` は各量を規格化後、各軌道の重み合計をそろえ、時刻幅と空間面積を使う。軸対称では環状面積を使う。重み付き中心を引いた行列に両側から重みの平方根を掛けて特異値分解し、空間重みの平方根で戻した基底を保存する。独立な訓練変動の数でランクを制限するため、変動がない場合は使えない。保存された実際のランクは `validation.json` の `options.rank` にある。

**FNO・U-NO**　`modes` は正の整数（既定6）、または `[y方向,x方向]`。各解像度の離散周波数の範囲内に制限される。`padding` は規格化した入力と座標の各辺に付けるゼロ余白の格子数（既定0）。出力では取り除く。非周期境界の回り込みを比較する手段であり、物理境界条件は別に指定する。物理式を学習にも使用すればPINO型となる。

**履歴**　`gru` は過去の出力推定値を入力へ戻さない。各軌道の `times` に沿って状態を更新するため、間引きや途中からの開始で状態が変わる。独立に再生するときも必要な過去を含める。出力時刻の間に隠れるパルスには[積算・時間窓・既知の応答](signals.md)も使用し、必要な更新点を含む時刻列を設計する。例えば熱の例の `models` に `"memory":{"kind":"gru","width":8,"epochs":50}` を追加し、同じ累積電力で順番だけが異なる軌道で比較する。

## 何を学び、どう選ぶか

候補ごとの `features` は入力列の順序を含めて指定し、省略時は上位の `features` に従う。指定しなければ生成できる列を名前順で使うため、比較を固定するには列を明示する。時間は時系列で自動的に加える。教師の有効域や検証にだけ使うマップは特徴から外す。入力の欄を絞っても、物理式と分割の照合に必要な元のケース情報は維持する。

| 目的 | JSONの場所 | 値と意味 |
|---|---|---|
| 場の変換 | `physical_scales` | 量名から正の尺度。未設定は訓練から算出。未観測量の学習では明示が必要 |
| 教師損失 | 各候補の `loss`、`loss_scales` | `mse`、`mae`、`huber`。各量の誤差を正の尺度で割る。未指定量は場の変換尺度を使用 |
| 物理損失 | 各候補の `physics_weights` | 式名から非負の重み。キー自体を省くと共通の式の `weight` を使用。指定時は列挙した項だけを学習し、`{}` なら教師のみ。検証・標準推論時は共通の全項を検査 |
| 検証での比較 | 共通の `selection.scales` | 各量の原単位の検証RMSEを正の尺度で割り、量間で等重み平均。未指定量は場の変換尺度を使用 |
| 検証領域 | 共通の `selection.masks` | 量名から0/1の入力名。有効な参照値のうち1の点を選定対象にする。指定した量は各検証ケースに有効点が必要 |
| 採用条件 | 共通の `selection.max_rmse`、`selection.max_residual` | 前者は量ごとの選定領域RMSE、後者は式ごとの全検証ケースでの最大絶対残差の上限。いずれも原単位。必須の式に評価点がなければ未達 |

例えば `"selection":{"masks":{"T":"wafer"},"scales":{"T":2},"max_rmse":{"T":0.5},"max_residual":{"initial":0.2}}` は、温度 [K] と初期温度の式 [K] を使う例。各ケースに0/1マップ `wafer` と単位 `1` を用意する。全有効域の誤差は `metrics`、追加マスク適用後は `selection_metrics` で確認する。

条件を満たす時点・候補から最小スコアを選ぶ。同点では先の検証時点、先に書いた候補を優先する。全候補が未達なら `selected` は `null`、`reference` は検討用の候補。候補別の `unmet` を確認する。既定の推論は停止し、調査目的でラベルを明示して復元できる。これは設計案の制約適合や実験での採用判断とは異なる。

## 保存と変更範囲

`model.json` の `inputs` に候補別の入力、順序、訓練統計、形状を保存し、重みと基底は各候補の `weights.npz` に保存する。旧形式の本体で保存した5方式も同じ `Predictor` から読み戻せる。変更した特徴の意味まで自動変換する機能はない。

格子を返す方式の追加は `models.py` の演算、方式一覧、固有の設定・構築が中心となる。分割・検証・候補選定は `training.py`、統計と物理単位への復元は `transforms.py`、物理式は `physics.py` に残す。新しい履歴や必要な入力が増えるときは、入力の生成・保存・復元範囲も再検討する。
