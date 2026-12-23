# ICP UNO：実データ中心の比較図 v2

模式説明ではなく、学習結果・現行最適化結果・モデル別入力支持範囲を数値と空間分布で示す比較案です。
既存の学習・最適化本体には変更を加えず、完了済み成果物を読み取って作図しています。

| ID | 図 | 直接示す量 |
|---|---|---|
| 01 | [UNO holdout error distributions](01_holdout_error_distributions.png) | 36 holdout cases × 4 fieldsのphysical relative L2 error |
| 02 | [Current optimized UNO results](02_current_optimized_profiles.png) | 現行最適化候補のnormalized Bohm fluxとDmax |
| 03 | [Model-input PCA](03_model_input_pca.png) | train fit PCA上のtrain/test/current候補 |
| 04 | [Training-support distance](04_training_support_distance.png) | 最近傍train距離 ÷ train leave-one-out p95 |
| 05 | [SDF spatial nearest-train comparison](05_sdf_spatial_nearest_train.png) | SDF境界近接場の候補・最近傍train・絶対差 |

## 解釈

- 図01は構造holdout 36ケースに対する実際の予測誤差です。
- 図02は現行最適化ケースのサロゲート予測結果です。探索予算が異なるため、モデル優劣の公平比較ではありません。
- 図03のPCAは可視化専用です。2次元包絡の内外だけで内挿／外挿を判定しません。
- 図04はPCAではなく、各モデルの幾何入力全体で計算した最近傍距離です。1.0はtrain leave-one-out距離の95%点です。
- 図05はSDF空間の実際の局所差を示します。モデル内部特徴やICP誤差ではありません。

## 再生成

```powershell
$env:PYTHONPATH='src'
.\.venv-torch\Scripts\python.exe experiments\conference\scripts\plot_icp_uno_data_driven_comparison_v2.py
```
