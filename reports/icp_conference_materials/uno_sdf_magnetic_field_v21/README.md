# Magnetic-specific SDF-UNO v21

## 結論

磁場に合わせた再学習により、未知の左右シフト2ケースの平均絶対磁場 L2 誤差は v18 の 84.6% から v21 の 66.7% へ改善した。一方、COMSOL が示す構造変化量に対する SDF-UNO の応答振幅は平均 2.0% に留まった。したがって、今回の v21 は「磁場振幅の近似改善」は示すが、「未知構造変化を COMSOL に沿って推論できる」という学会主張の根拠には採用できない。

## v21 で ni 用設定から変更した点

- 教師量: `ni` や直接 `|B|` ではなく、磁気エネルギー密度に比例する `min(|B|, 5 mT)^2`。
- 監督領域: 物理プラズマ領域 128,000 点ではなく、電磁場有効領域 248,000 点を含む全格子。
- 出力: `magnetic_energy` 専用の `spatial_refine` 出力グループ。
- 損失: 標準化した磁気エネルギーの MSE + 勾配 0.20 + 多尺度 0.10。
- 逆変換: `sqrt(max(predicted energy, 0) + (1e-6 mT)^2)`。
- 分割: 構造群単位。学習 48 群、検証 6 群、テスト 6 群。
- 学習: v20 の磁場重みから微調整、6 epoch、検証選択 epoch 4（0 始まり）。

新しい COMSOL 教師ケースは追加していない。左・基準・右の COMSOL 結果は、既に保存された MPH の独立評価にのみ使用した。

## 主要結果

| ケース | COMSOL との全電磁場 L2 | 強磁場上位10% L2 | 真の構造変化量 | 予測/真値の応答振幅比 | 差分方向 cosine |
|---|---:|---:|---:|---:|---:|
| 中央コイル -2.5 cm | 68.2% | 67.4% | 39.2% | 1.91% | 0.117 |
| 基準構造 | 64.9% | 62.5% | 0.0% | — | — |
| 中央コイル +2.5 cm | 65.3% | 61.2% | 38.3% | 2.02% | 0.162 |

同じ寸法入力で基準 COMSOL 場を再利用する「楽観的な無応答ベースライン」の L2 は、左 34.4%、右 39.6%。v21 は両ケースでこれを上回る誤差であり、逆転問題は解消していない。

## 図の読み方

1. `00_magnetic_truth_prediction_error`: 構造、COMSOL、SDF-UNO、誤差を同じ行で直接比較する主図。
2. `01_absolute_field_error`: 左右未知構造で、SDF-UNO と同一入力無応答ベースラインを比較。
3. `02_structure_response_magnitude`: 構造移動による磁場変化量。SDF-UNO がほぼ平坦であることを最も直接的に示す。
4. `03_structure_response_maps`: COMSOL と SDF-UNO の符号付き磁場差分の空間分布。
5. `04_training_history`: 構造ホールドアウト検証による学習履歴と選択 epoch。
6. `05_retraining_progress_and_remaining_gap`: v18–v21 の改善と、残る構造応答不足を一枚で整理。
7. `06_comsol_three_structure_comparison`: 左寄り・基準・右寄りの入力構造、COMSOL絶対磁場、基準からの符号付きCOMSOL差分を直接比較。

学会で現状を説明するなら `05` を判断図、`00` と `02` を根拠図として使える。ただし優位性を主張するスライドには使わない。

## 再現

```powershell
.venv-torch\Scripts\python.exe experiments\conference\scripts\run_icp_uno_sdf_magnetic_field_v21.py --stage full --epochs 6
.venv-torch\Scripts\python.exe experiments\conference\scripts\evaluate_icp_uno_sdf_magnetic_field_v18.py --run-dir runs\icp_sdf_magnetic_field_v21\full --dataset-root data\derived_icp_sdf_magnetic_field_v21 --target-key B2_mT2_clip25 --prediction-mode energy_square --out-dir reports\icp_conference_materials\uno_sdf_magnetic_field_v21
.venv-torch\Scripts\python.exe experiments\conference\scripts\plot_icp_uno_magnetic_retraining_summary_v21.py
```

本体ソースは変更せず、コード、データ、設定、run、図をすべて実験用 v21 パスへ分離した。
