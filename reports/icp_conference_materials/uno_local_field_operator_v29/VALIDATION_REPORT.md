# 局所場SDF演算子 v29 検証報告

## 判定

**有望。ただし左寄せの応答振幅は完全合格ではない。**

全空間場と位置を保持する構成により、従来モデルで崩れていた左寄せ・右寄せの両方でCOMSOL分布へ近づいた。外部3ケースすべてでR2 v25より低誤差となり、変化方向も正しく復元した。一方、左寄せの変化量はCOMSOLの75.3%で、事前基準0.8以上にわずかに届いていない。

## 評価設定

- 評価日: 2026-08-26 JST
- 教師データ: 既存359ケースのみ
- 分割: structure単位 train 287 / validation 36 / test 36
- 追加COMSOL教師: 0ケース
- seed: 411, 823, 1237
- 学習: 180 epoch、batch 48、AdamW、初期学習率8e-4
- モデル選択: 既存validationのBohm-profile相対L2誤差のみ
- 外部COMSOL: 学習・モデル選択完了後に一度だけ評価

実行コマンド:

```powershell
.\.venv-torch\Scripts\python.exe experiments\conference\scripts\run_icp_local_field_operator_v29.py --stage train --seeds 411,823,1237 --epochs 180 --patience 32 --batch-size 48 --learning-rate 0.0008
.\.venv-torch\Scripts\python.exe experiments\conference\scripts\run_icp_local_field_operator_v29.py --stage internal --seeds 411,823,1237 --batch-size 64
.\.venv-torch\Scripts\python.exe experiments\conference\scripts\run_icp_local_field_operator_v29.py --stage external --seeds 411,823,1237
```

## 実装した変更

1. 各コイルのSDF・maskを共有CNNで処理し、空間位置を残したままpermutation-invariantに集約した。
2. 真空場、複素Aphi、Pabsを44×60の全空間場として扱い、PCA潜在表現を使わなかった。
3. ni/TeヘッドへPabsだけでなく、複素Aphi、真空場、局所コイル特徴を渡した。
4. Aphi・Pabsでは値に加えて空間勾配を教師とするSobolev型損失を使った。
5. Aphi、Pabs、ni/Te、Bohmの4損失は学習可能な不確実性重みで統合した。

## 内部holdout

| seed | validation L2 (%) | test L2 (%) | test p90 (%) |
|---:|---:|---:|---:|
| 411 | 1.979 | 1.469 | 2.618 |
| 823 | 1.948 | 1.304 | 2.471 |
| 1237 | 2.060 | 1.498 | 2.663 |

test平均は **1.424%**。R2 v25の3 seed test平均3.375%より低い。

## ロック済み外部COMSOL比較

| モデル | 左寄せ (%) | 等間隔 (%) | 右寄せ (%) |
|---|---:|---:|---:|
| Dimension-UNO | 8.93 | 1.44 | 13.97 |
| SDF-UNO v14 | 12.06 | 2.74 | 7.95 |
| R2 v25 | 9.33 | 1.87 | 5.88 |
| Strict v27 | 13.00 | 4.53 | 4.13 |
| **局所場SDF v29** | **3.25** | **1.23** | **3.05** |

seed別の外部3ケース平均は2.40%、2.90%、2.75%。左寄せも全seedで3.32～3.77%であり、単一seedだけの改善ではない。

## 構造応答の妥当性

| ケース | 変化量比（推論/COMSOL） | 変化方向cos | 判定 |
|---|---:|---:|---|
| 左寄せ | 0.753 | 0.986 | 方向は合格、振幅は未達 |
| 右寄せ | 0.815 | 0.993 | 合格 |

左右の推論変化ベクトル間cosは-0.950で、COMSOLの-0.948と整合する。従来の「左右を同じ方向へ平坦化する」問題は大幅に解消した。

## 残る制約

- v29は局所座標・全空間場という設計仮説の検証モデルであり、まだ微分可能Maxwell/輸送PDEソルバではない。
- Maxwell残差、境界条件残差、電力収支は未実装・未評価。
- 左寄せ変化量が約25%不足しているため、学会で「完全に未知構造を解ける」とは主張しない。
- 外部結果を確認した後の再学習・ハイパーパラメータ調整は行っていない。

## 次の実装判断

次に追加すべきなのはデータ増量や単純なepoch追加ではなく、v29の位置保持構造を維持したまま、Aphi/E/JのMaxwell残差と電力収支を制約として入れることである。今回の結果は、その開発方向へ進む根拠として十分だが、最終モデルの証明ではない。
