# 最新 Formal SDF / E1：4構造 COMSOL 評価

## 結論

E1 は「シンプル不等間隔」と「中央コイルのサイズ変更」で Formal SDF を明確に改善した一方、「中央コイル高さ変更」では一貫して悪化した。したがって、現時点の E1 は Formal SDF の全面的な後継ではなく、構造応答の学習が構造族ごとに偏っている単一 seed の中間モデルと評価する。

- 不等間隔では、`ni` 誤差が Formal SDF の 8.81% から E1 の 1.95% に低下し、基準構造からの `ni` 応答差分誤差も 51.54% から 11.44% に低下した。
- サイズ変更では、`ni` 誤差が 1.99% から 1.35%、Bohm プロファイル誤差が 6.50% から 2.16% に低下した。
- 高さ変更では、`ni` 誤差が 1.26% から 2.83%、Bohm プロファイル誤差が 4.22% から 7.43% に悪化した。
- 固定 75 未知構造全体でも、E1 は `ni` 中央値を 7.10% から 6.47% にわずかに改善したが、`ni` p90 は 32.44% から 37.48%、Bohm 中央値は 8.34% から 10.08%、Bohm p90 は 32.08% から 38.32% に悪化した。

## 最新の完了学習ケース

比較対象は、同じ 957 ケース、固定 split、200 epoch、seed 1237 の完了チェックポイントである。Formal SDF は v48 が参照する v47 の完全一致 E0 control、E1 は v48 で最新の完了ランである。

| 項目 | Formal SDF (E0) | E1 causal EM |
|---|---|---|
| 完了ラン | `v47/formal_200epoch/formal_sdf/seed_1237` | `v48/final/E1_causal_em/seed_1237` |
| 学習 / validation / test | 685 / 136 / 136 | 685 / 136 / 136 |
| 学習ケース内訳 | legacy 287 + v43 structure 398 | 同一 |
| 学習予算 | 200 epoch | 200 epoch |
| 選択 epoch | 152 | 172 |
| 構造入力 | union SDF + source map | union SDF + source map + 6 coil SDF + unit-current vacuum Aphi/Br/Bz/Bmag |
| 出力 | ne, ni, Te, phi | ne, ni, Te, phi |
| E1 固有の学習 | — | Aphi/Pabs の補助教師付き bottleneck |

E1 の seed 411 / 823 は未完了であり、3-seed 優越性はまだ判定できない。

## 4構造評価

基準は固定 test ケース `case_g023_op03`（`pp=1467.423`, `pp0=0.05646`）。3つの介入は、同じ運転条件のまま中央コイルだけを変更した既存 COMSOL 6.4 `std2 / Study 2: Optimization` の検証結果である。

| 構造 | 変更 | Formal `ni` | E1 `ni` | Formal Bohm | E1 Bohm | 判定 |
|---|---|---:|---:|---:|---:|---|
| 00 / 基準 | 変更なし | 0.96% | 0.94% | 5.14% | 2.41% | E1 は Bohm を改善 |
| シンプル不等間隔 | 中央コイルを半径方向 +2.5 cm | 8.81% | 1.95% | 6.09% | 4.71% | E1 が明確に良い |
| サイズ違い | 中央コイル幅・高さを 1.6 倍 | 1.99% | 1.35% | 6.50% | 2.16% | E1 が良い |
| コイル高さ違い | 中央コイルを軸方向 +1.5 cm | 1.26% | 2.83% | 4.22% | 7.43% | Formal SDF が良い |

絶対場誤差だけでなく、基準からの変化量も確認した。不等間隔の `ni` 応答では E1 の方向 cosine が 0.995、gain が 0.932 で、Formal SDF の 0.977 / 0.508 より応答方向と振幅の両方が改善している。サイズ変更は E1 の方向 cosine が 0.878 まで上がるが gain は 0.550 で過小応答、高さ変更は E1 の `ni` 差分誤差が 62.28% と Formal SDF の 31.90% より悪い。

## 評価図

- [00：4構造のコイル配置、COMSOL、Formal SDF、E1、誤差場](00_formal_sdf_e1_four_structure_ni_fields.png)
- [01：4構造の wafer Bohm-flux profile](01_formal_sdf_e1_bohm_profiles.png)
- [02：構造別の `ni` / Bohm 絶対誤差](02_formal_sdf_e1_case_errors.png)
- [03：基準構造に対する応答方向と応答 gain](03_formal_sdf_e1_response_fidelity.png)
- [04：最新完了ランの学習履歴と checkpoint 選択](04_formal_sdf_e1_learning_history.png)

各図には同名の SVG 版もある。数値表は `case_metrics.csv` と `response_metrics.csv`、全推論配列は `evaluation_arrays.npz` に保存した。

## 推奨判断

1. 現時点では E1 単独を採用せず、Formal SDF と E1 の不一致を構造外挿リスクとして扱う。
2. 不等間隔・サイズ探索では E1 を有望候補として使えるが、高さ方向の提案は Formal SDF 併記と COMSOL 再検証を必須にする。
3. E1 seed 411 / 823 を完了し、固定 75 未知構造の中央値だけでなく p90 と構造族別の paired response を合否基準にする。
4. 次段 E2 では高さ変更を含む matched structural-response loss と tail/CVaR を優先し、E1 の高さ方向の過応答を抑える。

## 検証と限界

- 基準構造の再構成 SDF と vacuum-field 入力は保存入力に対して最大絶対差 0。
- 保存済み標準評価との基準ケース誤差差は最大 `2.26e-8` percentage point。
- COMSOL Bohm profile の独立再計算差は最大相対 `1.46e-7`、全 truth / prediction 配列は finite。
- 3つの構造介入は学習 support 外の点評価であり、周辺設計空間の性能保証ではない。
- E1 は入力表現だけでなく補助 EM 教師も追加しているため、これはモデル設計比較であって表現だけの因果効果ではない。
- COMSOL truth は既存結果を再利用しており、この評価では新規 COMSOL solve を実行していない。
