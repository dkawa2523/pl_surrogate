# Validation Report

## Overall Assessment: Share with caveats

旧版の再評価結果とv43データ品質は再現・再走査済みであり、正式学習計画は実行可能である。SDF優位性そのものはまだ未検証であり、G4最終評価とCOMSOL regretが完了するまでは計画・事前登録として共有する。

## Methodology Review

- 保存checkpointからv38、v39A/B、v40-P、v40-G、v41-K1/CVJを3 seedで再推論した。
- 出力は隔離し、元レポートおよび本体コードへ書き戻していない。
- 共通のrelative L2、response gain、direction cosineを別スクリプトで再計算した。
- 旧保存配列と隔離再推論配列の共通keyを全比較した。
- v43 ignited compact dataset 598件を全件再読込し、schema、grid、split、finite、field/structure payloadを再検査した。

## Issues Found

1. **High — old height cases are not a pristine final test.** 過去の開発で反復観察しており、architecture選択の最終根拠にはできない。今回の用途は旧処理効果の再現確認に限定する。
2. **High — exact encoding is not predictive validation.** SDFの100% exact encoding coverageは構造を入力できることを示すが、COMSOL応答を正しく学習した保証ではない。
3. **Medium — current Dimension means a restricted manifold.** 18.3%という値は現行の等間隔・同一高さ・同一寸法parameterizationについての値であり、明示per-coil dimension set一般の限界ではない。このためD1対照を計画へ追加した。
4. **Low — v43 QA has one expected warning.** `design_metadata=600` と `index_ignited=598` の差はoff-state候補2件の意図的別扱いであり、欠損ではない。

## Calculation Spot-Checks

- v38–v41 six report arrays: maximum absolute numeric difference = 0; non-numeric arrays exact。
- v38 mean response gain: 0.4288、再計算一致。
- v40-G mean Mild/Strong L2: 2.3571%、再計算一致。
- exact geometry coverage: Dimension 22/120 = 18.33%、SDF 120/120 = 100%。
- v43 ignited compact: 598/598 read successfully、failure 0、split leakage 0。

## Visualization Review

- coverage chartは0始まりの割合軸で、projectionをexactとして数えていない。
- response gain chartは1.0を理想値として本文で定義した。
- L2 chartはgainと分離し、絶対精度だけで構造応答を判断しない構成にした。
- portable HTMLはvalidation/packageに合格した。Chromiumが見つからずbrowser QAは`structural_only`で、semantic chart tableは保持されている。

## Required Caveats for Stakeholders

- 現時点で確定しているのは、現行Dimension manifoldよりSDFのexact記述範囲が広いことと、過去版の相対順位が再現することである。
- SDF-FがD1より高精度か、構造最適化で低regretかは未確定である。
- 最終主張はG4を一度だけ評価し、COMSOL再解析後のDmaxとregretで確定する。

