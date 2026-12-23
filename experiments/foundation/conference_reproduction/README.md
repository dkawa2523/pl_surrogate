# GEC-CCP 学会採用条件の再学習と照合

GEC-CCP の固定した8方式を学会採用値と照合する実験です。設定 seed は412、補間の実効 seed は413です。学習54件、検証11件、テスト13件の所属と順序は [input_reference.json](input_reference.json) の `membership` に従います。これは既知の13件の回帰確認です。19方式・3規模・3 seed の補間／外挿比較とは集計を分けます。

## 現行ソースでの実行

リポジトリのルートで、[導入済みの Torch 環境](../../../README_mainline.md)を使用します。`configs/seed_412/n78/` にある `models`、`eval_protocol`、`eval.save_test_predictions` を読む現行の `fit` をモデルごとに実行します。出力先は新規または空のディレクトリです。

```powershell
$python = ".\.venv-torch\Scripts\python.exe"
$base = "runs/rebuild_20261221/production/foundation/conference_fixed"
& $python experiments/foundation/run_conference_reproduction.py --output-root $base
```

各 `<model>/execution_source/` に実行するパッケージ本体と入力・解決済み設定を保存します。データは外部参照です。`execution.json` は実際の起動コマンド、所要時間、終了状態、ソースの検査結果を、`execution.log` はプロセスの出力を記録します。実行環境の観測は別プロセスで行い、学習プロセスには `NVIDIA_TF32_OVERRIDE=0` を渡します。

[リクエスト](requests/ffno.yaml)は各方式の `models/<model>/eval_protocol/interp/checkpoints` を選び、実際の保留13件の条件と必要な構造を渡します。`predict` で保存モデルを再使用し、`evaluate` で学習時の保存済みテスト対を再集計し、`plot` で再推論結果を描画します。

```powershell
$env:NVIDIA_TF32_OVERRIDE = "0"
$models = "global_resmlp","global_densemlp","unet","unetpp","fno","ffno","cno","deeponet_pod"
foreach ($model in $models) {
    $request = "experiments/foundation/conference_reproduction/requests/$model.yaml"
    foreach ($operation in "predict","evaluate","plot") {
        & $python -m plasma_surrogate $operation --config $request
        if ($LASTEXITCODE -ne 0) { throw "$operation failed for $model" }
    }
}
& $python experiments/foundation/verify_conference_reproduction.py --run-root $base
```

再実行で `$base` を `runs/conference_repeat` にする場合、各リクエストの `run_dir` も YAML から見た `../../../../runs/conference_repeat/<model>` に変更します。部分確認は学習と照合の双方に `--models ffno` 等を付け、上のループも同じ方式だけにします。部分確認の状態は `partial` です。

## 照合と過去の参照

照合スクリプトは生の教師 NPZ、ケースごとの領域、物理座標から NumPy で独立に計算します。`rz_linear` は `r_coords.npy` と `z_coords.npy` の m 単位を使い、`solid_proximity` の z-score を含む特徴変換は元実行の学習適合値と照合します。採用値と元のケース別値はハッシュで照合します。

- 各ケースの plasma RMSE を対応する真値 RMS で割り、13ケースの算術平均を百分率で報告します。8方式×4物性の全32値が採用値の1.05倍以下なら合格です。
- 全評価点をまとめた pooled RMSE は `leaderboard.csv` と再評価値に照らします。再推論した物理場の相対 L2 差は保存済み予測に対して 2×10⁻⁶ 未満を求め、座標・領域・単位も確認します。
- 学習集合のセル別平均場、ケース別値、p90、最悪ケース、物理座標の勾配誤差、真値ピークで正規化した誤差と ±10% の色範囲を超えた割合を併記します。

結果は `$base/verification/` の `summary.json`、`macro_metrics.csv`、`case_metrics.csv` と図で確認できます。精度条件が未達なら照合コマンドは非ゼロで終了します。テスト値を使った再選択は行いません。

2026-11-22 の [旧照合記録](../../../runs/foundation_redesign_20261122/conference/verification/summary.json)と `input_reference.json` 内の `output_dir` は当時の記録です。その8実行はソースハッシュのみで本体を保存しておらず、完全な再現性は保証できません。今回の再学習は現行方式の数値を測るためのものです。U-Net の3候補比較は[別手順](../unet_comparison/README.md)を参照してください。
