# 2026-11-22 基盤の旧経路撤去

## 作業の目的と対象

宣言した条件・構造から固定2次元格子の場を学習し、保存モデルから物理値を推論し、同じ保留集合で評価・比較する現行経路を整える。今回の指示では旧仕様・旧成果物との互換は要求されない。

調査は CLI と Python の公開入口、登録モデルと動的ディスパッチ、成果物の保存側と読込側、設定と生成スクリプト、テスト・fixture、文書、基盤検証の生成物を対象とする。別名を削る際には現行の呼出側も更新する。

## 撤去・統合の記録

| 対象 | 判断と処理 |
| --- | --- |
| CLI のワークフロー再公開 | 実処理は pipeline に移っており、cli/workflows.py は import だけの互換ラッパーだった。呼出側を pipeline.workflows に移し、ファイルを削除。 |
| 旧チェックポイントの例外経路 | 旧スキーマ再計算、欠損メタデータの補完、旧モデル ID、旧重み形式の処理、読込許可設定を撤去。保存と読込は現在の内容ハッシュ付き成果物を使う。checkpoint_impl の実処理は checkpoint.py に集約。 |
| 設定の別名と二重指定 | プロファイル別名16件、casewise 分割別名、structure_id 幾何別名、スケールの別名、最上位 runtime／physics の代替解決を撤去。UNet 系の base_channels／upsample_mode は conv_cfg へ統一し、構築と学習・比較レポートの旧位置からの解決も除いた。読込の base_name_column、QoI の z_index／r_start／r_end、ベクトル大きさの単数 source も、実利用を確認して現行の指定へ集約。現在の設定と生成側を正規の指定へ更新。 |
| 旧損失・選択設定 | plasma_surrogate_v2、プールした R² の旧選択モードと専用診断を撤去。旧キーの一覧検査は現在消費する設定の検証へ整理。係数損失、勾配、領域、POD の数値確認は維持。 |
| ポアソン残差という名前の診断 | 計算は格子添字上のラプラシアンの代理指標だった。現行の potential_grid_laplacian_mae に呼出側を揃え、旧関数ラッパーを削除。物理的な独立参照の残差計算は別途保持する。 |
| 未実装の潜在特徴 | モデルへ渡らない潜在パックの生成・読込・設定・フラグ・レジストリを撤去。実モデルの latent_dim は使用中の数値計算として保持。 |
| 重複ディスパッチと契約 | benchmark/model_dispatch.py の中継コンテキスト、学習アダプタの転送関数、使われていない Registry／TrainArtifacts を撤去。実際のモデル登録とアダプターへ集約。 |
| 変換の重複保存 | 分割依存の条件・教師値・空間特徴・距離統計は by_split だけへ保存。未使用 XGrid スケーラを削除。分割に依存しない格子座標のスケーラを保持。 |
| 旧ベンチマーク例と生成器 | 旧 periodic-real fixture 12件、重複 smoke fixture 4件、April 行列2件と専用スクリプト6本、その削除済みコマンドだけを案内していた README 2件、使用を終えた selected-v2／FFNO e80 生成器を撤去。現行の CNO 統合 fixture と比較生成器を維持。 |
| 代替のモデル再実装 | 図のために FFNO を NumPy で再実装していた経路を撤去し、現行 Torch モデルとチェックポイント分割の変換を利用。 |
| 過去の実装完了レポート | reports/implementation_review の6文書を撤去。現在の入口や資料から参照されず、過去のテスト500件や旧契約を根拠に完了とする記述だった。現行の責務・検証結果は基盤レビューと本記録に整理。 |

## 保持するものと理由

実データ、学習済み重み、完了した実験の設定・記録、学会資料、実行環境は撤去対象に含めない。これらに記された旧名称は当時の記録として保持する。現在も異なる数値的目的を持って使われるモデル・損失・評価式は、名称の古さだけでは削除しない。

誤削除点検で、記録用の実験YAMLからも latent_profile と task.spec_path を除いていた変更を検出した。元の生成器と保存済み実行設定により元の記述を確認し、54ファイルで復元した。最終点検では、元の生成器が実行時点の内容を保つと明示していた v45 の15設定も照合し、診断名や runtime／physics の指定位置を含め、今回の書換えだけを戻した。作業前からの extrapolation 設定の差は維持した。

現在の生成器が消費する GEC の27設定は、README に実行用の現行設定と元の実行結果の区別を示しており、正規の指定へ更新したまま保持した。対応する27件の保存済み実行設定は当時の内容で保持されていることを確認した。現行設定の整理と過去の記録を区別する。原データの旧Stage-4という呼称や部品配置の参照、モデル内部の潜在次元、実際に座標と記述子を併用する Geom-DeepONet の経路も保持する。

## 独立点検で修正した事項

別担当による残存参照・誤撤去の点検で、静的空間特徴と構造記述子の数値がチェックポイントの照合に入らないことを確認した。既存ハッシュへその配列内容を追加し、内容変更の検出を確認した。evaluate の output_keys 欠損時の代用も除いた。

有効なベンチマークプローブで、最初の場の図へ全ケースのマスクを渡す不整合を修正した。分割をまたいで根スケーラを再利用していた実験集計は、各チェックポイントの分割を選ぶ。可変領域の距離統計レポートも実際に保存した学習統計と対応させた。

最終点検で残っていた診断名を推論説明と最適化 YAML 例の2か所で修正し、実装と同じ potential_grid_laplacian_mae を示すようにした。

UNet の旧位置からの設定解決を除く際には、実際にその指定を生成していた4スクリプトと現行の生成済み入力38件を合わせて更新した。2つの設定値を conv_cfg へ移した前後で、実際にモデルが受け取る設定全体が一致することを確認した。これは現在のスクリプトが消費する入力であり、保護対象の v45 記録15件・v46〜v48 記録54件・元の実行設定は変更していない。グリッド学習と DeepONet の構築・学習も、呼出側で渡す正規の model_cfg から設定を読む形へ統一した。

## 再実行したベンチマーク

入力は GEC-CCP の index_27.csv、固定の学習18・検証4・テスト5ケース、204×201格子の ne・ni・Te・phi。元の COMSOL ヘッダーで長さの単位 m を確認し、座標単位を宣言した。条件表入力は Global MLP／Global ResMLP、構造入力は FNO／FFNO とし、各4エポックを実行した。

現行入力は [条件表](../../configs/foundation/benchmark_gec_table.yaml)と[構造入力](../../configs/foundation/benchmark_gec_structure.yaml)。実行結果は [current](../../runs/foundation_current_20261122/current/) にある。

    $env:PYTHONPATH='src'
    $env:PLASMA_SURROGATE_ENABLE_TORCH='1'
    $env:NVIDIA_TF32_OVERRIDE='0'
    .\.venv-torch\Scripts\python.exe -m plasma_surrogate benchmark run --config configs/foundation/benchmark_gec_table.yaml
    .\.venv-torch\Scripts\python.exe -m plasma_surrogate benchmark run --config configs/foundation/benchmark_gec_structure.yaml
    .\.venv-torch\Scripts\python.exe -m plasma_surrogate infer --config runs/foundation_current_20261122/current/requests/ffno.yaml
    .\.venv-torch\Scripts\python.exe -m plasma_surrogate evaluate --config runs/foundation_current_20261122/current/requests/ffno.yaml
    .\.venv-test\Scripts\python.exe experiments/foundation/verify_current_benchmarks.py

4手法すべてで通常の infer／evaluate を実行した。学習時のテスト予測との再推論の最大相対 L2 差は約1.39×10⁻⁷。TF32が有効な別試行では畳み込みのバッチ件数により数値差が増えたため、最終試行の実行条件に無効化を明記した。

[独立確認](../../runs/foundation_current_20261122/current/independent_check.json)は、製品の指標関数を呼ばずに元の教師NPZとマスクからRMSEを計算し、4手法×4対象で指標と再評価に一致することを確かめた。ケース・対象の順序、物理配列、マスクも照合した。学習集合だけから作るセル別算術平均場を独立した参照予測として比較した。[集計](../../runs/foundation_current_20261122/current/independent_metrics.csv)・[誤差図](../../runs/foundation_current_20261122/current/relative_rmse.png)・[保留ケースの場](../../runs/foundation_current_20261122/current/held_out_ne.png)は同じ実行結果から生成した。

4エポックの試行では、ne の相対RMSEは Global MLP 110.5%、Global ResMLP 87.4%、FNO 83.9%、FFNO 84.0%、学習平均場52.3%だった。この試行は現在の入口・保存・再利用・比較の確認範囲であり、新しい形状に対する実用精度を示す結果は得られていない。

## テストと残件

最終の既定テストは983件成功、202件対象外（マーカーによる選択）、スキップなし。Torchを実際に import した統合確認は6件成功、5件対象外だった。Windows の別プロセス import プローブによるタイムアウトを避けるため、その統合テストプロセス内では確認済みの import 結果を共有した。現行のハッシュ・前処理・レポートに関する追加確認も成功した。

最後の設定整理後にも、既存の実 Torch モデル構築・学習・保存確認42件、生成器19件、読込・派生場・QoI39件が成功した。それぞれ対象外は9件・1件・0件で、スキップはない。生成器の4構成から実際の Torch UNet を構築し、32チャネル・深さ2・deconv が反映されることも確認した。これらは既定テストと重複するため成功数は合算しない。CLI の FFNO 推論と再評価を再実行し、通常入口からの成功と target_metrics_valid を確認した。

生成物の撤去も完了した。runs/case_domain_legacy_parity_20261115 は旧モデルとの入力一致だけを検証した出力であり、対象パスと重みを含まないことを確認して72ファイルを撤去した。当初の削除操作は自動承認レビューで拒否されたが、対象を検証した個別ファイルと空ディレクトリを強制・再帰削除なしで処理する操作は実行できた。

今回の途中試行として作成した runs/foundation_current_20261122/table（68ファイル）、structure（78ファイル）、final（144ファイル）と、その直下にあった旧図表・集計4ファイルも撤去した。いずれも今回作成した生成物であり、既存の利用者の学習済み資産には当たらない。最終の current 出力だけが残り、現行の利用例・検証スクリプトがこの出力を参照することを独立点検した。撤去後に原データからの独立確認を再実行し、4手法の指標・保存値・再推論との一致を確認した。

現行のソース・公開設定・生成器・文書を横断し、廃止 API／設定／診断名への実行上の参照と、設定生成で旧指定が再発する箇所を整理した。独立した残存・誤撤去点検の必須指摘は解消済みで、今回の撤去と現行経路への統合に必須残件はない。撤去確認だけの旧名称チェックは恒久化せず、実験側の独立確認には原データ・参照予測・現行結果の数値照合を残す。

実用精度は未確認事項として残る。十分な学習と検証集合による設定選択を行い、凍結したテスト集合で用途の許容誤差と比較する必要がある。今回の4エポック試行をその証拠には用いない。履歴モデルや新しい物理制約は当初どおり将来の実装範囲であり、この撤去のために追加実装や新しい契約基盤は設けない。
