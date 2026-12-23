# 基盤全体の再構成・実行記録

## ゴールと対象

宣言した入力と予測対象から学習し、保存モデルで推論し、同条件で比較し、結果の由来を確認して再利用できる基盤を整える。全主要領域と独立した利用経路を対象とした。既存の415件の追跡対象変更を引き継ぎ、実データ・学習済み資産・完了済み実験記録・環境を保持する。

現在の数値表現は固定2次元格子である。条件表、共有／ケース別の空間入力、構造記述子、時刻・位相スナップショットを扱う。履歴を使う時系列モデルと新しい物理制約は将来範囲とし、未実装の共通計算・プラグイン・診断基盤を増やさない。

精度確認は学会採用8モデル、seed412、同一Train54/Validation11/Test13で行う。物理値・各ケースのplasma領域から計算するcase-macro relative RMSEについて、モデル別・対象別の32値が採用値の1.05倍以下という合意を維持する。結果を見て許容差やテスト集合を変更しない。

## 主要領域と利用経路

| 領域・入口 | 調査 | 改修後の実行・根拠 | 確認の限界 |
| --- | --- | --- | --- |
| CLI・公開設定・モデル選択 | 全入口と登録を確認 | models、audit、feature、preprocess、train、infer、evaluate、viz、pipeline、benchmark run/sweep。別CWDと独立利用者レビューも実行 | 必要なデータ・依存を備えた現行経路 |
| data・audit | synthetic／CSV+NPZと参照先を確認 | 物理値条件、明示したdataset.type、教師の形状・dtype・有限値件数。点検で特徴を生成しない | raw監査だけでは評価領域を選ばない。非有限値はneeds_review、領域内妥当性は前処理が判断 |
| features・preprocess | 順序・領域・変換・分割・保存を確認 | 任意の明示チャンネル、単位付きcase_input_fields、固定／変動領域、学習集合だけの適合を数値照合 | 入力場は予測時に取得可能なものを利用者が宣言 |
| models・train | 全モデル登録・構築・4学習レーン・保存復元を確認 | 実TorchモデルとNumPy GlobalMLPの学習・保存・復元。単独学習と比較で予測・適合分割一致を確認 | すべての装置での精度を保証するものではない |
| infer・Python再利用 | scalar／batch／CSV／構造／軸／集約を確認 | from_run、CLI、Python保存→CLIviz、同条件の各入力形式で物理値一致、per-case override、窓の適用外理由を確認 | 窓集約はsnapshot予測の集約であり履歴モデルではない |
| optimize・実験側同化 | backendと結果・呼出側を確認 | random／CSV／Optuna／two-stage、最良候補の再推論、可行解なしと失敗、GEC同化の既存確認 | 装置固有同化はexperiments側。探索結果の高忠実度検証は利用側の判断 |
| eval・ケース差分・空間指標 | 原教師・領域・集計・定義不能を確認 | 独立RMSE、相対値・勾配・ピーク・ケース差分、領域外NaN不変、領域内NaN無効、ゼロ参照の理由と件数 | 任意指標の欠損を主要指標の成功と同一視しない |
| benchmark・sweep | 比較・選択・共通学習・状態を確認 | 検証集合だけで2候補を選びlocked run。必要なR²が定義不能な実CSV例でbenchmark／sweep／共有runnerの非ゼロ終了を確認 | 複数単位の対象では主要指標を明示 |
| viz・結果読込 | 保存結果と実ケースの対応を確認 | standalone、benchmark、実ICPから描画。保存ケースの座標・領域・単位を利用。画像も目視確認 | 機器固有の論文図・探索図はreports／experiments |
| 既存物理・境界・連成 | 数値の定義・適用範囲・勾配を確認 | 解析参照、有限差分、実Torch、連成CLI、保存復元。未実装のphi依存NumPy勾配は要求時に理由付きエラー | 新PDEや物理制約は今回実装しない。格子添字上の正則化・代理指標を物理量と称さない |
| scripts・external_tools・experiments・reports | 生成器、現行レシピ、記録の所有者を確認 | 現行生成器を共通YAML読書きへ統一。学会の有効な特徴正規化を再生成で保持。過去の記録は保持 | 外部教師が存在しない2テンプレートは実学習未実行 |
| テスト・診断・契約・文書 | 実装固定・重複・旧経路を確認 | 公開入口の値・失敗・再利用の確認へ更新。実Torchと任意依存を実行。READMEとdocs00–07、AGENTSを更新 | 実行結果は下記のログを参照。作成だけの確認を合格数へ含めない |

## 再構成した境界

- `core/config.py` がYAMLの宣言元を基準にパスを扱う。dataset内部の参照はdataset.root、checkpointはrun_dirを所有者とする。warm-startと固定分割ファイルもYAML基準へ揃えた。追加42設定の参照先が同じ絶対パスであることと実在を確認し、保護した78ファイルのSHAを維持した。記録は `runs/foundation_redesign_20261122/verification/config_external_paths.json`。
- 読込・監査・特徴生成を分離し、pipelineは読込済みコンテキストを再利用する。点検操作に幾何生成を混ぜない。条件値に合成例固有の[0,1]制限を適用しない。
- 前処理は順序付き入力・対象・適合済み変換・領域・分割を所有する。プロファイル名はレシピの由来であり、明示チャンネルや単位付き入力場を妨げる必須判定にしない。実際に領域を使わない全格子の表モデルは、架空のplasma領域や物性係数を要求しない。
- `train/execution.py::train_split` が分割1回分の準備・数値学習・物理値予測・保存を所有し、単独学習と比較から使う。入口ごとの約40項目の組立と保存の重複を除いた。
- `ModelSpec` に実装済みbackendと予測入力を置く。条件のみ／空間特徴／幾何コンテキストの受け渡しを明示し、内部TypeErrorを捕えて別署名へ再試行する処理を除いた。UNet名で異なるNumPy計算を返す代替実装と未使用のspatialhead_mlpを撤去し、実モデルで確認する。
- `infer/loading.py` と `InferenceEngine.from_run` が保存モデルの読込を所有する。pipelineを呼び戻さずにPythonから再利用できる。成果物の対象順、変換、重み、格子・参照幾何を検証し、学習時と同じ特徴生成を使う。
- 保存ケースの共通indexは実際の入力、軸・単位、対象、座標、ケース領域、物理場と診断への参照を持つ。CLIとPythonが同じ出力処理を使う。可視化はその保存結果を読む。
- 保存結果を結合する比較CLIも点検し、欠損を0点へ変える処理と異なる指標・条件の混在を除いた。現行の比較条件と、保持されていれば予測対の真値・領域を照合する。予測対がなければmetadataのみの確認であることを示す。元のfixtureが14件とも存在せず撤去済み形式を生成するext0520の旧実行ラッパーは撤去し、説明を通常CLIと保存比較へ置き換えた。生成済み入力・実験資産は保持した。
- 装置固有の同化は `experiments/gec_ccp/assimilation.py`、コイル生成・真空場は `experiments/icp_stage4/` へ移した。旧新二重ラッパーを残さず呼出側を更新した。

同区分のモデル追加ではModelSpec・モデル構築・固有保存を追加し、既存の学習／予測レーンを選ぶ。入力場追加では読込・宣言した格子と単位・前処理の順序と変換を更新する。別の数値表現が必要になったときだけ、その読込・表現・数値処理・指標を追加する。削減では登録・呼出側・生成設定・保存・例・文書・確認を一緒に整理する。未使用の汎用プラグイン層は追加していない。

## 独立レビューで修正した事項

利用者、実装構成、科学的妥当性を別の読取レビューで確認した。担当者の完了報告だけで整合を認定せず、指摘の元の再現例を独立に実行し直した。

- 利用者：Python scalar推論の軸mode／unit無視、nested設定の黙示無視、Python保存後にCLIvizが古いケースindexを読む問題を修正。独立した9ケース・改名対象・実時刻ms・幾何不要CSVを作り、実CLI train/infer、Python保存、無効要求、CLIvizまで再確認した。
- 実装：実backend表示、偽のUNet代替経路、warm-startのCWD依存、batch共通軸と構造の欠落、窓集約の適用外理由欠落、必要な主要指標の失敗伝搬を修正。20モデルの不適合backend拒否と実モデルの復元も確認した。
- 科学：領域外が連続性指標と正値診断へ混ざる処理、領域内非有限値の除外、ゼロ参照・ゼロ平均の擬似正常値、教師値を確認しない監査、phi依存境界作用を定数扱いする配列勾配を修正した。Bohmの寸法を持たない量は `bohm_flux_proxy` と明記し、対象ロールから解決する。

連続性指標のステンシルと定義不能の扱いが変わったため、明示したcompositeの定義を `composite_v3` とした。採用8モデルで明示しているspatial_huberの定義・ハッシュは変更していない。一定値・線形場でも使えるよう、単一対象の既定主要指標はその領域のRMSEとし、複数対象では指標を明示する。単位の違うRMSEを勝手に平均しない。形状保留のグループ独立と、入力場の内容独立も区別して記録する。

## 実行結果と精度

自己完結例は `configs/examples/table.yaml`、自分のCSV+NPZ例は `configs/examples/own_csv_npz.yaml` と `examples/create_temperature_dataset.py`。改修後の通常CLI pipelineを再実行した。解析式の生教師と逆変換後の値、保留RMSEを独立に照合した。小規模例の温度推論RMSEは約6.85Kであり、高精度の主張ではなく利用手順と数値の受け渡しの確認である。

別の実データでは `experiments/foundation/icp_public/` の36ケース・440×600格子をFFNOの1epochで学習し、12保留ケース、4対象、singleとCSV batch、evaluate、vizを実行した。`experiments/foundation/verify_icp_public.py` が原教師・領域・座標・ケース順・対象順からRMSEと推論再現を照合する。結果は `runs/foundation_redesign_20261122/icp_public/independent_check.json`。独立レビューは6種類の実構造が分割をまたがないことも確認した。座標単位未宣言なので物理長さの主張をせず、1epochから精度一般化も主張しない。

全8モデルの本学習・原データ照合は完了した。結果は各 `conference/verification_<model>/`、最終集約は `conference/verification/` に保存する。元参照のSHA、分割、学習集合だけの変換適合、raw真値・領域・座標、物理値RMSE、各ケース相対誤差、勾配、ピーク、p90・最悪ケース、保存モデル再推論を確認した。公開入口からの推論・再評価も8モデルで実行した。

### UNetの未達と再開条件

UNetのniは4.786725%で、学会採用4.053491%の1.05倍である4.256165%を超えた。他の3対象は許容差内である。未達の220epoch実行と指標を保持する。

保存manifestに記録されたベースソース `19f5fda027deff01240cec2fdf0291a4aedee523` はUNet構築前にseedを適用せず、作成後に値を記録するだけだった。現在は実効seed413（run seed412＋分割オフセット）を適用する。構造・入力・変換・optimizer・損失は一致し、epoch0から損失が異なる。したがって初期化条件が同一でなく、過去の記録には初期重み・乱数状態がない。またmanifestはgit_dirty=trueで、当時の変更ソース自体も保存されていない。実行ソースの完全一致も断定できない。これだけで初期化が差の唯一の原因、CUDAのせい、あるいは精度劣化が解決済みとはしない。

正しいseed適用を戻したり、テスト誤差でseedや設定を探索したり、合格基準を緩めたりしない。過去と同じ初期状態の再現には、当時の変更ソースの写しと未保存の初期重みか乱数状態が必要である。別の再現可能な学習設定を採用する場合は、検証集合だけで選ぶ新しい比較条件として合意し、最終テスト報告と区別する。根拠は `conference/verification_unet/causal_audit.{json,md}` に残す。

## 外部条件と将来範囲

- independent-coil-layoutの現行2テンプレート（dimension／union_sdf）は `data/outputs_icp_stage4_independent_coil_layout_v1_csv_npz` の教師・index・対応構造NPZが未提供のため、実学習をしていない。真のデータが揃い、入力の格子・条件・対象が対応した時点で通常CLIから再開する。既存の36ケースICP検証の代用と称さない。
- 履歴モデル・新物理制約は合意どおり将来範囲。必要な時刻・履歴・外力、対象・単位・係数・境界・離散化が決まってから、既存の境界へ接続する。
- 学会8モデルの精度合格と、基盤の実行・責務の整合は分ける。未達を成功へ丸めず、以下の最終実行ログと集約値へ反映する。

## 最終確認

全選択で1,282件が成功した（CPU、Torch・Optuna・benchmark_slowを含み、スキップなし）。実行ログは `runs/foundation_redesign_20261122/verification/pytest_all_current.txt`。その後のレビュー修正について、共有runnerの再実行時の失敗維持、batch共通構造パス、必要指標・入力単位メタデータの重点確認を追加実行した。最終の追加結果と本学習の集約値を以下に記した。作業中の失敗ログは最終成功ログと区別して残す。

### 本学習8モデルの確定結果

各値は13保留ケースのcase-macro相対RMSE [%]。合格判定は各対象の採用値×1.05であり、異なる物性を合算しない。

| モデル | ne | ni | Te | phi | 合格 |
| --- | ---: | ---: | ---: | ---: | ---: |
| global_resmlp | 4.6286 | 4.5847 | 6.5600 | 2.5375 | 4/4 |
| global_densemlp | 7.2610 | 7.1730 | 7.3428 | 4.3051 | 4/4 |
| unet | 4.4136 | 4.7867 | 3.7076 | 2.4074 | 3/4 |
| unetpp | 6.3862 | 6.7193 | 4.9171 | 3.4104 | 4/4 |
| fno | 2.6573 | 2.6100 | 3.9485 | 1.8737 | 4/4 |
| ffno | 1.8124 | 1.7971 | 2.5833 | 1.1718 | 4/4 |
| cno | 4.1503 | 4.0903 | 5.2225 | 2.4986 | 4/4 |
| deeponet_pod | 2.9447 | 2.5967 | 4.3701 | 1.5184 | 4/4 |

全8実行の学習・公開推論・再評価は完了した。独立した精度判定は **31/32合格、UNetのniが未達** で、統合checkerは意図どおり終了コード1を返した。原教師・領域・座標・単位・対象順・ケース順・学習内適合と掲載RMSEの一致を確認し、保存後の推論再現相対L2の最大は 1.01e-06。

[32指標と採用値・許容値](../../runs/foundation_redesign_20261122/conference/verification/macro_metrics.csv)、[ケース別・p90/最悪・勾配・ピークの元データ](../../runs/foundation_redesign_20261122/conference/verification/case_metrics.csv)、[独立照合の全記録](../../runs/foundation_redesign_20261122/conference/verification/summary.json)。

[モデル別の比較図](../../runs/foundation_redesign_20261122/conference/verification/macro_relative_rmse.png)と共通ケースの真値／予測／符号付き誤差図： [ne](../../runs/foundation_redesign_20261122/conference/verification/common_case_ne.png)、[ni](../../runs/foundation_redesign_20261122/conference/verification/common_case_ni.png)、[Te](../../runs/foundation_redesign_20261122/conference/verification/common_case_Te.png)、[phi](../../runs/foundation_redesign_20261122/conference/verification/common_case_phi.png)。図は物理座標・単位と共通の真値色範囲を使い、±10%の誤差色範囲外の割合を表示する。

この判定は学会採用値からの非劣化条件であり、全モデルの空間精度が十分という判定ではない。例えばGlobal DenseMLPはmacroで約7%かつ一部ケースで約20%に達する。最良のFFNOでも対象用途の許容誤差・保留範囲で採否を判断する。原データの平均場基準との比較、ケース別分布と境界付近の誤差を併記する。


### 保存結果の再利用と追加確認

現行の8モデルの成果物を `experiments/foundation/routes/compare.yaml` から再結合した。必要指標の妥当性、同じ13テストケース、4対象・物理単位・格子・領域・集計定義を確認し、8行すべてで現行の保存予測対を検証した。結果は `runs/foundation_redesign_20261122/conference/comparison/selected_models_comparison.csv`、条件と根拠は同じ場所の `comparison_conditions.json` に残す。内部のモデル重みや別モデルのスケーラhashの一致は要求しない。

独立レビュー後の重点実行は、必要な指標の失敗をCLI／sweep／再実行した共有runnerへ伝える確認と設定パスの確認33件、推論の既存確認115件、単位付きmaterial-fieldを使う公開経路1件が成功した。これらは全体1,282件と重複するため合算しない。ログは `verification/final_root_review_checks.txt`、`final_infer_metadata_checks.txt`、`input_unit_metadata.txt`。物理値条件・対象を改名したCSVを作る独立利用者レビューも、実CLI学習→推論→Python保存→CLIvizを通した。

1epochの予備FFNO出力は本学習と独立照合が揃ったため整理した。未達のUNet220epoch、過去の学習済み資産、実教師、採用図表と完了済み実験記録は保持している。


保存比較の最終確認は、実際の単一対象・全領域CSVと複数対象・plasma領域での公開benchmark→比較を含め19件成功した（専用unit17件との合計）。領域外の0／NaNはplasma評価の比較へ影響させず、領域内の教師変更と領域変更は検出する。最終コードでも8モデルの保存比較が成功した。証跡は `verification/comparison_checks.json` と `conference/comparison/comparison_conditions.json`。独立した読取レビューでも同じ全領域／plasmaの実CLI、欠損指標、保存済み失敗の再実行、設定移動と領域外NaNを確認し、残る必須の実装指摘はなかった。

実行可能な必須の再構成・関連更新・不要経路整理と、その影響する確認は完了した。目的を縮小せず、精度受入のUNet-ni未達と、教師未提供の2テンプレートは上記の外部条件として残す。学会8モデル全体の合格、未提供データでの学習、履歴モデル／新物理制約の実装を完了したとは扱わない。
