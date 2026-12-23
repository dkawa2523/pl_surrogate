# サロゲート基盤改良前の実教師準備（2026-11-23）

## 目的と範囲

宣言した条件・空間入力から固定2次元格子の場を学習し、保存モデルを同じ条件で評価・再利用できる基盤を改良するための準備である。COMSOLモデルそのものの開発、サロゲートの本番再調整、履歴モデル、新物理制約の実装へ目的を広げない。

利用者の「妥当な範囲で進める」という指定に従い、既存の実教師を優先し、不足する未使用形状の追加評価データを計算する。元のモデル・教師・学習済み資産・完了済み実験記録は変更しない。

## 教師不足の再判定

旧150ケースpilotの専用教師保存先は存在せず、入力150件は未計算だった。しかし、別の保存先にv43のCOMSOL実教師600件と、既存359件を合流した957件が存在した。特定のディレクトリの欠落を、実教師全体の不足と扱うのは不正確だった。

- 原教師：`data/outputs_icp_v43_structure_600`、120形状ID（物理内容は110形状）×5運転点、440×600格子。
- 変換済み：`data/outputs_icp_v43_structure_600_csv_npz_causal_em_pabs_v1`。
- 統合957件はv43の非点火候補2件を除いた598件＋旧359件。本準備では2件を黙って除外せず、元600件を保持する。
- 現物の全600件に対する既存compact検証を再実行し、失敗0・共通座標1を確認した。これはメッシュ収束の証明ではない。
- 過去の初期化は599件cold、1件は同形状からのcontinuation。全件coldだったとは記録しない。

証拠は `runs/foundation_teacher_preparation_20261123/teacher_inventory.json` と `current_compact_quality.json`。旧150pilot全量の再計算を今回の必須条件にはしない。

## 改良前に固定するデータ区分

v43の形状120 IDには、学習側と検証／テスト側で同一のアンカー10組があった。IDの分離だけでは未知形状ではないため、元600件を保持し、次の参照用viewを作成した。

| 区分 | ケース | 形状 | 用途 |
| --- | ---: | ---: | --- |
| 学習 | 400 | 80 | 適合・モデル更新 |
| 検証 | 75 | 15 | 設定・checkpoint選択 |
| 既存テスト | 75 | 15 | 既に観測された未知形状結果の回帰確認 |
| 反復アンカー | 50 | 10 ID | 学習形状に対応する対照。未知形状の集計から分離 |
| 新規COMSOL・形状＋運転条件 | 30 | 10 | 元pilotの3運転点。適合・選択に使わない |
| 新規COMSOL・形状のみ | 10 | 上と同じ10 | 学習済み範囲内のcenter運転点。上の30件と別に評価 |

形状はコイルの位置・幅・高さの数値内容から比較し、既存COMSOL角点QAの許容`1e-7 cm`でclean550の分割間重複0を確認した。元600件、off候補2件、反復アンカーの由来を別々に残す。

新30件は、旧pilotのN=2〜6それぞれでs01（規則配置）とs03（不規則配置）を選び、元の3運転点をすべて計算する。ケースIDと選択は計算前の`new_reference/predeclared_plan.json`へ固定した。圧力上限は旧v43の5点範囲を超えるため、「純粋な形状外挿だけ」と呼ばず、形状と運転条件の追加評価とする。収束結果に応じて都合のよいケースだけを残さない。

入力範囲の点検で、元の30件すべてが少なくとも一方の運転条件で学習400件の範囲外と分かった。形状の効果を運転条件と切り分けるため、同じ10形状へ既存center（pp=1758.995、pp0=0.017931）を追加した。これは最初から40件を一括事前登録したものではなく、centerを計算する前の`geometry_center_addendum.json`で固定した追加である。新10形状は既存110形状・相互の内容重複がなく、元30件とcenter10件は同じ形状を意図的に共有する。40件を40個の独立形状として数えず、異なる二つの評価条件を一つのmacroへ混ぜない。

## COMSOLの計算と受入

元MPHは`C:/Users/user/Desktop/COMSOL/python_code_ICP/comsol_dataset/icp_coil_optimization.mph`。SHA-256は既存v43記録と一致する。新しい出力先と保存モデルのコピーを使う。

- 実際の計算はPlasmaとMagnetic Fieldsを結合した軸対称2Dの周波数定常計算、13.56 MHz。`std2`のOptimizationは無効で、`fstat`が有効。
- 許容値1e-4、最大500反復、2 CPU cores。元の物理式・境界・初期値・許容値を変更しない。
- `pp`は`Psp=pp[W]`、`pp0`は`p0=pp0[torr]`として作用する。実行時の式とSI評価値を保存する。
- coilの実形状はScale/Move後の明示coil表と角点検証で確認する。構築用のnominal parameterだけを実際の形状入力と取り違えない。
- pilotの宣言間隔0.2×幅を明示指定する。旧v43の既定0.5は維持し、コイルを勝手に動かして合わせない。
- 既存形状1件をfresh coldで再計算し、元の教師と4場比較する。新規の`layout_n4_s03_op02`も別プロセス・fresh coldで反復する。既存監査の相対L2閾値1e-6を参照する。
- solve成功に加え、空の解・error・warning・実効solver設定を保存する。未収束や欠損を、領域の縮小・値の補完・任意の許容値変更で成功にしない。

既存形状のfresh cold再計算は成功し、元のplasma128,000点での相対L2はne 4.61e-15、ni 3.78e-15、Te 7.58e-15、phi 1.44e-15だった。保存解のAPI確認でも空の解ではなく、問題・error・warningなし、Optimization無効、元のsolver設定を確認した。

新40件はすべてattempt1・cold・successで、全caseの保存API状態に空解・問題・error・warningはなかった。新規不規則配置1件のfresh cold反復は4場とも閾値以下で、最大はTeの1.8836868e-12だった。新40件とcold確認2件で計42回の参照計算を行った。solver状態と進捗の取得方法はCOMSOLの[SolverSequence API](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/api/com/comsol/model/SolverSequence.html)と[ModelUtil API](https://doc.comsol.com/6.4/doc/com.comsol.help.comsol/api/com/comsol/model/util/ModelUtil.html)に従う。

## 変換・入力・公開経路

座標は原CSVヘッダーどおりcmで、配列は[z,r]の440×600。教師はne／ni [1/m³]、電位[V]、`plas.Te`は原表記[V]の電子温度である。既存compactのTe[eV]表記とは電子温度の数値慣例を区別し、K等へ換算したとは扱わない。新しい設定と結果の単位は原データの意味に対応させる。

新教師の変換には`--preserve-target-values`を指定し、対象のfloorを無効にする。float32保存、領域外fill、明示valid maskは維持する。原CSVから独立に格子を再構成し、対象の物理値・座標・宣言領域の対応を確認する。既存600件の代表6ケース（train／val／test、off2件、continuation1件）×4場では、float32真値とvalid maskが完全一致し、floorの作用0点だった。

既存600件の全4対象・2,400組についても、valid maskが宣言領域と完全一致し、領域内非有限値0を確認した。既存ne／ni／Teには負値・ゼロ・floor値ちょうど／未満の点がなく、floor作用の疑いはなかった。新40件には旧密度floor1e8未満のneが合計13点（30件側11点、center側2点）ある。これらを補正せず、全40件×4対象のNPZ値が原CSVからのfloat32変換に正確に一致することを確認した。

入力表現は次の既存区分へ接続する。

- 条件表：pp／pp0＋6コイルのactive／r／z／幅／高さの全30列。古い5形状パラメータへの射影だけでは不規則配置を区別できない。
- 空間入力：pp／pp0＋解析的なrectangle union SDF[cm]。既存compactの`union_sdf`は格子距離なのでcmへラベルだけを書き換えず、原coil表と実座標から入力viewを生成する。教師は使わない。

本番のモデル選択や学習予算は今回決めない。全550件の公開前処理と、小さな2epochの学習・保存推論・再評価を実行して、用意した実教師を現在の基盤で使用できるところまで確認する。

## 現在の確認状態と入口

教師準備と公開利用の確認は完了した。利用の入口は[準備済み参照view](../../runs/foundation_teacher_preparation_20261123/prepared_external_views/README.md)と[既存550件の公開設定](../../runs/foundation_teacher_preparation_20261123/prepared_configs/README.md)。

| 準備物 | 状態と使い方 |
| --- | --- |
| 既存clean550 | 条件表と空間入力の両方で全件の公開前処理を実行。400件だけでの変換適合を原入力から独立計算し一致 |
| 条件表／FFNOの小実行 | 各12実ケース・2epochの公開train→infer→evaluateを実行。原教師、物理RMSE、保存復元を確認。性能受入ではない |
| `geometry485/` | 学習400＋検証75＋新centerテスト10。完全な32条件の表現と、pp／pp0＋SDF[cm]の二つの設定 |
| `mixed505/` | 同じ学習400＋検証75＋新しい混合外挿テスト30。上とは別のmembership・集計 |
| 新485／505の公開audit | 2区分×2cohortの4設定を全件実行。raw配列・必要条件・参照先を点検し、空間入力も別途実デコード。auditを領域の証明や変換適合とは呼ばない |
| 新485／505の前処理・本学習 | 未実行。本番の予算・モデル容量も未選択。これは改良前の教師と設定の準備であり、重複した適合や本番選定を追加しない |
| 新ケースの保存モデル再利用 | 固定first center1件へ既存smoke2モデルを`InferenceEngine.from_run`から適用し、別出力へ保存。入力・4場・単位・cm座標とcheckpoint不変を確認。再学習・テストによる選択なし |

生出力と変換済みデータは次の場所へ保存した。

- `data/outputs_icp_foundation_reference_20261123_raw`／`data/outputs_icp_foundation_reference_20261123_csv_npz`：元計画の30件。
- `data/outputs_icp_foundation_geometry_center_20261123_raw`／`data/outputs_icp_foundation_geometry_center_20261123_csv_npz`：追加center10件。
- `runs/foundation_teacher_preparation_20261123/new_reference/`：計算前の計画・addendum、MPHと実行ソースの本体、実効solver状態、全件raw／compact QA、cold反復、コマンドと終了状態。

既存の150件pilot全量が完成したとは扱わない。今回計算した元pilotの30件と追加center10件は上記catalogで追え、元の入力専用設計記録は保持する。教師は新しい物理形状・運転条件の比較準備として用意したもので、現在のモデルがそれらに十分な精度を持つことはまだ判定していない。

これは同一離散COMSOL問題を参照とする基盤の評価準備である。メッシュ収束、未知の物性分布、別装置、履歴モデル、新物理制約の精度を保証しない。データ準備の成功と、サロゲートの精度改善の成功を分ける。

[独立完了レビュー](../../runs/foundation_teacher_preparation_20261123/new_reference/final_independent_review.json)では、source／model／計画／分割／全40件の成果物を点検し、別実装による物理SDFと2ケース×4場のraw再構成も確認した。必須未解消指摘は0件。[完了記録](../../runs/foundation_teacher_preparation_20261123/completion.json)作成時に、独立レビューの根拠22ファイル、準備成果物44件、保存sourceとMPHの全checksumを再照合し、製品Pythonソースが準備前から変わっていないことも確認した。今回の準備に必要な実行可能作業は完了している。
