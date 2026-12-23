# ICP v43追加600ケース COMSOL実行・収束・dataset化 runbook

更新日: 2026-08-30 JST  
位置づけ: `DATASET_CALCULATION_PLAN.md`を既存COMSOL実装へ接続した実行記録。追加600ケースの計算・収束・dataset化・QAは完了。

## 0. 実行結果

- design: 120 explicit coil layouts × 5 common operating points = 600 cases
- stage: G1 fixed train 300、G2 adaptive train 100、G3 validation 100、G4 test 100
- COMSOL: 600/600 success。599 cold solve、1 direct same-geometry continuation recovery
- raw QA: critical failure 0、coordinate signature 1、split leakage 0、branch audit 60/60 pass
- compact QA: 600/600、failure 0、warning 0、440×600 grid
- ignition audit: 2 off-state candidatesを全indexに保持し、ignited indexからのみ分離
- new dataset: `data/outputs_icp_v43_structure_600_csv_npz_causal_em_pabs_v1/`
  - `index.csv`: 600 cases
  - `index_ignited.csv`: 598 cases
- combined ignited dataset: `data/outputs_icp_stage4_plus_v43_csv_npz_causal_em_pabs_v1/`
  - 957 cases = legacy 359 + v43 598
  - train 685 / val 136 / test 136
  - duplicate 0 / split leakage 0 / missing payload 0
  - NPZはNTFS hard linkで整理し、`feature_contract.json`で957件共通profileとv43限定profileを分離
- execution report: `execution_result/report.html`

本章以降は、実行前に定義した設計・収束・検収規約を再現可能な形で残す。

## 1. 踏襲する既存資産

### COMSOL正本

- model: `C:/Users/user/Desktop/COMSOL/python_code_ICP/comsol_dataset/icp_coil_optimization.mph`
- model size: 約14.9 MB
- COMSOL: 6.4
- MPh: 1.3.1
- study: `std2` / `Study 2: Optimization`
- geometry: `comp1/geom1`
- coil selection: `geom1_r7_dom`
- Magnetic Fields coil feature: `comp1/mf/coil1`

### 元dataset runnerから再利用する機能

`C:/Users/user/Desktop/COMSOL/python_code_ICP/comsol_dataset/src/comsol_dataset/`

- `ComsolEngine.start/close`: COMSOL clientを一度起動しmodelを保持
- `Runner`: caseごとのparameter set、geometry build、study solve、export、再開
- `conditions.csv`: running/success/failed/skippedの追記ログ
- `export_file_index.csv`: caseとexport pathの対応
- `dataset_manifest.csv/jsonl`: 成功・検収済みケースだけのmanifest
- `rerun-failed`: failed caseの抽出と再実行
- `validate --check-grid-consistency`: field/gridの検査
- `skip_if_complete`: 完了済みcaseを再計算しない

### conference検証コードから再利用する機能

- `run_icp_uno_three_geometry_comsol_v1.py`
- `run_icp_uno_gradient_geometry_comsol_v32.py`

ここから、`arr1(i,1)`へのScale/Move挿入、`fin`直前へのgeometry operation配置、propagated coil selectionとMF physics selectionの一致検査、model SHA-256、solved MPH保存を再利用する。

## 2. 現行solver初期値の確認結果

現行`std2/fstat`は次の状態だった。

- `useinitsol = off`
- `initmethod = init`
- `sol2/v1 initsol = zero`
- Plasma initial values:
  - `neinit = 1E16[1/m^3]`
  - `ebarinit = 2[V]`
  - `vinit = 0[V]`
- Magnetic Fields initial value: `A = [0,0,0]`
- stationary tolerance: `1e-4`

元の360ケースはこのcold start規約で360/360成功した。elapsed timeはmedian 14.37 s、p90 29.76 s、最大56.73 s、run全体は6291.7 sだった。個別Move/Scaleを入れた既存10ケースはsolve約20–25 sだった。

したがって、cold startを削除せず正本とし、warm startは収束補助として明示的なlineageを持たせる。

## 3. v43 isolated runnerの構成

元packageや学習本体を直接変更せず、実装時は次のisolated層を追加する。

```text
experiments/icp_stage4/comsol_v43/
  generate_design_manifest.py
  geometry_adapter.py
  warmstart_runner.py
  collect_and_validate.py
  build_learning_dataset.py
  configs/
```

### geometry_adapter

1. case manifestの`nncoil`で元のArray個数を設定する。
2. 各active coilについて、元の`arr1(i,1)`を中心基準で2軸Scaleする。
   - x factor = `width_r_i / llcoil_base`
   - y factor = `height_z_i / llcoil_base`
3. Scale outputをMoveし、`r_center_i, z_center_i`へ移す。
4. 全操作を`arr1`の後、`fin`の前へ挿入する。
5. `selresult=off`とし、既存propagated selectionを維持する。
6. geometry build後、次を必須検査する。
   - active geometry object数 = N
   - `geom1_r7_dom` domain数 = N
   - `mf/coil1` domain数 = N
   - 両domain集合が一致
   - coil矩形の中心・幅・高さがcase manifestと許容差内で一致
   - gap、chamber境界、overlap制約を満たす

geometry tableを正本とし、旧`llcoil/rrc/rrce/zzc`はlegacy Dimension用の要約値としてのみ保存する。

### warmstart_runner

元`Runner`のmanifest、skip、export、failed-case処理を継承し、case実行前後へ次を追加する。

- geometry adapterの適用
- initial solution modeの設定
- continuation中間点の実行
- `sol2/s1` solver messageの保存とiteration抽出
- initial solution lineageの保存
- anchor solution MPHの保存
- case終了ごとのatomic progress manifest更新

## 4. ケースの解く順番

120構造を無作為順に解かない。各`design_family_id`について次の順序とする。

### 4.1 anchor

1. `center`をphysics cold startで解く。
2. center解を保持し、同じgeometryの4運転点を近接順に解く。
3. 5運転点のanchor solutionをseed libraryへ保存する。

同一geometryではmeshが同じため、運転点間warm startを最優先する。

### 4.2 anchorから構造variant

1. variantのcenter条件を、matched anchor center解から開始する。
2. geometry差が小さい場合はtarget geometryへ直接mapped warm startする。
3. 大きい変形または直接solve失敗時は、geometry homotopy
   `G(lambda)=(1-lambda)G_anchor+lambda G_target`
   を用いる。
4. target centerが収束したら、その解から同じvariantの残り4運転点を解く。

初期homotopyは`lambda=0.25,0.5,0.75,1.0`とする。失敗区間だけ二分し、最大10中間solveで停止する。中間点はdataset rowにせず、convergence logへだけ残す。

### 4.3 adaptive、validation、test

- adaptive構造は最も近いtrain anchor/structureをseedにする。
- validation/testは各splitに用意した専用anchorをseedにする。
- 評価splitのCOMSOL初期化にtrain model予測を必須化しない。
- 初期解の利用は数値解法上の補助であり、splitや教師選択には使用しない。

## 5. warm startの設定

study step `std2/fstat`について、warm caseだけ次を有効にする。

```text
useinitsol = on
initmethod = sol
initsol = current
initsoluse = current
initsolusesolnum = 1
```

同一COMSOL model session内の現在の`sol2`を使用する。batch再開時はseed libraryのsolved MPHをロードする。cold caseでは元設定へ戻す。

geometry変更時のsolution mappingが正常かはGate 0で検証する。直接mappingが失敗する場合はgeometry homotopyへ移る。

### surrogate分布を初期値に使う場合

既存COMSOL解warm startを第一選択とする。SDF-UNO予測を初期分布としてimportする方法は、次の条件を全て満たす場合のTier 4に限定する。

- COMSOL-to-COMSOL seedとhomotopyが失敗
- `ne`, mean electron energy, electric potential, Aphiへの変換規約を固定
- 補間fieldをtargetとして保存しない
- 最終COMSOL residualと物理QAを通常caseと同じ基準で満たす
- coldまたは別seedとのbranch consistency確認を行う

UNOが出していないlog mass fractionやcoil stateを推測する必要があるため、defaultにはしない。

## 6. 再試行ladder

各caseは`convergence_retry_policy.csv`の順で最大4 tierまで試す。

1. direct cold / direct warm
2. nearest matched COMSOL seed
3. operationまたはgeometry continuation
4. optional imported initial field

solver tolerance、physics、boundary condition、reaction setはtier間で変更しない。収束のために教師問題そのものを変えない。

失敗caseは削除せず、`status`, `failure_class`, `last_lambda`, `last_operation`, `solver_message`, `seed_case_id`を保存する。field学習からは除外するが、ignition/feasibility datasetへ残す。

## 7. branch consistencyと多重解対策

solverが終了しただけでは教師として採用しない。

- 全anchor centerはcold startとwarm startの2経路で解く。
- 各familyの少なくとも1 variant、全体の10%以上はdual startする。
- operation ladderの各Nにつき1 familyはforward/reverse sweepする。
- 二解のBohm profile L2が1%超、Dmax差が0.5 percentage point超、平均ni差が2%超なら`branch_sensitive`とする。
- branch-sensitive caseは通常回帰教師へ混ぜず、再計算・物理確認対象とする。

これにより、warm startで収束率だけを上げて別の物理解branchを混ぜることを防ぐ。

## 8. exportと保存

既存360ケースとの互換性を優先し、defaultでは同じ10 export nodeを全600ケースで保存する。

- `data1`: Ar fraction
- `data2`: electron density
- `data3`: ion density
- `data4`: electron temperature
- `data5`: electric potential
- `data7`: vector potential
- `data8`: electric field
- `data9`: magnetic field
- `data10`: electron current
- `data11`: ion current
- final geometry `.mphtxt`
- explicit per-coil layout CSV

solved MPHは全caseで保存せず、次だけ保存する。

- 全splitのanchor × 5運転点
- retry/homotopyで問題があったcase
- branch consistency audit対象
- 最終最適化候補

現行raw 360ケースは47.1 GBであるため、600ケースのraw見積りは約79 GB。実行中の変換領域を含め、100 GB以上の空きを開始条件とする。compact multifield NPZは600ケースで約1.8–2.2 GBを想定する。

各batchはraw CSV検収後にcompact NPZへ変換し、checksumを比較してからrawを圧縮archiveする。検収前のraw削除は禁止する。

## 9. raw dataset layout

```text
outputs_icp_v43_structure_600/
  design_manifest.csv
  cases.csv
  conditions.csv
  export_file_index.csv
  run_summary.json
  model_contract.json
  split_manifest.json
  solution_lineage.csv
  convergence_audit.csv
  fields/
  structure/geometry/
  structure/coil_layout/
  models/anchors/
  logs/solver/
  logs/errors/
  qa/
  dataset_manifest.csv
  dataset_manifest.jsonl
  learning_manifest.csv
  learning_splits.csv
```

`conditions.csv`は実行ログであり学習入口にはしない。学習は検収済み`learning_manifest.csv`だけを読む。

## 10. 既存enrichment/変換コードの扱い

### そのまま使わない部分

元`enrich_icp_dataset.py`の`_coil_boxes()`は`llcoil,rrc,rrce,zzc`から等間隔・同一サイズcoilを再構成するため、v43には適用できない。

元`prepare_learning_datasets.py`はcase IDからsplitを再生成するため、事前凍結した`design_family_id` splitを上書きする可能性がある。

### v43 adapterで行うこと

- solve時に保存したexplicit coil layoutを正本としてmask/SDFを生成
- `design_family_id`をsplit groupとして維持
- 事前指定splitを再抽選しない
- current converterのgrid、field、NPZ生成ロジックを再利用
- multifield converterでAphi、B、E、current、derived Pabsを保存
- per-coil SDF、mask stack、analytic Aphi/Br/Bzを構造packへ追加

compact dataset rootは次を予定する。

```text
data/outputs_icp_v43_structure_600_csv_npz_multifield_v1/
data/outputs_icp_stage4_plus_v43_csv_npz_causal_em_pabs_v1/
```

後者は既存359 ignitedケースとv43検収済みignitedケースを統合した学習用datasetである。`source_dataset`, `design_family_id`, `solution_branch_id`を保持する。

## 11. case受入QA

### Critical

- case IDとdesign familyが一意
- required exportが全て存在しchecksum一致
- 全field gridが440 × 600、264000点で座標signature一致
- NaN/Inf、空field、列ずれがない
- explicit active coil数 = manifest N = geometry selection数 = MF selection数
- geometry中心・幅・高さがmanifestと一致
- split間でdesign familyが重複しない

### High

- solver runが正常終了し、iteration/logを保存
- ignited判定、平均密度、Te、Pabs、Bohm profileが物理的範囲
- ne/ni inventoryの極端な不一致がない
- warm/coldまたはforward/reverse auditが許容差内
- 同一layoutに5共通運転点が揃う

### Medium

- solve time、nonlinear iteration、file sizeの外れ値
- 現行dataset p01–p99からのdistribution drift
- optional fieldやlabelの欠損

Critical失敗はdataset manifestへ入れない。High失敗は`quarantine`へ入れ、レビュー後に採否を決める。外れ値を数値だけで自動削除しない。

## 12. batch実行

`execution_batches.csv`の単位で1 COMSOL client、2 cores、逐次実行をdefaultとする。元360ケースが単一clientで完走しているため、まず並列sessionを使わない。

各batchで次を実行する。

1. model SHA、COMSOL version、export node、study、初期値をpreflight
2. disk free、license、既存COMSOL processを確認
3. design manifestとsplit hashを固定
4. anchor→variant→operationの順でsolve
5. caseごとにmanifestとlineageをflush
6. failed caseをretry ladderで再実行
7. raw validate、grid consistency、geometry selection QA
8. explicit layout enrichment
9. compact NPZ変換
10. dataset quality auditとbatch acceptance

新規geometryでは1ケース20–30 sを想定し、600ケース本体は単一sessionで約4–8時間を計画値とする。homotopy、dual-start、export、再試行、batch QAは別途見込む。

## 13. Gate 0の合格条件

最初の25 anchorケースで次を満たした場合だけ本計算へ進む。

- 25/25でgeometry/selection QA合格
- 24/25以上でdirectまたはTier 2までに収束
- 5運転点の共通格子を維持
- cold/warm branch差が許容範囲
- per-coil layoutから作ったmaskがCOMSOL geometryと一致
- 10 exportとcompact NPZのround-tripが全caseで合格
- 1 batchのraw/compact容量と実時間が計画内

不合格時は600ケースを開始せず、geometry adapter、operation grid、初期化規約のどこが原因かを先に修正する。

## 14. 実装・実行順

1. isolated geometry adapterとunit test
2. MPH read-only preflightと25ケースconfig生成
3. Gate 0実行
4. raw→explicit enrichment→compact NPZの25ケース通し検証
5. 60固定構造、300ケース
6. 暫定モデル学習とtrain-only acquisition
7. 適応100ケース
8. frozen validation 100ケース
9. model freeze後にtest 100ケース
10. 同一予算のDimension/SDF最適化
11. 最大22最適化候補のCOMSOL再解析

この順序なら、収束補助に初期分布を使いつつ、初期値依存・構造誤設定・split leakageを教師データへ混入させずに追加datasetを構築できる。
