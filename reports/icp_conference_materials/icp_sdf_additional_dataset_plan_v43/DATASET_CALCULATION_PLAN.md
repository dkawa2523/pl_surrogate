# ICP SDF構造学習・構造最適化用 追加COMSOLデータ計算計画 v43

更新日: 2026-08-30 JST  
対象: 現行359 ignitedケース・60構造へ追加する高忠実度ICPデータ  
目的: SDFモデルが、コイルの不等間隔、個別高さ、個別サイズ、コイル数を構造として学習し、未知構造の推論と構造最適化に使用できる教師被覆を作る。寸法モデルとの精度・最適化比較を公平に行う。

実行状況: 追加600ケースは計算・QA・dataset化まで完了。600件中2件をoff-state候補として別掲したため、ignited統合indexの実績は957件（legacy 359 + v43 598）、train 685 / val 136 / test 136。詳細は`COMSOL_EXECUTION_RUNBOOK.md`と`execution_result/report.html`を参照。

## 1. 最終推奨

推奨する追加データは、**120構造 × 共通5運転点 = 600 COMSOLケース**である。これを一括ランダム生成せず、次の三層に分ける。

1. **構造差分を識別する固定設計:** 60構造。基準構造と正負の局所摂動を同一運転点で計算する。
2. **空間被覆を拡げる適応設計:** 20構造。固定設計の暫定モデルを使い、SDF距離とモデル不一致が大きい候補を選ぶ。
3. **学習から隔離した評価設計:** validation 20構造、test 20構造。設計family単位で凍結する。

最終test終了後に、各モデルの最適化候補を最大22ケースCOMSOLで再解析する。この候補は追加学習へ戻さず、最適化性能の比較専用とする。

全600ケースがignited/convergedなら、現行359ケースと合わせて959ケースとなる。既存splitを維持すると、想定内訳はtrain 687、validation 136、test 136である。現行データは広い運転条件と規則構造の絶対場、新規データは共通運転点における自由構造差分、という異なる役割を持たせる。

## 2. 現行データから分かった不足

- 現行データは359 ignitedケース、60構造、コイル数2–6を各12構造含む。
- 全60構造が、共通高さ、共通サイズ、等間隔である。
- 個別コイル間隔、個別高さ、個別サイズの教師構造は0である。
- `pp`と`pp0`は359/359ケースで一意で、異なる構造を同じ運転条件で比較できる教師対がない。
- このため、絶対場は学習できても、構造だけを変えたときの差動応答Jacobianは一意に識別できなかった。
- 既存の独立配置pilotは50構造・150入力を持つが、各構造の高さとサイズは共通で、隣接gapも今回の採用最適化制約より緩い。厳しい`gap >= 0.5 × max(width)`で再検査すると44/50構造が合格し、そのうち34構造が不等間隔だった。これらは配置候補として再利用できるが、v43ではsplit重複とmaximin距離を確認して再選別する。

追加計算の第一目的は、単純なデータ総数の増加ではなく、この構造差分の識別不能性を解消することである。

## 3. 構造設計空間

### 3.1 各コイルが持つ自由度

最大6スロットを用い、各コイルを次のobjectとして保存する。

```text
active_i, r_center_i, z_clearance_i, width_r_i, height_z_i, order_i
```

- コイル数 `N`: 2–6
- 半径方向中心: コイル矩形全体が `r=2–30 cm` 内に入る範囲
- 下端高さ `z_clearance_i`: 0.5–4.5 cm
- 半径方向幅 `width_r_i`: 0.65–1.35 cm
- 軸方向高さ `height_z_i`: 0.65–1.35 cm
- 隣接端面gap: `gap >= 0.5 × max(width_r_i, width_r_(i+1))`

範囲は現行データ中央域と既存pilotの内側を使う。最適化時の製造制約は、既存採用ケースとの連続性を保つため原則として辺長1.0 cm以上とし、学習用の0.65–1.0 cmは境界応答とサイズ感度の識別に使う。

### 3.2 固定設計60構造

コイル数ごとに12構造、合計60構造を作る。

| family | 各N | 合計 | 意図 |
|---|---:|---:|---|
| regular anchor | 2 | 10 | 差分の基準。旧寸法モデルでも記述可能 |
| single-coil radial shift ± | 2 | 10 | 不等間隔への局所応答 |
| single-coil vertical shift ± | 2 | 10 | 個別高さへの局所応答 |
| single-coil radial width ± | 2 | 10 | 個別半径サイズへの局所応答 |
| single-coil axial height ± | 2 | 10 | 個別軸方向サイズへの局所応答 |
| maximin irregular layout | 2 | 10 | 規則配置から離れた空間被覆 |

正負摂動は同一anchor・同一運転条件で計算する。摂動対象coilは、Nごとに左・中央・右のrankが偏らないよう巡回させる。これにより、局所構造差分を全場差分として直接学習できる。

### 3.3 適応設計20構造

固定設計だけで学習した暫定SDFモデルと寸法ベクトルモデルを用い、各Nにつき4構造を追加する。

- 2構造: 候補集合内で既存構造からのper-coil SDF距離が最大となるmaximin候補
- 1構造: 3-seed/モデル間のBohm profile不一致が最大となる候補
- 1構造: 個別高さ・サイズ・間隔を同時に変えるinteraction候補

取得関数はvalidation/testを参照せず、N別quotaを固定する。単純な「誤差が大きかった外部ケースを追加する」運用にはしない。

既存pilotからは、制約合格44構造のうち固定設計・適応設計のquotaとmaximin条件を満たすものだけを採用する。同じpilot layoutをtrainと評価へ重複させない。個別高さ・個別サイズの対称摂動構造はpilotに存在しないため、新規生成する。

### 3.4 凍結validation/test 40構造

各split、各Nについて、anchor 1構造と未知変形3構造を用意する。

- 未知cluster/gap topology
- 学習と異なるcoil rankの個別高さ・サイズ変化
- 複数coilを同時に変えるcoupled transform、またはNを跨ぐnested add/remove構造

anchorとその変形は必ず同じsplitに置く。split keyは`layout_id`だけでなく、anchorと摂動群を束ねた`design_family_id`とする。近接構造をtrain/testへ分けない。

## 4. 運転条件の共通格子

全構造に同一の5運転点を使用し、構造効果と運転条件効果を分離する。現行ignitedデータの経験分位点から次を初期値とする。

| operation | pp | pp0 | 役割 |
|---|---:|---:|---|
| center | 1758.995 | 0.017931 | 基準運転点 |
| low-low | 1141.205 | 0.0073285 | 低側corner |
| high-low | 2409.130 | 0.0073285 | pp主効果 |
| low-high | 1141.205 | 0.0405195 | pp0主効果 |
| high-high | 2409.130 | 0.0405195 | interactionと高側corner |

最初に5つのanchor構造で25ケースを計算し、着火・収束を確認する。ある運転点で消弧が多い場合は、全構造共通のまま中央側へ移す。構造ごとに別の運転点へ差し替えてはならない。

## 5. 段階的COMSOL実行

### Gate 0 — geometry/solver QA

- 5コイル数 × 1 anchor × 5運転点 = 25ケース
- geometry tableとCOMSOL断面を自動比較する。
- コイル数、中心、幅、高さ、gap、励磁設定をcase manifestと照合する。
- 代表5ケースでmesh refinementを行い、Bohm Dmaxと平均密度の変化を確認する。

### Gate 1 — 固定設計

- 60構造 × 5運転点 = 300ケース。Gate 0を含む。
- まずcenter、high-low、low-highの3運転点を先行計算し、構造応答が十分観測できるか確認する。
- 暫定モデルで構造差分relative L2、方向cosine、response gainを確認する。

### Gate 2 — 適応設計

- 20構造 × 5運転点 = 100ケース。
- 事前に生成した大量の実行可能候補から、coverageとモデル不一致で選ぶ。
- 選択規則、候補seed、除外理由を保存する。

### Gate 3 — 凍結評価

- validation 20構造 × 5 = 100ケース
- test 20構造 × 5 = 100ケース
- testはarchitecture、epoch、loss、後処理、最適化範囲の選択に使用しない。

### Gate 4 — 最適化候補の高忠実度検証

- SDF、完全寸法ベクトル、旧5寸法の各モデルから上位3候補を選ぶ。
- nominalとrobustness条件の2運転条件、各条件でcontrol 2候補を加え、重複除去前最大22ケース。
- この結果からCOMSOL最適化regret、順位相関、制約違反を評価する。
- 検証が完了するまで教師データに戻さない。

## 6. COMSOL出力契約

全ケースで同一grid・単位・maskを使用し、少なくとも次を保存する。

- plasma targets: `ne`, `ni`, `Te`, `phi`
- EM carrier: complex `Aphi`、`Br`, `Bz`または再構成に必要な成分、`Pabs`
- derived evaluation: wafer-near Bohm flux 1D、Dmax、平均Bohm flux、平均`ni`
- geometry: per-coil table、union SDF、per-coil SDF、active mask、解析真空場
- solver QA: convergence、ignition、mesh ID、power balance、iteration、failure reason

消弧・非収束ケースを削除しない。field surrogateは収束ignitedケースで学習し、全ケースの成功/失敗ラベルは別のfeasibility判定に使う。失敗を消すと最適化が危険領域を選ぶためである。

## 7. 寸法モデルとの公平な比較

比較を二つに分ける。

### A. 表現可能範囲の比較

- **Legacy Dimension:** `llcoil, rrc, nncoil, rrce, zzc`。全コイル同一サイズ・高さ、規則配置。
- **SDF:** 個別位置・高さ・サイズ・数を空間場で入力。

これは探索可能な構造族の違いを比較する。Legacy Dimensionが記述不能な構造を無理に近似寸法へ投影せず、`out of representation`として記録する。

### B. 同一情報量での予測精度比較

- **Full-vector Dimension:** `active_i, r_i, z_i, width_i, height_i (i=1..6)`をr順にpaddingした寸法ベクトル。
- **SDF/per-coil model:** 同じgeometry tableから生成したper-coil SDFと解析`Aphi/Br/Bz`。

両モデルは同じtrain/val/test、target、loss、seed、epoch選択、optimizer、推論ケースを使う。設計最適化でも同一の物理設計vector、同一初期候補、同一surrogate評価回数を使う。現在の採用結果のようなSDFだけ8倍探索は、新比較では行わない。

報告時は次を分離する。

1. 旧寸法族よりSDFの探索空間が広いという表現上の差
2. 同じgeometry情報を与えてもSDFの空間帰納バイアスが精度へ効くかという学習上の差

## 8. 学習・評価規約

現行359ケースと新規600ケースを単純なcase比例で混ぜない。学習batchは`既存規則構造`、`新規局所摂動`、`新規不規則・interaction`をfamily-balancedにサンプリングする。checkpoint選択も、既存validationの絶対場誤差と新規validationの構造差分誤差を別々に算出し、一方だけの改善で採用しない。

### 8.1 主評価指標

1. **構造差分誤差**

   `E_delta = ||(yhat_variant-yhat_anchor) - (y_variant-y_anchor)|| / ||y_variant-y_anchor||`

   同一運転条件のanchor差分で評価する。目標はtest median 25%以下、p90 50%以下。

2. **Bohm profile絶対誤差**

   wafer-near 1D profileのrelative L2。暫定目標はmedian 3%以下、p90 6%以下。

3. **COMSOL最適化regret**

   検証候補内のCOMSOL最良値に対する選択候補の差。暫定目標はrelative regret 5%以下、実行不可能候補0。

### 8.2 診断指標

- response gain `||delta prediction|| / ||delta truth||`: median 0.8–1.2
- delta direction cosine: median 0.95以上
- Dmax absolute error: 1 percentage point以下
- coil-count別、変形family別、運転点別のmedian/p90
- 3-seed平均・標準偏差
- SDFとFull-vector Dimensionのpaired bootstrap 95% CI
- leave-one-count-out: N=3、N=5、N=6をそれぞれ完全holdoutした転移評価
- geometry coverage距離と誤差の校正、coverage外候補の棄却率

外部testでSDFが良くなるようにthresholdを調整しない。SDF優位の採用条件は、構造差分誤差のpaired差で95% CIが0を跨がず、絶対profileと制約違反を悪化させないこととする。

## 9. 最適化比較の条件

- 目的: `r=0–20 cm`、200 bins、wafer-near 10 layersのBohm `Dmax`最小化
- guardrail: 平均電子密度 `>=1e17 m^-3`
- guardrail: 平均Bohm fluxを基準構造の90%以上に保持し、均一な低出力解を除外
- geometry: chamber内、active N=2–6、gap制約、製造可能サイズ
- budget: 同一optimizer、同一seed、同一候補数、同一surrogate query数
- report: 最良値だけでなく、COMSOL順位相関、top-k hit、regret、制約違反、wall time

コイル数を変えたときの励磁規約は計算前の必須確認事項である。既存COMSOL設定がper-coil一定で総励磁がNと共に増える場合、構造比較では総ampere-turnまたは総RF powerを一定化する。これを確認せずにNを最適化すると、構造効果と総励磁増加が混ざる。

## 10. 実行前の停止条件

次のいずれかを満たさない場合、600ケース本計算へ進まない。

1. geometry CSVとCOMSOL geometryの自動照合が全25 QAケースで一致する。
2. 5運転点の少なくとも4点で大部分のanchorがignited/convergedになる。
3. mesh refinementで主要評価量が許容範囲に収束する。
4. コイル数変更時の励磁・power規約が明文化される。
5. validation/testの`design_family_id`が学習前に凍結される。

Gate 1後、構造差分のCOMSOL変化が数値誤差と同程度なら、その摂動量だけを物理的に拡大する。モデル予測を見て都合の良い構造familyを追加することはしない。

## 11. 成果物

- `design_manifest.csv`: 全構造、family、split、親anchor、自由度、seed
- `cases.csv`: layout × operation、solver status、COMSOL export path
- `coil_layout/*.csv`: 6-slot per-coil geometry contract
- `split_manifest.json`: design-family group splitの凍結記録
- `solver_qa.csv`: geometry、mesh、convergence、ignition、power balance
- `dataset_manifest.json`: channel、unit、grid、hash、source version
- `comparison_protocol.json`: Dimension/SDF共通設定と評価threshold
- `optimization_validation.csv`: サロゲート順位とCOMSOL再解析結果
- `pilot_rescreen_summary.csv`: 既存独立配置pilotの厳格gap再検査結果

COMSOLの起動、初期解継承、再試行、batch、raw export、compact dataset化の詳細は`COMSOL_EXECUTION_RUNBOOK.md`を正とする。実行単位は`execution_batches.csv`、収束再試行は`convergence_retry_policy.csv`、保存契約は`dataset_artifact_contract.csv`に分離した。

## 12. 計画上の位置づけ

この追加データにより主張可能になるのは、SDFが構造を「入力できる」ことだけではなく、同じ運転条件下の構造差分を学習し、未知配置・未知組合せでCOMSOL応答を再現できるかである。さらにFull-vector Dimensionを同じ情報量で比較するため、SDF優位が単なる寸法変数欠落によるものか、空間表現としての有効性によるものかを分離できる。
