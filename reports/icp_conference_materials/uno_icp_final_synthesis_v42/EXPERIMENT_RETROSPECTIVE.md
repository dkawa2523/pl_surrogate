# ICP構造サロゲート検証レトロスペクティブ

更新日: 2026-08-29 JST  
対象: v14–v41、既存359 COMSOLケース、60構造、追加教師なしで行った主要検証  
目的: 良い結果と良くない結果の両方を、将来の改善時に意図・前提・停止理由まで追跡できる形で残す。

## 最初に読む結論

現在の推奨系は、`per-coil SDF + per-coil解析Aφ/Br/Bz + 共有object encoder + v38型低rank log-Bohm補正 + 適用範囲判定`である。

- v29からは、局所位置を保持したper-coil物理表現を残す。
- v38は、高さ差動に対する現行の点予測baselineとして残す。
- v40-Gからは、coil-local座標が内部pairと絶対L2に有効という知見だけ残す。
- v39、v40-P、v41は最終予測器として採用しない。
- 個別高さ・個別サイズ・不等間隔は教師mode rank 0であるため、現在の主問題はモデル容量ではなく、構造から応答への差動Jacobianの識別不能性である。

## 判定ラベル

| ラベル | 意味 | 取り扱い |
|---|---|---|
| 採用 | 現行構成または評価規約へ残す | baseline、入力、損失、評価へ反映 |
| 部分採用 | 一部の効果は再現したが主目的未達 | 効果が出た部品だけ残す |
| 診断採用 | 予測器には使わないが原因を切り分けた | 今後の仮説除外に使う |
| 停止 | 同じ情報条件では継続しない | 再開条件を満たすまで層数・loss調整をしない |

## 検証の流れと意図

### Phase 1 — 絶対精度改善だけでは構造応答を学べない: v14–v16

#### v14 target-aware Bohm retraining — 部分採用

**意図:** niなどの全場精度ではなく、最終評価量であるwafer近傍Bohmフラックスを直接lossへ追加すれば外部構造精度が上がるかを確認する。

**良かった結果:** 外部3ケース平均L2は13.03%から7.58%へ改善し、Dimension-UNOの8.11%をわずかに下回った。既存359ケースだけでも目的変数に合わせたlossが有効であることを確認した。

**良くなかった結果:** 左ケースは12.06%でDimension-UNOの8.93%より悪く、左構造差分誤差は112.65%で無応答基準100%より悪かった。平均絶対誤差の改善は、未知構造応答の学習を意味しなかった。

**残すもの:** Bohm/profileを評価量に直接合わせる設計、validationだけでcheckpointを選ぶ規約。

**再開条件:** 新しい構造応答lossを試す場合は、絶対L2だけでなく応答量比と方向を同時に選択指標へ含める。

#### v15 teacher-support audit — 診断採用

**意図:** 再学習で解ける問題か、教師データに対象構造modeが存在しない問題かを分離する。

**確認結果:** 359ケース・60構造、train/val/test構造48/6/6。全60構造が共通高さ・共通サイズ・等間隔で、個別高さ・個別サイズ・不等間隔教師は0。359/359の運転条件が一意で、同一条件の構造crossもない。

**残すもの:** すべての新規学習前にgeometry mode rankとcondition cross-coverageを監査する規約。

#### v16 condition-residual retraining — 停止

**意図:** 運転条件で説明できる成分を先に除き、SDF branchへ構造残差だけを学習させる。

**良かった結果:** 左絶対L2は12.06%から8.23%へ改善し、validation残差lossも23.6%低下した。

**良くなかった結果:** anchor 5.78%、右14.11%、3ケース平均9.38%へ悪化。validation-only ensembleはresidual modelの重みを0にした。左差分誤差も104.27%で未達。

**判定理由:** 条件残差化は最適化を変えるが、教師にない非対称構造情報を作らない。

**再開条件:** 同一または十分近い運転条件で異なる構造を比較できる教師crossが得られた場合。

### Phase 2 — 磁場を目的変数に変えるだけでは局所応答を学べない: v18–v21

#### v18–v21 magnetic-target series — 診断採用、予測器は停止

**意図:** ni/Bohmよりコイル近傍を含む磁場を学習すれば、SDF構造変化が教師信号へ直接結びつくかを確認する。log|B|、physical |B|、clip、磁気エネルギー|B|²を比較した。

**良かった結果:** target設計を変えると左physical L2はv18の86.0%からv21の68.2%まで改善した。COMSOL再出力とanchor入力の一致も確認でき、構造設定ミスを除外した。

**良くなかった結果:** shifted応答量比は各版で約0.009–0.023に留まり、v21でも1.9–2.0%。差分誤差は約99.7–99.8%。絶対磁場を改善しても局所構造差分はほぼ平坦だった。

**判定理由:** 目的変数変更だけでは、global/union表現で失われた局所object情報と教師mode不足を解消できない。

**残すもの:** 磁場固有のfull-grid mask、train-only scaler、field targetのQA方法。磁場は最終目的変数というより物理整合input/sourceとして使う。

**再開条件:** per-coil source分解と局所座標を入力に持ち、磁場差分またはPDE制約を直接監督できる場合。

### Phase 3 — 物理経路は応答方向を回復する: v25–v29

#### v25 R1 set-SDF — 停止

**意図:** 各コイルSDFを共有encoderで処理し、順序不変集合として表せば非対称応答が出るかを確認する。

**結果:** 左/右応答量比は約1e-5でほぼ無応答。外部平均L2 13.67%。per-coil表現だけではcondition-only解へ縮退した。

**再開条件:** SDF tokenがAφ/Pabs/Bohmへ影響する物理carrierまたは差分教師を持つ場合。

#### v25 R2 EM-causal — 部分採用

**意図:** 真空場→複素Aφ→Pabs→ni/Te→Bohmの物理的順序を持たせ、構造変化を下流へ運ぶ。

**良かった結果:** 外部平均L2 5.69%、左応答方向cos 0.896、右0.996。v14で逆向きだった左応答を正方向へ修正した。

**良くなかった結果:** 応答量比は左0.203、右0.449で強く減衰。左/anchorはDimension-UNOを超えなかった。

**残すもの:** 解析真空場を構造から応答へのcarrierとして使う設計。

#### v26 causal intervention audit — 診断採用

**意図:** R2のどこで応答が減衰するか、shortcutとPCA損失を介入で切り分ける。

**確認結果:** Aφ shuffleで出力が7–22%変化し、Pabs shuffleは約2–5%。Aφ/Pabs PCAは構造差分energyを99.8%以上保持しており、PCA自体は主因ではなかった。最も大きい誤差はvacuum→Aφ linkにあった。

**残すもの:** 中間場shuffle、truth差し替え、stage response transportを今後の標準診断にする。

#### v27 strict causal OOF — 停止

**意図:** downstream shortcutを禁止し、structure-group OOF予測だけで因果経路を強制する。

**良かった結果:** Pabs shuffle依存は2.03%から7.41%へ増え、経路依存は強まった。右ケースは改善した。

**良くなかった結果:** internal test L2は3.38%から7.58%、外部平均は5.69%から7.22%へ悪化。媒介を強制しても不正確な中間場誤差が累積した。

**再開条件:** 各中間場のaccuracyとcalibrationが十分で、strict bottleneckによる誤差伝播を抑えられる場合。

#### v28 root-cause audit — 診断採用

**意図:** 左非対称応答が平坦になる原因を、global SDF embedding、field PCA、Pabs、plasma headに分解する。

**確認結果:** global SDF埋め込みはコイル移動差を強く縮退させ、通常配置field subspaceとPabs-only downstreamも応答を減衰させた。これがv29の「空間per-coil特徴・full field・複数物理場の下流直結」へつながった。

### Phase 4 — v29で局所構造応答を初めて実用水準まで回復: v29–v34

#### v29 local-field SDF operator — 採用

**意図:** 各コイルの位置を保ったSDF/mask、PCAなしfull field、Aφ・Pabs・真空場の下流直結で構造情報をBohmまで保持する。

**良かった結果:** 左/anchor/右L2は3.25%/1.23%/3.05%。左/右応答量比0.753/0.815、方向cos 0.986/0.993。3 seedで再現し、従来の左右平坦化を大幅に解消した。

**残る制約:** 左gainは事前基準0.8にわずかに未達。これは半径移動ケースの結果であり、高さ差動へ同じ精度を保証しない。

**残すもの:** per-coil spatial encoder、full-field physical carrier、複数場のlate connection、構造単位split。

#### v31 individual size/height direct COMSOL — 部分採用

**意図:** v29が半径移動以外の個別サイズ・高さ変化にも反応するか確認する。

**結果:** 個別sizeはSDF 1.170%、Dimension 1.141%で差が小さい。個別heightはSDF 1.720%、Dimension 4.420%、SDF gain 0.832、cos 0.988で明確に良好。

**解釈:** SDF優位性は構造変化がCOMSOL応答を十分変える場合に現れる。sizeケース単独は物理応答が小さく、モデル比較に弱い。

#### v32 size-gradient / combined-gradient — 部分採用

**意図:** 左から右への連続size変化と、size+height複合変化を評価する。

**結果:** size-only COMSOL変化は0.377%で小さい。combinedではCOMSOL 6.209%、SDF 2.096%、gain 0.342、cos 0.983。方向は合うが量を過小評価した。

**残すもの:** 外部ケースはまずCOMSOL変化量gateを通し、変化が小さいケースを優位性主張に使わない。

#### v33/v34 height-only levels — 部分採用

**意図:** sizeを固定して高さ差動だけをMild/Strongの2水準で確認する。

**良かった結果:** COMSOL変化2.880%/5.882%に対しSDFは1.183%/2.288%。方向cos 0.989/0.991で、変形強度を2倍にすると予測応答も1.93倍となり順序と傾向を捉えた。Strong L2はSDF 3.353%、Dimension 4.689%。

**良くなかった結果:** 応答量比は約0.416/0.394で、振幅の約60%が不足した。

**重要な位置づけ:** 以降のv35–v41は、この高さ差動振幅を改善できるかを検証したdevelopment系列である。

### Phase 5 — 汎用objectモデルを複雑化しても高さ振幅はplateau: v35–v38

#### v35 query-aware / v36 additive response — 部分採用

**意図:** query/condition-aware late aggregation、paired structural loss、共有単コイル応答の加算で高さ差動へ転移するか確認する。

**良かった結果:** ordinary structure holdoutとanchorは小幅改善。方向cosは約0.99を維持した。

**良くなかった結果:** v36 gainはMild 0.417、Strong 0.396でv29から実質不変。内部pair応答が良くても、教師にないwithin-structure differential heightへ転移しなかった。

**残すもの:** shared object weights、paired delta loss、query-aware aggregationは汎用設計として有用。ただし高さ精度改善の根拠にはしない。

#### v37 interaction-set / wafer-query — 部分採用

**意図:** 明示的coil pair interactionとwafer位置から各コイルへのrelative queryを追加する。

**良かった結果:** query variantはinternal test L2約1.181%まで改善。interaction variantはStrong gainを0.405まで小幅改善。順序不変性も確認した。

**良くなかった結果:** external gainは約0.37–0.42でplateau。wafer-queryはanchorを改善する一方、構造応答量を減らした。

**残すもの:** v37 interaction ensembleをv38の凍結baseとして利用。新しいgeometry encoderを増やす方向は停止。

#### v38 shared-single-coil low-rank — 現行baselineとして採用

**意図:** frozen v37の絶対分布を保ち、shared single-coil encoderから5 POD modeの小さな構造補正だけを学習する。

**良かった結果:** response gainはMild 0.430、Strong 0.428で後期系列の最大。3 seed、train-only PCA/POD、外部case非選択を維持した。Strong L2も3.320%へ改善。

**良くなかった結果:** 改善量は0.013/0.023と小さく、理想1.0から遠い。内部pair gainも縮小し、single-coil分解は教師だけでは一意でない。

**残すもの:** 現行点予測baseline、低rank出力、coverage/null-space診断の基礎。

### Phase 6 — 厳密source・経路・Volterra化で識別不能性を確認: v39–v41

#### v39A/B exact-source EM bottleneck — 診断採用、予測器は停止

**意図:** raw SDF/vacuum shortcutが高さ応答を抑えている仮説を検証し、analytic Aφ sourceとsource-orthogonal residualへfactorizeする。

**良かった結果:** internal labelled pairのAφ gainは約1.00、方向cos約0.99。厳密source表現そのものは正常に学習できた。

**良くなかった結果:** external gainはv39A 0.408/0.395、v39B 0.347/0.336でv38より悪化。shortcutだけが原因という仮説を棄却した。

**再開条件:** 高さ差動modeを拘束する磁場差分教師、PDE residual、または同条件構造pairが利用できる場合。

#### v40-P geometry path — 停止

**意図:** train構造間secantからfeature-space vector fieldを学び、高さ外挿経路へ積分する。

**結果:** gain 0.417/0.414、L2 1.888%/3.394%。validation optimumがepoch 2–4で、未知構造へ転移しなかった。

**判定理由:** 高容量pathが識別可能な教師方向を増やすわけではない。

#### v40-G local-frame Green — 部分採用

**意図:** global raster/PCAを捨て、exact geometryとcoil-local解析場で並進・サイズ・高さに共通な局所kernelを学ぶ。

**良かった結果:** internal pair gainはval 0.219→0.320、test 0.369→0.494。外部L2はMild 1.653%、Strong 3.062%へ改善した。

**良くなかった結果:** anchorは1.186%→1.455%へ悪化し、external gainは0.424/0.413でv38を超えなかった。

**残すもの:** local-frame表現は有効な候補部品。ただし現状では最終prediction headにしない。

**再開条件:** base/anchorを厳密保持したままlocal-frame branchを補助入力として使える設計、かつ内部・外部gainの両方を事前gateで改善できる場合。

#### v41 K1-only / conditional Volterra–Jacobian — 停止、診断採用

**意図:** 共有一次kernel、低rank二体相互作用、condition-dependent Jacobianをcase-levelで学習し、単コイル分解の非一意性を解消する。

**良かった結果:** v38 anchorを数値的に完全保持。ensembleとnull-space/conformal区間により、未識別ケースで不確かさが広がることを明示した。

**良くなかった結果:** K1 gain 0.418/0.419、CVJ 0.416/0.418でv38未満。condition cross-fit RMSEはtruth RMSの約91–106%で、運転条件と構造効果を安定分離できなかった。外部区間半幅約8%は対象COMSOL変化2.9%/5.9%より広く、点予測には使えない。

**判定理由:** 個別高さteacher rank 0、同一条件crossなしのまま、kernel次数や条件gateを増やしても差動Jacobianは同定されない。

**再開条件:** matched-condition構造pair、個別構造教師、またはnull-spaceを縮める物理制約のいずれかが導入される場合。

## 良かった結果から残す設計原則

1. 構造はunion/global vectorではなく、per-coil objectとして保持する。
2. SDFだけでなく、解析Aφ/Br/Bzを構造から応答への物理carrierとして使う。
3. 絶対分布と構造差分を別経路・別指標で扱う。
4. outputはtrain-only PODで低rank化し、小データでの自由度を抑える。
5. split、scaler、PCA、POD、checkpoint選択はstructure holdoutとtrain-only統計で固定する。
6. 絶対L2だけでなく、response gain、direction cosine、anchor、seed分散を同時に見る。
7. 外部ケースのCOMSOL変化が小さい場合は、モデル優位性評価に使わない。
8. 予測器と適用範囲判定を分離し、低被覆modeでは棄却できるようにする。

## 良くなかった結果から禁止する繰り返し

1. 個別高さteacher rank 0のまま、層数・hidden幅・POD rank・loss重みだけを変更しない。
2. 外部Mild/Strongに合わせたgain係数、seed選択、後処理calibrationを行わない。
3. anchor絶対L2の改善を構造応答改善とみなさない。
4. internal family pair gainだけで、within-structure differential modeの成功を主張しない。
5. 磁場targetを追加しただけで物理整合性が得られたとみなさない。
6. strict bottleneckを、上流場の誤差評価なしに強制しない。
7. 「SDFで入力可能」を「COMSOL応答を学習済み」と言い換えない。

## 今後の改善案を開始する前の判断ゲート

新規案は実装前に次の5問へ回答する。

1. **何が欠けているか:** 入力表現、出力basis、geometry→response Jacobian、運転条件分離のどれか。
2. **教師から識別可能か:** 新しいmoduleの自由度を現在の教師lossが一意に拘束できるか。
3. **既存停止案との違い:** v39 source化、v40 path/local-frame、v41 Volterraと何が本質的に違うか。
4. **成功指標:** internal structure holdoutと外部development stressの事前gateを数値で固定したか。
5. **失敗時の学び:** 不合格でもどの仮説を棄却できるか。

## 現時点の推奨改善優先順位

### 追加教師・PDE制約なし

1. v38を点予測baselineとして固定する。
2. geometry-mode/source-field coverageとnull-spaceを推論時に計算する。
3. 最適化探索を高被覆modeへ制約し、低被覆では警告・棄却する。
4. 完全未使用の構造familyを別に確保し、三つの範囲の評価規約そのものを検証する。

### 将来、物理制約または教師設計を許す場合

1. 目的を「高さケースへ合わせる」ではなく「差動Jacobianのnull-spaceを縮める」と定義する。
2. matched-conditionの構造cross、個別coil perturbation、またはMaxwell/輸送残差のどれが必要null-spaceを拘束するか事前解析する。
3. v40-G local-frameまたはv41 K1/Volterraは、その新しい識別情報を受けるoperator候補として再評価する。

## 評価ケースの扱い

- v14–v29の左右半径移動ケースと、v31以降のsize/heightケースは介入が異なるため、response gainを直接順位比較しない。
- 高さMild/Strongはv35以降に繰り返し観察済みであり、development stress testであって未使用最終testではない。
- 学会では、`記述可能範囲`、`教師被覆範囲`、`検証済み推論範囲`を別の図・別の用語で示す。

## 主要証拠

- `uno_structure_target_retrained_v14/VALIDATION_REPORT.md`
- `uno_sdf_retraining_feasibility_v15/feasibility_summary.json`
- `uno_sdf_magnetic_field_v21/VALIDATION_REPORT.md`
- `uno_two_route_accuracy_v25/VALIDATION_REPORT.md`
- `uno_r2_causal_bottleneck_v26/diagnostic_summary.json`
- `uno_strict_causal_oof_v27/validation_conclusion.json`
- `uno_local_field_operator_v29/VALIDATION_REPORT.md`
- `uno_local_field_size_height_v31/VALIDATION_REPORT.md`
- `uno_local_field_height_gradient_levels_v34/VALIDATION_REPORT.md`
- `uno_additive_response_v36/VALIDATION_REPORT.md`
- `uno_interaction_query_operators_v37/VALIDATION_REPORT.md`
- `uno_shared_coil_lowrank_v38/VALIDATION_REPORT.md`
- `uno_exact_source_em_bottleneck_v39/VALIDATION_REPORT.md`
- `uno_local_frame_green_v40/VALIDATION_REPORT.md`
- `uno_conditional_volterra_jacobian_v41/VALIDATION_REPORT.md`

