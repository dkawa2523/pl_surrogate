# Linear density preprocessing: physics-resolved validation

## 論文での主張

本検証が示すのは、線形密度の規格化は物理変換ではなく、multi-field回帰の数値条件と物理量間の実効loss重みを変える操作だという点である。したがって、選択基準は総合L2だけでは不十分であり、壁近傍密度、ne/niの差で決まる空間電荷、低密度情報、正値性を独立に確認する必要がある。

## 検証仮説

1. **中心分布の解像度**: min–maxは極大値に範囲を支配され、密度分布の中央50%を狭い正規化範囲へ押し込む。robustは中央値/IQRを使うため中央分布を最も広く表現する。
2. **暗黙のloss重み**: 本学習は正規化空間のHuber loss（$\delta=1$）を使う。$y'=(y-b)/a$ とすると、二次領域の物理誤差係数は $a^{-2}$、一次tailは $a^{-1}$、遷移する物理誤差は $|\hat y-y|=a$ となる。したがってstd/IQR/rangeはne/niとTe/phiの実効重みとrobust性の境界を同時に変える。
3. **mask整合性**: plasma外部のゼロを統計量に含めると、学習対象であるplasma領域と異なる母集団で中心・尺度を決めるため、効果はarchitecture依存になる。
4. **電荷整合性**: 同じ絶対下限でもneとniで変更される点数が異なる。したがってfloorは、学習前から $n_i-n_e$ を変え得る。
5. **領域別妥当性**: CCPでは壁近傍の強勾配・電荷分離が重要なので、全域L2の改善だけでは採用しない。

## Controlled protocol

- 固定分割: train 54 / validation 11 / test 13。
- checkpoint選択はvalidationのみ。testは最終評価専用。
- ne/niはidentity、Teはlog1p+plasma z-score、phiはidentity+plasma z-scoreで固定。
- supervised lossは全条件で正規化空間のHuber（delta=1）、uniform-by-group、同じ境界・gradient・multiscale係数に固定。
- 予測はinverse transform後の物理単位に戻し、元の未打ち切りCOMSOL真値と比較。
- 境界指標はplasma maskから2 grid cellsの帯域。sheath-sensitive proxyであり、Debye長や電荷分離から決めたsheath幅ではない。
- bootstrap 95%区間は固定13 testケースの有限標本だけを表し、学習seed不確実性は別の3-seed図で示す。

## 比較したLinear密度前処理

| 名称 | 変換式 | 統計量の領域 | 検証する論点 |
|---|---|---|---|
| plasma z-score | $(n-\mu_{p})/\sigma_{p}$ | trainのplasma点のみ | 基準 |
| robust plasma | $(n-\mathrm{median}_{p})/\mathrm{IQR}_{p}$ | trainのplasma点のみ | 外れ値感度と中央分布の解像度 |
| min–max plasma | $(n-n_{\min,p})/(n_{\max,p}-n_{\min,p})$ | trainのplasma点のみ | 極値による圧縮 |
| all-cell z-score | $(n-\mu_{all})/\sigma_{all}$ | plasma外ゼロを含むtrain全点 | maskと統計母集団の不整合 |
| lower floor | $\max(n,n_{\min})$の後にplasma z-score | trainのplasma点のみ | 正値性と真値歪みのtrade-off |

## 物理指標

- 物種ごとの密度誤差: $E_{n_s}=\|\hat n_s-n_s\|_2/\|n_s\|_2$、$s\in\{e,i\}$。総合密度は $E_n=\sqrt{E_{n_e}E_{n_i}}$ とし、一方の物種だけで結論が決まらないようにする。
- 境界密度誤差: plasma maskの境界から2 grid cellsに同じ $E_n$ を適用する。壁近傍強勾配に感度を持つが、物理的sheath幅とは同一視しない。
- 空間電荷整合性: $\Delta\rho_n=(\hat n_i-\hat n_e)-(n_i-n_e)$ とし、$E_\rho=\mathrm{RMS}(\Delta\rho_n)/\mathrm{RMS}[(n_i+n_e)/2]$。真の電荷が小さい準中性領域でも分母が発散しない。
- Interior空間電荷: plasma maskを4近傍で10回erosionした領域に $E_\rho$ を適用する。quasineutral-core-sensitive proxyであり、電荷比から定義したbulk領域ではない。
- 低密度誤差: 真値 $n_s<10^{13}$ m$^{-3}$の点だけでRMSEを計算し、固定値 $10^{13}$ m$^{-3}$で規格化する。局所peakを分母にしないため、弱信号での不安定な相対誤差を避ける。
- Floor歪み: 学習器を介さず $n_s^{\mathrm{floor}}=\max(n_s,n_{\min})$ を真値へ適用し、密度誤差と $E_\rho$ を計算する。これは前処理が導入する不可避な下限誤差である。

## 結果の読み方

1. `00_validation_logic`: 何を独立検証したか。
2. `03_scaling_mechanism`: raw密度分布と、各scalerが中央分布の数値解像度をどう変えるか。
3. `04_paired_physical_effects`: 同じtestケースにおける基準比。1未満が改善、1超が悪化。横棒はcase-bootstrap 95%区間。
4. `05_cutoff_physical_validity`: floorが変更する点数、ML以前の真値歪み、境界・低密度誤差を一続きに読む。
5. `06_multiseed_robust_confirmation`: robustの改善が学習初期値を変えても維持されるか。
6. `07_training_loss_conditioning`: scalerが初期loss balanceと密度groupの学習過程をどう変えたか。

## 定量結果

- neの物理IQRが占める正規化幅: mean/std fitted on plasma cells (reference)=0.778, median/IQR fitted on plasma cells=1.000, min/max fitted on plasma cells; maps to [0,1]=0.094, mean/std fitted on all cells incl. exterior zeros=0.922。min–maxは中央分布を最も圧縮する。
- neのHuber二次領域における暗黙の物理誤差重み（plasma z-score比、明示loss係数適用前）: mean/std fitted on plasma cells (reference)=1.000×, median/IQR fitted on plasma cells=1.653×, min/max fitted on plasma cells; maps to [0,1]=0.015×, mean/std fitted on all cells incl. exterior zeros=1.405×。
- FFNOのepoch-0 supervised group lossに占める密度割合: plasma z-score=34.2%、robust=40.5%、min–max=1.6%、all-cell z-score=37.0%。
- floor 1e+12 m^-3が変更するtrain plasma点: ne=0.983%、ni=0.0079%。
- floor 1e+13 m^-3が変更するtrain plasma点: ne=6.852%、ni=0.1274%。
- floor 1e+14 m^-3が変更するtrain plasma点: ne=21.033%、ni=13.1643%。
- floor 1e12 m^-3を真値へ適用するだけで生じるcase-median歪み: ne=0.0012%、ni=0.0002%、空間電荷/密度=0.0012%。
- floor 1e13 m^-3を真値へ適用するだけで生じるcase-median歪み: ne=0.0926%、ni=0.0061%、空間電荷/密度=0.0919%。
- floor 1e14 m^-3を真値へ適用するだけで生じるcase-median歪み: ne=2.0367%、ni=0.8669%、空間電荷/密度=1.4842%。
- seed 412のFFNO密度誤差: robust/plasma z-score=0.962 (95% case-bootstrap 0.926–1.006; case wins 9/13)。

### 3-seed robust / z-score

| Model | Density | Boundary | Space charge | Interior charge |
|---|---:|---:|---:|---:|
| FFNO | 0.917 (0.962, 0.882, 0.908) | 0.843 (0.832, 0.822, 0.877) | 0.897 (0.872, 0.926, 0.893) | 0.881 (0.879, 0.864, 0.901) |

表は3-seed幾何平均、括弧内はseed 412/823/1237。1未満がrobustによる改善。
- FFNOの3-seed幾何平均: Density field=0.917、Near-wall boundary=0.843、Space charge (all plasma)=0.897、Interior space charge=0.881。判定: 全seed・全物理指標で改善。

## 論文本文に使える論理

電子・イオン密度の前処理効果を、物理変換と数値規格化に分離して調べた。ne/niは全条件で線形のままとし、scalerの種類、統計量をfitする空間領域、下限値だけを変更した。固定したtrain/validation/test分割とvalidation-only checkpoint選択を用い、inverse transform後の予測を元の未打ち切りCOMSOL場と比較した。評価は全域密度誤差に加え、壁近傍2セルの密度誤差、全域およびinteriorの空間電荷誤差、低密度誤差、負密度率で構成した。これにより、最適化条件の改善と、前処理が真値へ導入する物理歪みを分離した。

Affine scalerは線形密度場の物理的意味を変えない一方、正規化Huber lossの物理誤差scaleを変える。特にmin–maxはデータ極大値によってscaleが決まり、密度channelの局所二次loss係数をplasma z-scoreの約1.5%へ低下させた。robust scalingは中央分布の解像度と密度lossの実効重みを増すが、その予測効果はarchitecture依存であった。したがって、scalerは分布形だけで選ばず、同一ケース対比較、複数seed、壁近傍および空間電荷保持で採否を決める。

同一の絶対floorはneとniで異なる割合の点を変更するため、準中性に近い領域でも学習前から人工的な $n_i-n_e$ を作り得る。本データでは $10^{12}$ m$^{-3}$は物理歪みが小さく正値保証用の安全側候補であるが、精度向上の手段とはみなさない。$10^{13}$ m$^{-3}$以上では低密度情報の損失が明瞭となり、$10^{14}$ m$^{-3}$は壁近傍誤差と空間電荷歪みの両方から棄却される。

## English figure captions

- **Figure 1 (`00_validation_logic`)**: Physics-resolved validation protocol. Predictions are inverse-transformed to physical units and evaluated against the original unclipped COMSOL fields. The two-cell boundary band is a reproducible sheath-sensitive proxy, not a measured sheath width.
- **Figure 2 (`03_scaling_mechanism`)**: Mechanism by which affine scaling changes multi-field learning. The panels show the training-density CDF, affine maps of the same linear electron-density field, and the local quadratic physical-error coefficient implied by normalized Huber loss.
- **Figure 3 (`04_paired_physical_effects`)**: Paired physical-space error ratios relative to plasma-only z-score. Points are paired medians over the same 13 test cases and bars are 95% case-bootstrap intervals; intervals exclude training-seed uncertainty.
- **Figure 4 (`05_cutoff_physical_validity`)**: Physical validity of lower density floors. Equal floors modify different fractions of electron and ion density points, causing irreducible field and space-charge distortion before surrogate training.
- **Figure 5 (`06_multiseed_robust_confirmation`)**: Three-seed paired confirmation of robust scaling. Colored points denote training seeds and black diamonds denote geometric means across seeds; ratios below unity favor robust scaling.
- **Figure 6 (`07_training_loss_conditioning`)**: Training-loss conditioning induced by the density scaler. Initial density-group shares expose cross-field loss imbalance, while normalized histories separate initial weighting from subsequent convergence.

## 採用判断

- **共通既定値**: plasma領域z-score、floorなし。物理maskと統計量の母集団が一致し、architecture間で最も保守的。
- **robust**: FFNOでは3 seed×4物理指標のすべてが改善したため、FFNO専用設定として採用可能。POD-DeepONetは平均的に悪化し、DenseMLPは3-seed平均が改善してもseed 1237で密度・境界が悪化したため、両者の共通設定にはしない。
- **min–max**: 極値がscaleを支配して中央分布を圧縮し、FFNOで大幅悪化したため棄却。
- **all-cell z-score**: plasma外ゼロを統計量へ混ぜるため、物理maskと不整合。architecture依存の偶発的改善を一般化しない。
- **floor $10^{12}$ m$^{-3}$**: 正値保証が必須な場合の安全側候補。精度改善ではなく数値的な出力制約として位置づける。
- **floor $10^{13}$ m$^{-3}$以上**: ne/niを非対称に改変し、低密度情報と空間電荷を歪めるため一般設定にはしない。$10^{14}$ m$^{-3}$は棄却。

## 論文で言えないこと

- 本結果はsurrogateがCOMSOL解を再現する能力の検証であり、COMSOL物理モデル自体の実験的妥当性を証明しない。
- 2-cell境界帯を物理的sheath幅とは呼ばない。sheath-resolved主張にはDebye長または電荷分離に基づく領域定義が別途必要。
- 3 model architecturesは広がりを与えるが、他データセット・ガス種・圧力範囲への普遍則ではない。

## 一次文献との位置づけ

- 引用用BibTeX: [references.bib](references.bib)
- Olthoff & Greenberg, *The Gaseous Electronics Conference RF Reference Cell—An Introduction*, J. Res. NIST 100, 327 (1995), https://doi.org/10.6028/jres.100.025 — GECセルを再現性比較の共通基盤として位置づける。
- Surendra, *Radiofrequency discharge benchmark model comparison*, Plasma Sources Sci. Technol. 4, 56 (1995), https://doi.org/10.1088/0963-0252/4/1/007 — 同一条件でも密度など物理量ごとにモデル差が異なることを示す。
- Turner et al., *Simulation benchmarks for low-pressure plasmas: capacitive discharges*, Phys. Plasmas 20, 013507 (2013), https://doi.org/10.1063/1.4775084 — 規定条件、独立コード、統計的不確実性を伴うbenchmark方法論。
- Lieberman, *Analytical solution for capacitive RF sheath*, IEEE Trans. Plasma Sci. 16, 638 (1988), https://doi.org/10.1109/27.16552 — CCPでsheath電荷・電圧関係を独立に扱う物理的背景。
