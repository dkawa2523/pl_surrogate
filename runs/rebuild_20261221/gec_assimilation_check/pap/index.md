# FFNOによるPAP疑似計測の条件探索

held-out test COMSOL電子密度から作った単一高さのPAP半径方向疑似計測に対し、
学習済みFFNOをCPUで反復評価して `PP0`, `PA`, `gamma` を探索する学会発表用例題です。

![PAP inverse summary](pap_inverse_summary.png)

## 例題の目的

PAPは吸収共鳴から局所電子密度を求める診断です。本例題ではプローブを一定高さで半径方向へ走査した
19点の電子密度に、FFNO予測が最も合う運転条件を求めます。厳密な未知物理係数の同定ではなく、
観測した密度profileを再現する `PP0`, `PA`, `gamma` の条件チューニングを目的にします。

探索条件を $\theta=(PP0,PA,gamma)$、PAP疑似計測を $n_e^{\mathrm{PAP}}(r_i)$ とすると、目的関数は

$$
J(\theta)=
\frac{\sqrt{\sum_i[ n_e^{\mathrm{FFNO}}(r_i,z_{\mathrm{PAP}};\theta)-n_e^{\mathrm{PAP}}(r_i)]^2}}
{\sqrt{\sum_i[n_e^{\mathrm{PAP}}(r_i)]^2}}.
$$

電子密度は物理単位の線形値を使い、対数変換や追加の補正係数は使いません。
`--z-mm`で計測高さを変更でき、補間stencilがplasma外へ出る位置はエラーとして除外します。

## 固定した問題設定

| 項目 | 設定 |
|---|---|
| 疑似真値 | held-out test `case_td030_pa050_pp0_3_gamma_007__steady` のCOMSOL電子密度 |
| PAP位置 | `z=12.7 mm`, `r=0..90 mm`, 19点 |
| ノイズ | 各点に固定seedの乗算Gaussianノイズ、標準偏差 5.0%、±10%でclip |
| 探索変数 | `PP0: 1–5 W`, `PA: 0.05–0.20 Torr`, `gamma: 0.04–0.10` |
| 固定条件 | `Td=0.3`、構造固定 |
| 探索 | TPE、20 trial、CPU FFNO |
| 目的関数 | 線形電子密度profileのrelative L2（対数変換なし） |

本caseとPAP高さは、初期profileとの形状差を明瞭に示す発表例として選択しています。
モデル精度の集約評価やcheckpoint選択には使用していません。

右図は探索変数を各探索範囲で0–1正規化してPCAし、20個の実評価log-lossをPC1–PC2平面で
Gaussian kernel平滑化した表示用応答曲面です。図を読みやすくするため、PC1–PC2表示範囲全体を推定値で塗りつぶしています。
trial点が疎な端部は表示用の平滑化推定であり、最適化で直接評価した値ではありません。
PC1とPC2の累積寄与率は 89.1%です。

`Td`は本データで構造IDと完全に対応しているため、固定構造のまま連続変化させていません。
`Td`を探索する場合は対応構造も同時に切り替える離散・混合変数問題として別に扱う必要があります。

## 結果

| 条件 | PP0 [W] | PA [Torr] | gamma | PAP loss [%] |
|---|---:|---:|---:|---:|
| 真値 | 3 | 0.05 | 0.07 | 65.195 |
| 初期値 | 1.5 | 0.18 | 0.08 | 66.695 |
| TPE最良 | 4.986 | 0.138 | 0.04057 | 63.062 |

最良値はtrial 18で得られ、真値入力時lossの10%以内へ初めて到達したのはtrial 1です。

振幅を除いた正規化形状誤差は、初期 40.82%から TPE最良 39.93%へ低下しました。
最大密度の半径位置は、COMSOL真値 10.0 mm、初期FFNO 15.0 mm、最適化後FFNO 15.0 mmです。

TPE最良profileのノイズなしCOMSOL真値に対するrelative L2は 62.285%です。
最良条件が元のCOMSOL条件と完全には一致しないのは、観測ノイズ、FFNO近似誤差、
および単一高さの電子密度だけでは `PP0`, `PA`, `gamma` の組合せに等価性が残るためです。
したがって、発表では「真のパラメータを一意同定した」ではなく、
「PAP profileを真値入力時のFFNO誤差床と同程度まで高速に再現した」と結論づけます。

TPEによるFFNOの20回探索は 2.23 sです。
同数のCOMSOL逐次評価は既存ケース平均から約 1.58 hと推定され、
online探索の推定高速化は約 2538倍です。
COMSOL時間と高速化は既存ケース時間に基づく推定であり、新規COMSOL探索を実行した実測値ではありません。

数値データ: [疑似PAP計測](pap_observation.csv) / [全trial](trials.csv) / [summary](summary.json)

## 参考

- [プラズマ吸収プローブによるプロセスプラズマの電子密度測定](https://doi.org/10.1585/jspf.78.998)
- [COMSOL GEC-CCP example: mid-gap radial electron-density profile](https://doc.comsol.com/6.4/doc/com.comsol.help.models.plasma.argon_gec_ccp/argon_gec_ccp.html)
