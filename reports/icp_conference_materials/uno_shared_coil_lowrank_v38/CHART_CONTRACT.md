# v38 chart contract

## 00 Bohm profile comparison

- Question: Does the isolated v38 model reproduce the COMSOL Bohm-flux change for equal, mild-gradient, and strong-gradient coil heights?
- Takeaway target: Compare the full spatial profile directly; report both absolute relative-L2 error and shifted-minus-anchor response gain.
- Form: Three aligned profile panels with the corresponding coil geometry above each panel.
- Data: 20 wafer-radius bins for COMSOL, Dimension-UNO, interaction SDF v37, and the three-seed five-mode v38 correction ensemble; v38 seed spread is shown as a band.
- Palette: hard two-root cap—blue for v38, pink for v37, black/grey references; markers and line styles provide non-color distinction.
- Output: PNG and SVG; the PNG is the primary chat-visible result.

## 01 External metrics

- Question: Did v38 improve absolute error, response magnitude, and response direction without hiding a tradeoff?
- Form: Grouped bars for absolute error and response gain; focused-scale dot comparison for direction cosine.
- Reference: Response gain and direction cosine have an ideal value of 1.00.
- Output: PNG and SVG.

## 02 Internal learning

- Question: Was the model selected by internal structure-group evidence rather than the external height cases?
- Form: Per-seed validation/test error bars, internal pair-response gain boxplots, and validation-loss convergence curves.
- Data: 48 train, 6 validation, and 6 test structures; three seeds.
- Output: PNG and SVG.
