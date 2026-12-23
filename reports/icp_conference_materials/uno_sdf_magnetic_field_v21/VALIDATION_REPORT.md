# Validation report

## Data and provenance checks

- Existing ignited cases: 359.
- Existing structure groups: 60.
- New COMSOL training cases: 0.
- Valid electromagnetic cells per case: 248,000 / 264,000.
- Original physical-plasma cells per case: 128,000 / 264,000.
- Training clip: 5 mT; affected valid training cells: 0.0195458%.
- All three independent evaluation cases are below the 5 mT training ceiling.
- Re-exported anchor COMSOL field versus the original teacher: relative L2 `2.3664e-6%`.
- Anchor SDF/source feature reproduction: maximum absolute difference `0.0`.

## Training checks

- Scaler scope: all grid cells from the structure-holdout training split only.
- Training-split target mean/std: `0.110954 / 0.619252 mT^2`.
- Loss mask: `none` (full grid; defined zero target outside valid EM support).
- Best validation epoch: 4 of 0–5.
- Best structure-holdout selection score: `0.0826122`.
- Test target R2: full grid `0.0492`; legacy physical-plasma metric `0.6088`.

The holdout target is squared amplitude and is not directly comparable to the final physical-`|B|` COMSOL L2 metrics.

## Independent COMSOL result

The magnetic-energy objective reduced shifted-case mean physical L2 from 84.6% (v18) to 66.7% (v21), but the predicted response magnitude remained only 1.91–2.02% of the COMSOL response. Delta-field relative errors were 99.79% (left) and 99.69% (right). This is a failed validation of structure response, not evidence for SDF superiority.

## Interpretation

The experiment separates two facts:

1. A magnetic-specific target/loss can improve the average amplitude field.
2. It does not, with the current 359-case representation and training contract, make the model learn the large local response to moving one coil.

The next technically justified change is a physics-augmented SDF branch using the deterministic unit-current vacuum field as an additional input or baseline plus a learned residual. A training-only scalar/spatial calibration check reduced errors to roughly 38–41%, but still failed the left-case no-response baseline; it was therefore not promoted to the final model or figures.

