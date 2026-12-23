# isolated v40-G validation

## Overall assessment: partial positive result; primary external-response gate failed

Decision gate: **stop** (required both external response gains >= 0.60).

## Verified results

- Mild response gain: 0.4244 (v38: 0.4296)
- Strong response gain: 0.4125 (v38: 0.4280)
- Mild profile L2: 1.6526% (v38: 1.8741%)
- Strong profile L2: 3.0616% (v38: 3.3202%)
- Internal median pair-response gain, val: 0.3204 (v38: 0.2188)
- Internal median pair-response gain, test: 0.4935 (v38: 0.3694)
- External response direction cosine: 0.9934 / 0.9943
- Three checkpoints were selected at internal epochs [1372, 605, 1532].

## Methodology and guardrails

- No global SDF raster or SDF PCA is consumed by v40-G.
- Exact layout CSV geometry and analytic unit-current fields define every coil-local token.
- External individual-height cases were not used for training, checkpoint selection, seed selection, or calibration.
- They are a previously observed development stress test and are not a pristine final test set.
- No additional COMSOL teacher data or PDE residual constraint was used.

## Interpretation

The coil-local representation improves held-out structure-pair response and absolute height-case profiles, so the representation change is useful. However, its external individual-height response amplitude remains on the v38 plateau. The primary unknown-height claim is therefore not established, and no external-case tuning is justified.
