# isolated v40-P validation

## Overall assessment: ready to share as a negative pilot result

Decision gate: **stop** (required both external response gains >= 0.60).

## Verified results

- Mild response gain: 0.4172 (v38: 0.4296)
- Strong response gain: 0.4135 (v38: 0.4280)
- Mild profile L2: 1.8884% (v38: 1.8741%)
- Strong profile L2: 3.3938% (v38: 3.3202%)
- Response direction cosine: 0.9906 / 0.9939
- Three checkpoints were selected at internal epochs [2, 4, 3].

## Methodology and guardrails

- The frozen v38 absolute prediction is preserved at the anchor.
- v40-P learns only a five-mode structural delta using directed train-structure pairs.
- External individual-height cases were not used for training, checkpoint selection, seed selection, or calibration.
- They are a previously observed development stress test and are not a pristine final test set.
- No additional COMSOL teacher data or PDE residual constraint was used.

## Interpretation

The vector field fitted train secants but did not generalize to held-out structures. Its validation optimum occurred almost immediately, and the external height-response amplitude remained on the v38 plateau. The result rejects this high-capacity feature-space path formulation; it does not reject every possible coil-local continuous operator.
