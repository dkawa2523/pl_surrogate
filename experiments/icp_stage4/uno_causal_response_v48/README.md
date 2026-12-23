# ICP UNO v48: fixed 957-case / 200-epoch / three-seed comparison

This directory is an isolated evaluation study. It does not modify the formal
conference model or any module under `src/`.

## Comparison contract

- Dataset: `data/outputs_icp_stage4_plus_v43_vacuum_q3_v45`
- Cases: 957
- Fixed split: `split_membership.json` (train 685 / validation 136 / test 136)
- Epochs: 200 for every newly trained model
- Seeds: 411, 823, 1237
- Shared main objective: the adopted plasma-only Huber objective with density
  shape/inventory decomposition
- Shared optimizer: AdamW, learning rate 3e-4, cosine schedule, batch size 16
- Shared checkpoint rule: the adopted validation spatial objective, evaluated
  every epoch after the same warm-up
- Test policy: the 136 test cases are used only after checkpoint selection

The two already completed seed-1237 formal runs are exact matches for this
contract and are referenced rather than recomputed. Every other variant/seed
combination is trained anew.

## Variants

| ID | Representation and training change | Purpose |
|---|---|---|
| D0 | Formal Dimension UNO | Dimension-parameter control |
| E0 | Formal union-SDF UNO | Adopted SDF control |
| E1 | Per-coil SDF + vacuum field; supervised Aphi/Pabs bottleneck | Test an explicit electromagnetic carrier between geometry and plasma |
| E2 | E1 + matched structural-response loss + absolute-error CVaR | Test response direction/amplitude and hard-case learning |
| E3 | E2 + global density-inventory modulation | Test whether density amplitude can be recovered without changing the physical output variables |

E1--E3 still predict exactly `ne`, `ni`, `Te`, and `phi`. The COMSOL
`Aphi_real`, `Aphi_imag`, and `P_abs` arrays are auxiliary training targets;
they are not inference inputs. All auxiliary scaling statistics are fitted on
the fixed 685-case training split only.

## Reproduction

From the repository root with the Torch environment available:

```powershell
.\.venv-torch\Scripts\python.exe experiments\icp_stage4\uno_causal_response_v48\prepare_assets.py
.\.venv-torch\Scripts\python.exe experiments\icp_stage4\uno_causal_response_v48\run_study.py --stage generate
.\.venv-torch\Scripts\python.exe experiments\icp_stage4\uno_causal_response_v48\run_study.py --stage run
```

Run only a subset with, for example:

```powershell
.\.venv-torch\Scripts\python.exe experiments\icp_stage4\uno_causal_response_v48\run_study.py --stage run --variants E1_causal_em --seeds 411
```

The two-epoch integration test is generated with `--smoke`. Final configs and
the machine-readable contract are under `configs/final/` and
`configs/comparison_contract.json`. Final outputs are written under
`runs/icp_uno_causal_response_v48/final/`.

## Final statistical comparison

Report a model only after all three seeds are complete. For each metric show
the seed median and seed range (or a bootstrap 95% interval), not the best
seed. The primary accuracy table must include:

1. all 136 test cases;
2. the 75 unknown-structure cases as a fixed subset;
3. the gap/topology subset and the height/size/rank subset separately;
4. the three 00 cases separately for `ni` and Bohm flux;
5. matched structure-response direction and gain relative to COMSOL.

The acceptance decision is paired by seed. E1/E2/E3 must beat E0 on the
unknown-structure median and tail without materially degrading the ordinary
test median. SDF superiority over dimensions is claimed only if the
three-seed paired result is consistent; a single favorable seed or selected
00 case is not sufficient.
