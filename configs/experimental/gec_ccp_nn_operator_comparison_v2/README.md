# GEC-CCP NN / Neural-Operator Comparison v2

These configs use the validation-selected POD coefficient branch with the
common dataset, 54/11/13 split, preprocessing, spatial loss and validation
selection used by the current comparison generator.

## Adopted POD-DeepONet recipe

```yaml
model_cfg:
  hidden: [192, 192]
  branch:
    activation: gelu
    activate_last_hidden: true
    descriptor:
      mode: raw
      condition_dim: 4
      dim: 114
      normalization: none
```

The branch applies GELU after both hidden layers. Validation-only tuning
selected this recipe over train-only descriptor z-score candidates.

Evidence from three seeds is retained under
`runs/gec_ccp_pod_branch_tuned_v2`: validation objective
`0.063080 ± 0.005481`, test quality error `0.001169 ± 0.000242`, and plasma
R2 `0.999010 ± 0.000166`.  Test metrics were read only after the branch was
selected by validation.

## Recorded runs

The run directories retain their recorded configurations and results. New
executions use the current generator and checkpoint format.

## Regenerate

```powershell
.\.venv-torch\Scripts\python.exe `
  scripts/prepare_gec_ccp_nn_operator_comparison_v1_configs.py `
  --out-config-root configs/experimental/gec_ccp_nn_operator_comparison_v2 `
  --run-root runs/gec_ccp_nn_operator_comparison_v2_current `
  --protocol-prefix gec_ccp_nn_operator_comparison_v2
```

## Run only the adopted POD model

```powershell
foreach ($seed in 411, 412, 413) {
 .\.venv-torch\Scripts\python.exe scripts/run_benchmarkrun_ext0520.py `
  --sizes 78 `
  --seeds $seed `
  --models deeponet_pod `
  --config-root "configs/experimental/gec_ccp_nn_operator_comparison_v2" `
  --run-root "runs/gec_ccp_nn_operator_comparison_v2_current" `
  --load-profile normal `
  --stop-on-failure
}
```

The already completed adopted run is documented in
`runs/gec_ccp_pod_branch_tuned_v2/review.md`; retraining is not needed merely
to use its validated result in the present comparison.
