# GEC-CCP training-size ablation v1

This experiment keeps the production interpolation validation and test cases
fixed at 11 and 13 cases. Only the original 54-case training partition is
reduced to 48, 36, and 24 cases.

The subsets are deterministic and nested (`24 ⊂ 36 ⊂ 48 ⊂ 54`). They are
selected by Kennard–Stone maximin sampling after independently min-max scaling
`PP0`, `Td`, `gamma`, and `PA`. This preserves broad condition-space coverage
without consulting targets, validation metrics, or test metrics.

Models use the adopted conference settings at seed 412:

- FFNO
- tuned POD-DeepONet (`deeponet_pod`)
- Global MLP
- Global ResMLP
- Global DenseMLP
- U-Net
- U-Net++
- FNO
- U-NO
- CNO
- DeepONet Plasma

Generate configs and manifests:

```powershell
.\.venv-test\Scripts\python.exe scripts\prepare_gec_ccp_training_size_ablation.py
```

Generate the eight additional comparison models:

```powershell
.\.venv-test\Scripts\python.exe scripts\prepare_gec_ccp_training_size_ablation.py `
  --models global_resmlp global_densemlp unet unetpp fno u_no cno deeponet_plasma
```

Run the nine experiments:

```powershell
$env:PYTHONPATH='src'
.\.venv-torch\Scripts\python.exe scripts\run_benchmarkrun_ext0520.py `
  --sizes 48 36 24 `
  --seeds 412 `
  --models ffno deeponet_pod global_mlp `
  --config-root configs/experimental/gec_ccp_training_size_ablation_v1 `
  --run-root runs/gec_ccp_training_size_ablation_v1 `
  --load-profile normal `
  --stop-on-failure
```
