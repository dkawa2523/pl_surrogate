# Fixed U-Net comparison on GEC-CCP

[The plan](plan.yaml) compares the plain U-Net control A and the residual operator U-Net with FiLM off (B) and on (C). Each has a 220-epoch limit, or 660 epochs in total. The configuration seed is 412 and the effective training seed is 413. The fixed interpolation split uses 54 training, 11 validation and 13 previously inspected regression cases.

The two operator models retain intermediate GroupNorm and use `final_normalization: none`. A final-head GroupNorm had suppressed the input-dependent level in an earlier analytic check. FiLM off and on share their initial common tensors and epoch-zero predictions. These three runs compare specific configurations at a single seed.

## Run the current comparison

From the repository root with the [Torch installation](../../../README_mainline.md), choose a new or empty output directory.

```powershell
$python = ".\.venv-torch\Scripts\python.exe"
$base = "runs/rebuild_20261221/production/foundation/unet_comparison"
& $python experiments/foundation/run_unet_foundation_comparison.py --output-root $base
Get-Content "$base/winner_lock.json"
Get-Content "$base/acceptance.json"
```

The driver captures the package, drivers, recipes, plan and reference before training, then runs that copy. Data and dependencies remain external. The child process records its effective Torch settings. All candidates share the same preprocessing fitted on the training partition. The common validation objective assigns equal weight to the density, temperature and potential groups. Effective target weights for ne, ni, Te and phi are 1/6, 1/6, 1/3 and 1/3.

`validation_results.json` records the measurements from `train_split(evaluate_test=False)`. All three must provide valid, comparable validation scores. The lowest score wins, with ties resolved by fewer trainable parameters and then A/B/C. `winner_lock.json` identifies that checkpoint, its source, split and configuration. Only that saved winner predicts the 13 reserved cases. `acceptance.json` compares each target's mean of per-case physical relative errors with 1.05 times its adopted U-Net error. `execution.json` records `acceptance_failed` when the calculation finishes outside the limits. There is no test-based reselection or final retraining.

A small CPU integration check uses an explicit `cpu_smoke` plan with shorter budgets. Its acceptance result is inapplicable to the conference comparison.

```powershell
& $python -m pytest tests/integration/test_unet_foundation_comparison.py -q -o addopts=
```

## Reuse a locked model

[The request](request.yaml) assumes C. Read `winner_lock.json` first. If a different candidate wins, set `checkpoint_dir` to the lock's `checkpoint`, for example `candidates/B/checkpoints`. The shared `run_dir` points to the campaign root. When repeating under `runs/unet_repeat`, change it to `../../../runs/unet_repeat` and `evaluation.predictions_path` to `../../../runs/unet_repeat/winner_test/test_predictions.npz`. These paths are relative to the request YAML. The checkpoint path is relative to `run_dir`.

```powershell
$request = "experiments/foundation/unet_comparison/request.yaml"
& $python -m plasma_surrogate predict --config $request
& $python -m plasma_surrogate plot --config $request
& $python -m plasma_surrogate evaluate --config $request
```

`predict` supplies the recorded conditions and structure of `case_td003_pp0_3_gamma_004__steady`. Supply both for a new case. Under `candidates/<winner>/`, `predictions/` holds physical fields, coordinates, units and case index, `viz/` holds the figures, and `eval/summary.json` contains metrics recomputed from the 13 saved pairs. The pooled RMSE there and the case-mean relative acceptance metric aggregate different quantities. Python callers can use `Predictor.load(base, checkpoint_dir=lock["checkpoint"])` as described in the [inference guide](../../../docs/05_inference_and_evaluation.md).

## Historical measurements

The 2026-11-23 run selected C at epoch 210. Case-mean plasma relative RMSE was 1.986% for ne, 1.973% for ni, 1.836% for Te and 1.110% for phi. All four limits passed. Local negative densities and gradient errors remained. This evidence covers known cases and does not establish physical admissibility or new-geometry accuracy.

The recorded four-thread CPU replay of the common case had a maximum relative L2 difference of 1.49×10⁻⁶ over the grid and 1.36×10⁻⁶ in plasma against the GPU archive. A separate one-thread check reached 7.82×10⁻⁶. Python and CLI predictions agreed at each thread count. The [original assessment](../../../runs/foundation_completion_20261123/unet_model/independent_verification/results/assessment.md) and [work note](../../../docs/work_notes/unet_foundation_20261123.md) preserve those results. Use the new campaign's own lock and acceptance file for its results.
