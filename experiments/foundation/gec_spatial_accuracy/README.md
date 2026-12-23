# GEC-CCP spatial accuracy comparison

This experiment measures local density and gradient error against candidate C from the [three-model comparison](../unet_comparison/README.md). Run that comparison first. The [plan](plan.yaml) uses its saved `candidates/C/checkpoints` as the fixed baseline, even if its overall winner differs. If that comparison was repeated in `runs/unet_repeat`, change `baseline.run_dir` to `../../../runs/unet_repeat` in this plan.

## Run the current comparison

Run from the repository root with an installed Torch environment and a new or empty output directory.

```powershell
$python = ".\.venv-torch\Scripts\python.exe"
$base = "runs/rebuild_20261221/production/foundation/gec_spatial_accuracy"
& $python experiments/foundation/run_gec_spatial_accuracy.py --output-root $base
Get-Content "$base/result.json"
```

The driver captures the package, scripts, recipes and plan, then executes that saved source. L1 and L2 keep C's architecture, 54/11/13 membership, effective seed 413 and 220-epoch maximum. Both use `log10_floor` for density with an explicit floor of `1e-30`. The original zero fill outside plasma is masked. Active teachers must remain above the floor. Predictions have no postprocessing clip. L2 adds a target-RMS-normalized supervised gradient term and a matching checkpoint selection option. `gradient_epsilon: 0.05` stabilizes normalized gradients in the fitted representation. It has no physical PDE-tolerance interpretation.

Each model fits its transforms on training cases and selects its own checkpoint on validation data. `validation_results.json` compares both with saved C on the same 11 cases in physical units. Normalized scores from different representations do not enter the outer ranking. Eligibility requires an improved physical validation score, both density gradient errors lower, each mean relative RMSE at most 1.05 times C, and no density negatives or floor actions. If neither candidate qualifies, `validation_failed` stops the experiment before test inference.

`winner_lock.json` identifies the eligible candidate with the lowest physical score. The saved winner and C then predict the same 13 known regression cases. Final spatial acceptance requires those improvements and limits on the 13 cases, the original four RMSE gates, and nonnegative electron temperature. `result.json` distinguishes completed computation from `acceptance_failed` and gives reasons in `spatial_gate`. Neither checkpoint is retrained, and the test set cannot select another candidate.

## Reuse the saved winner

[The request](request.yaml) assumes L2 and a completed `winner_test/` evaluation. Confirm `winner_lock.json` and change `run_dir` to the selected candidate's directory when necessary. For example, a repeat under `runs/spatial_repeat` selecting L1 uses `../../../runs/spatial_repeat/candidates/L1` and `evaluation.predictions_path: ../../../runs/spatial_repeat/winner_test/test_predictions.npz`. `checkpoint_dir: checkpoints` is relative to the selected candidate. Keep the archive paired with the same checkpoint.

```powershell
$request = "experiments/foundation/gec_spatial_accuracy/request.yaml"
& $python -m plasma_surrogate predict --config $request
& $python -m plasma_surrogate plot --config $request
& $python -m plasma_surrogate evaluate --config $request
```

Change conditions and matching structure for new predictions. `predict` saves the case under `inference/`, `plot` writes maps under `viz/` and `evaluate` recomputes the paired metrics from `winner_test/test_predictions.npz`. See the [inference guide](../../../docs/05_inference_and_evaluation.md) for Python reuse, units and domain diagnostics.

## Historical measurements

The original 2026-11-23 source predates the driver's final `spatial_gate`. Its [independent assessment](../../../runs/foundation_spatial_accuracy_20261123/gec_independent_review/assessment.json) selected L2 and confirmed all spatial conditions and original RMSE limits. On the known 13 cases, mean relative RMSE was 2.074% for ne, 1.713% for ni, 1.537% for Te and 0.744% for phi. The ne error grew 4.45% relative to C. All other targets improved. Density gradient errors were 13.61% and 12.22%. Active density and temperature negative counts were zero. Fine spatial errors remained.

The [replayed case](../../../runs/foundation_spatial_accuracy_20261123/diagnostic_scope_review/public_replay/cases_summary.json) illustrates why domain matters. Its whole-grid `min_Te` was −0.5573, while `domain_min_Te` was 2.6041 with no negative plasma points. [Replay evidence](../../../runs/foundation_spatial_accuracy_20261123/diagnostic_scope_review/evidence.json) verifies unchanged physical fields. These historical values and the [work note](../../../docs/work_notes/spatial_accuracy_repair_20261123.md) remain separate from the current campaign's measurements.

