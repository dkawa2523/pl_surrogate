# ICP production comparison on the fixed 400/75/75 partition

This experiment trains two surrogates on the same 400 prepared COMSOL cases and selects checkpoints on 75 validation cases. It measures known test cases and three additional cohorts only after checkpoint lock. The [plan](plan.yaml) and [teacher preparation](../../../docs/work_notes/teacher_preparation_20261123.md) identify the required external data. The separate [ICP stage 4 study](../../../README_ICP.md) uses a different split and model comparison.

| Lane | Prediction inputs | Model | Maximum epochs |
|---|---|---|---:|
| `table` | pp, pp0 and 30 coil values covering active state, position, width and height for six slots | POD-DeepONet with train-only basis, rank ≤24 per target, branch 192×192 | 220 |
| `sdf` | pp, pp0, coordinates and the case's analytic union SDF in cm | Factorized FNO with width 24, three layers, 12 modes and local skip | 120 |

Both representation and model change between lanes. POD limits the full-grid output dimension. The spectral model combines global mixing with a local convolution at 440×600. Neither lane uses the historical ICP response-scale head.

The configurations use seed 1237, batch size 4, AdamW with cosine schedule, supervised Huber, gradient and multiscale losses. Selection uses `case_macro_spatial_rmse_v3` with equal effective weight per target. The density family has twice the group weight of either single-target family. The criterion includes adjacent-grid gradients, boundary terms and case median, p90 and worst penalties in the train-fitted normalized space. Interpret the later physical relative errors and central gradients separately from this selection score.

Two off-state training candidates remain in the 400. Both recipes use `log10_floor` for ne and ni with floor `1e-30` and identity transforms for Te and phi. The explicit floor defines inactive zero fill. Each run checks active values on training and validation. The model reuses the fitted transforms without output clipping.

## Train and evaluate from the current source

Use the [installed Torch environment](../../../README_mainline.md) at the repository root. Select a new or empty training directory. The current requests point to `icp_retry`. The earlier `icp_production` attempt exhausted host memory during training and its failure record remains separate.

```powershell
$python = ".\.venv-torch\Scripts\python.exe"
$driver = "experiments/foundation/run_icp_production.py"
$base = "runs/rebuild_20261221/production/foundation/icp_retry"
& $python $driver --output-root $base
```

The driver captures the package, scripts, plan and input recipes before execution. Each lane runs from the captured source in its own process. The dataset and installed dependencies remain external. The driver calls `train_split(evaluate_test=False)` to defer all test inference. Ordinary standalone `fit` also evaluates its original test set.

Read `<lane>/training_environment.json`, `history.json`, `split_membership.json` and `checkpoint_lock.json` for the actual training settings, measured validation selection, source and checkpoint identity. Only proceed to the cohort evaluation after training completes. The saved training metadata keeps `test_evaluation: not_requested` throughout the separate evaluation.

```powershell
& $python $driver --evaluate $base --cpu
```

Evaluation captures its own scripts, imports the package saved with training and verifies checkpoint and source checksums. It checks selected input IDs, conditions, target order, units, coordinates and domain. It never refits scalers or updates weights. To repeat only the table evaluation in a new directory, run the following command.

```powershell
& $python $driver --evaluate $base --lane table --evaluation-output runs/icp_table_recheck --cpu
```

Each `evaluation/<lane>/<cohort>/` contains paired predictions and truth, physical metrics, per-case CSV, coordinates, selected inputs and representative and worst-case figures. `--no-plots` omits the figures. Keep the four results in `evaluation/<lane>/summary.json` separate.

| Cohort | Interpretation |
|---|---|
| `old75` | Known regression cases with the same original test membership |
| `geometry10` | New center measurements on ten geometries |
| `mixed30` | Mixed extrapolation on those same ten geometries |
| `controls50` | Repeated-shape controls |

The middle cohorts share shapes, so they do not provide forty independent shapes. `completed_without_application_tolerance` means the calculations finished. Application accuracy needs a separate criterion and a review of physical errors, gradients, local negatives and spatial maps.

## Predict, plot and reuse the original 75 pairs

[Table](requests/table.yaml) and [SDF](requests/sdf.yaml) select the first new-center case `layout_n2_s01_geometry_center`. The inputs are `pp=1758.995` W and `pp0=0.017931` torr. Table positions and sizes use cm, with explicit inactive coil slots. The SDF request supplies the corresponding analytic archive. Change the complete condition set and, for SDF, the matching archive together.

```powershell
foreach ($lane in "table","sdf") {
    $request = "experiments/foundation/icp_production/requests/$lane.yaml"
    foreach ($operation in "predict","plot","evaluate") {
        & $python -m plasma_surrogate $operation --config $request
        if ($LASTEXITCODE -ne 0) { throw "$operation failed for $lane" }
    }
}
```

`predict` writes the new-center case under the lane's `inference/` directory and `plot` renders it under `viz/`. `evaluate` verifies the original 75 test cases in `evaluation.predictions_path` against the saved checkpoint and membership. The cohort driver above handles the three external views.

For a repeat at `runs/icp_repeat`, change `$base` in both driver commands. In `requests/table.yaml` use `run_dir: ../../../../runs/icp_repeat/table` and `evaluation.predictions_path: ../../../../runs/icp_repeat/evaluation/table/old75/test_predictions.npz`. Substitute `sdf` for `table` in the second request. Both use `checkpoint_dir: checkpoints` relative to their lane root. An alternate `--evaluation-output` changes only the archive path. For separate Python outputs, pass `output_dir` to [Predictor.load](../../../docs/05_inference_and_evaluation.md).

The physical target order is ne, ni, Te, phi in m⁻³, m⁻³, eV under the recorded COMSOL convention, and V. Read `result.fields_phys["ne"][0]` on the saved `[z,r]` grid with cm coordinates and the 128,000-point plasma mask in `result.geometry["mask_plasma"]`. Whole-grid statistics include points outside this domain.

## Historical measurements

The 2026-11-23 [table campaign](../../../runs/foundation_spatial_accuracy_20261123/icp_table_v3/evaluation/table/summary.json) selected epoch 10 of 220. The [SDF campaign](../../../runs/foundation_spatial_accuracy_20261123/icp_sdf_v2/evaluation/sdf/summary.json) selected epoch 70 of 120. An earlier SDF attempt exhausted host memory at epoch 92. These records belong to their original sources and do not supply accuracy results for a new run.

Table validation density error was about 39–41% case-mean relative RMSE. Both models were particularly inaccurate for the first new-center example. Predicted plasma ne RMS was about 6.2465×10¹⁶ m⁻³ for table and 6.3292×10¹⁶ m⁻³ for SDF, while COMSOL gave 6.3014×10⁸ m⁻³. The ni predictions were similarly high. The [public replay](../../../runs/foundation_spatial_accuracy_20261123/icp_public_requests/mainline_final/verification.json) reproduced the frozen cohort's fields, so these discrepancies are model errors. A successful command or a smooth map gives no assurance of low-density accuracy.
