# ICP vacuum-field density study v1

## Purpose

This study tests a different causal representation without adding simulated
`Aphi` or `P_abs` to the inference inputs.  Coil rectangles are converted by a
fixed axisymmetric circular-loop Green function into unit-current vacuum
`Aphi`, `Br`, `Bz`, and `|B|`.  The transform is deterministic, differentiable
with respect to a future coil parameterization, independent of coil storage
order, and available for newly generated coils.

All four plasma targets remain in physical linear space followed by a training
split z-score.  There is no logarithm, robust nonlinear transform, or target
clipping.

## Data gate

`scripts/audit_icp_stage4_ignition_regimes.py` ranks cases by plasma-region
`ne` RMS and detects a separate branch only when the largest adjacent gap is at
least two decades.  The current data have one off-state candidate,
`case_g012_op01`, separated by 6.58 decades.  The main model therefore trains
on `index_ignited.csv` (359 cases); the off-state case remains an explicit
external diagnostic and is never reported as if it belonged to the same
regression regime.

## Three controlled 70-epoch conditions

| Condition | Structure input | Loss purpose |
|---|---|---|
| `occupancy_control` | coil mask | Measures the effect of the regime gate alone |
| `vacuum_point` | unit-current vacuum field pack | Measures the effect of long-range causal structure encoding |
| `vacuum_spatial` | same vacuum field pack | Adds only weak target-RMS gradient (0.05) and masked multiscale (0.02) terms |

Common settings are U-Net depth 2, base width 32, AdamW, learning rate
`3e-4`, cosine schedule, case batch size 2, plasma-only Huber loss, sample-mean
aggregation, equal target weights, structure-holdout split, seed 7, and
`best_val_loss` checkpoint selection.  The point-loss condition must be kept;
otherwise the representation and loss effects cannot be distinguished.

Generated configs are under
`configs/experimental/icp_stage4/generated_vacuum_density_v1/`.  Each full
config has a two-epoch smoke counterpart.

## Execution

```powershell
$env:PYTHONPATH = "src"
.\.venv-torch\Scripts\python.exe scripts/audit_icp_stage4_ignition_regimes.py
.\.venv-torch\Scripts\python.exe scripts/prepare_icp_stage4_vacuum_field_dataset.py
.\.venv-torch\Scripts\python.exe experiments/icp_stage4/scripts/generate_icp_stage4_vacuum_density_v1.py
```

Run smoke configs first, then run the three full configs with the repository's
standard benchmark command.  Do not tune architecture width or loss weights
until all three controlled runs finish.

## Evaluation contract

The primary comparison is the identical `structure_holdout` case list.  Report
each target with case-wise median, p90, and worst values for physical relative
L2, target-space Huber, gradient relative L2, 2x/4x masked multiscale error,
mean/integral error, and bound saturation.  Produce truth/prediction/error
plots for median, p90, and worst cases plus loss-component histories.

Also report:

- `ne`/`ni` mean and spatial-shape discrepancy to test quasi-neutral behavior;
- radial and axial line profiles at fixed physical coordinates;
- residual-gradient correlation with every structure channel, to detect copied
  coil or field-feature lines;
- off-state `case_g012_op01` in a separate one-row diagnostic, never folded
  into the ignited median/p90 score.

Adopt `vacuum_spatial` only if it improves both density median gradient error by
at least 20% and density p90 gradient error by at least 15% versus
`occupancy_control`, while no target's median physical relative L2 worsens by
more than 5%, `Te`/`phi` median error worsens by no more than 10%, and visual
plots show no new field-line imprint or discontinuity.  If `vacuum_point`
improves but `vacuum_spatial` does not, adopt the representation without the
extra spatial terms.  If neither improves, reject this representation rather
than stacking more loss terms.

Only after U-Net passes these gates should the same input and loss contract be
ported unchanged to FFNO.  This prevents model tuning from hiding a data or
representation failure.
