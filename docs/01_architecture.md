# Fixed-grid surrogate architecture

## From configuration to execution

Both CLI entry points call `cli.main`. The `models` command lists static
capabilities. For every other command `pipeline.workflows.execute` reads the
YAML once, resolves paths relative to it and dispatches one operation or a
`run` sequence. The same `RuntimeContext` carries loaded data through
`audit`, `prepare` and `fit`. A failed operation stops the sequence.

- `pipeline.runtime_context.read_data` checks declared inputs and loads
  the dataset. `audit` reports problems without editing observations.
  `features` can produce features separately from the declared geometry.
- `prepare_data` derives channels available at prediction time, binds case
  order and grid, splits before fitting transformations, and publishes
  `resolved_config.yaml` on success. Reuse checks the input and preparation
  identity. Explicitly prepare again after changing those inputs.
- `preprocessing/schema.json` describes the ordered targets and grid.
  `RunBundleLoader` derives output layout and role lookup, verifies the
  stored artifacts and exposes membership and fitted transforms by split.
  Keep case geometry, observed values, loss mask and evaluation region
  separate. A time or phase sample is one snapshot.

## Fitting and selecting

A key of `models` names a run. Its optional `kind` chooses the implementation,
defaulting to the key. `ModelSpec` describes input capabilities. The model
factory constructs numerical implementations. `train.execution.train_split`
resolves the run's settings and transforms. It dispatches to a trainer for
global MLPs, grid models, POD or plasma DeepONet. Updates stay on the
numerical backend. `ValidationSelection` schedules measurements and restores
a measured finite winner. Checkpoints store weights and the effective
prediction settings, preprocessing identity and scaler split.

A single `fit` writes `checkpoints/` and `eval/test_predictions.npz`.
Multiple names or explicit evaluation settings use `benchmark.runner`.
It plans common conditions, calls the same trainer per name and split,
and publishes `leaderboard.csv`. Results are under `models/<name>/`,
with `eval_protocol/<axis>/` for named axes. To retain test pairs for
later evaluation set `eval.save_test_predictions: true`. A sweep selects
by validation alone, locks a trial, then tests that trial's saved models.
Overlapping validation and test populations across axes require separate sweeps.

## Reusing a model

`Predictor.load` checks the checkpoint and its preprocessing bundle.
`predict`, `predict_batch` and `optimize` use ordered inputs, invoke the
declared prediction interface and invert fitted transformations. A missing
required case input is an error. The original training CSV is unnecessary.
Saved cases reference physical fields, units, coordinates and masks from
`inference/cases_summary.json` or the comparison lane's
`predictions/cases_summary.json`. `plot` checks model identity before
rendering fields. `evaluate` uses held-out pairs and their content and
checkpoint hashes, independent of new prediction requests.

GEC assimilation, ICP coil inputs and experiment-specific optimizers live
outside the package. See the [extension guide](07_extension_guide.md),
[usage](../README_mainline.md) and [verification record](foundation_review.md).
