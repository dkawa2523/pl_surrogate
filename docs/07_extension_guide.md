# 07 Extension Guide

Start with the existing model capabilities, constructors and training adapters.

## New Dataset Storage Format

Use the dataset loader to convert a new encoding of the same case data into the
existing condition, target, axis, and geometry inputs. Validate every target's
grid shape and meaning at that boundary. Extend the numerical layout only when
the requested data needs a different representation and corresponding metric.

The saved `preprocessing/schema.json` specifies target order, units and grid.
RunBundleLoader derives the output layout and role lookup from this one source.
Each split stores its transforms under `preprocessing/scalers/by_split/<split>/`.
Check `target_transforms` in `cond_scaler.json` for log and clipping policies
and `y_scalers.json` for fitted affine parameters.
For radial and axial coordinates it uses `[z, r]` array axes and `[r, z]`
coordinate components. Declare measured units in
`task_spec.grid_spec.coord_units`, for example `{r: m, z: m}`. The coordinate
source identifies the loaded arrays. Setting units documents those arrays and
does not transform them or enable dimensioned differential operators.

Case structure arrays are read and validated in `data/case_structure_io.py`.
Profiles expand to an ordered channel recipe; explicit ordered channels use the
same derivation. Saved channel names, static/case ownership, units and fitted
transforms govern training and inference, without matching a profile name at
each consumer. Keep observation coverage attached to the consumer that uses it.

## New Target

1. Add the field to `dataset.targets[]` with `id`, optional `source_key`, and
   role metadata such as `role`, `field_family`, and `positive`.
2. Keep `dataset.targets[].value_transform: identity` for current `csv_npz`
   product datasets.
3. Add reversible transforms, scaler, fit scope, and clipping under
   `preprocessing.scalers.target_transforms.<target>`.
4. Check the targets in `preprocessing/schema.json` and round-trip predictions
   through the split's fitted transforms in physical units.
5. Add `train.physics.symbols` only when role/family metadata cannot resolve a unique
   density, temperature, or potential.

Metrics, target groups, and positive diagnostics derive from
`output_layout.vars` plus `target_role_schema`; do not add target-name branches.

## New Transform Or Scaler

Add target value transforms and scaler behavior in
`preprocessing/scalers.py`. That module owns:

- allowed `target_transforms.<target>.value_transform` values
- scaler construction and serialization
- `TransformBundle` forward/inverse behavior
- clipping and fit-scope handling

Do not implement target transforms in dataset loading, training, inference, or
benchmark code.

## New Model

For a grid operator, follow `fno` and `ffno`. Declare input capabilities in
`core/model_specs.py`, implement the numerical module and add its constructor
and permitted options to `GRID_CONSTRUCTORS` in `models/factory.py`.
Both share grid batches, optimizer, prediction arguments and checkpoint I/O.
Test that changing the input changes the prediction and that the saved state
restores the physical prediction. A configured variant such as attention in
U-Net++ only needs a named run with `kind: unetpp` and
`model_cfg.conv_cfg.attention_cfg.enabled: true`.

A genuinely different input or update has another owner. Plasma DeepONet uses
sensor/query sampling and a staged optimizer. Its trainer in
`train/model_dispatch.py` consumes that data, and its model restores sensor
state when loading a checkpoint. Check support for the new data in
preprocessing and inference before enabling such a lane in the model catalog.
The public entry, comparison and sweep all call `train.execution.train_split`.

## New Numerical Representation Or Feature

A new file encoding of existing fixed-grid data changes the reader. A new
per-case input field changes its declaration/reader and the existing ordered
feature construction and fitted transforms; it does not change metric meaning.
New representations such as non-grid outputs require their actual array layout,
model input lane and matching evaluation. Add those together when concrete data
and calculations exist, rather than introducing empty model or dataset types.

For example, `configs/examples/own_material_field.yaml` treats conductivity
as a per-case physical input. The reader checks numerical arrays, the ordered
channel recipe declares units, and the split-specific transform fits on training
cases. Training and inference must both receive the corresponding case array.
Check that the same drive with two different materials changes the predictions.
By contrast, a field marked `supervision_only` can affect the loss and domain
without becoming an inference input.

For each change, trace reader → fitted representation → train lane → saved
model → current request → physical result → metric. Preserve case/trajectory
membership and identify which inputs are available at prediction time.

## Removing A Feature

Check registration, dynamic dispatch, current generators, public requests,
serialization, experiment consumers and behavioral/numerical tests. Remove the
obsolete execution path and its settings/examples together. Retain completed
scientific records as records; current generated inputs use the current format.
For a diagnostic such as a spatial error map, trace the requested option,
saved per-case data, rendering call, output paths and surviving metric consumers.
Removing the rendering choice must preserve masks used by numerical metrics.
Record the scope and verification in [the foundation review](foundation_review.md).

### Future history-based models

`AxisSchema` currently encodes the time or phase of a snapshot. Preprocessing
also retains within-trajectory pairs from the training split. When a history
model has concrete inputs, construct its windows after trajectory-level
splitting and describe their shape at the preprocessing and model boundary.
The model adapter can then use that representation for training and prediction,
with the existing saved-transform and held-out evaluation paths where applicable.

## New Output Head Mode

`output_heads.mode: shared` is the default baseline. Implement new modes only as
opt-in behavior.

Current grouped-head code lives in `models/heads/role_grouped.py`:

- mode validation
- custom group parsing
- target group metadata serialization
- lightweight grouped conv head construction

For a new head mode, add validation there, wire only supported model families,
preserve `output_layout.vars` order, and add checkpoint/inference contract
tests. Output grouping is separate from potential postprocessing: existing
`phi_mode` calculations are saved prediction settings, not output-head modes.

## New Physics Term

Physics terms are configured through `train.physics.terms`. Validate the actual
supported settings and modes at the consumer that performs the calculation.

1. Add the term name to `REGISTERED_PHYSICS_TERMS` in
   `core/physics_contract.py` only when the term is implemented.
2. Define shared symbols in `train.physics.symbols`; term-local `symbols` are not
   supported.
3. Extend `train/physics_terms.py` if the term needs resolution metadata beyond
   `name`, `enabled`, and `weight`.
4. Add the numerical equation in `train/losses.py` for NumPy and/or
   `train/torch_losses.py` for Torch.
5. Compose resolved terms in `compose_numpy` or `compose_torch` in
   `train/loss_composer.py`. Resolve symbols before composition.
6. Add tests for config validation, symbol resolution, and enabled/disabled
   behavior.

Do not document a physics term as available until both validation and loss
calculation exist for the intended trainer.

For a future constraint, define the required targets, coefficients, sources,
coordinates, units, and boundary values at the operation that consumes them.
Resolve these from the relevant data independently of the model's feature
channels. Add the numerical term after checking the discretization on an
analytical example and the available reference data.

## New Feature

1. Build the feature artifact in preprocessing.
2. Save feature order, shape, and metadata with the artifact.
3. Read the same metadata in train, infer, and benchmark.
4. Fail fast when a required feature is missing.

Keep preprocessing feature construction outside train dispatch code.

## New Metric Or Diagnostic

Metric rows should be target-driven and validity-aware. Default benchmark
columns should stay compact:

- target-wise RMSE/R2
- plasma target-wise RMSE/R2
- group-wise RMSE/R2
- plasma group-wise RMSE/R2
- `surrogate_quality_score`

Region, positive, physics, or detailed spatial diagnostics should remain
opt-in through benchmark/eval diagnostics.

## Minimal Tests

Pick the smallest test set that covers the changed contract:

- dataset target parsing
- preprocessing artifact roundtrip
- transform/scaler inverse behavior
- feature channel order
- model spec and train adapter selection
- checkpoint save/load
- inference symbol mapping
- output head shape/order and metadata
- physics term validation and contribution
- benchmark metric row smoke
