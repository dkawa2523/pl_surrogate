# 06 YAML Reference

This file shows minimal product YAML fragments. Dataset-specific experiments
should live in `configs/experimental/`.

Use one top-level configuration for `fit`, whether fitting one model, comparing
several, or selecting from `sweep.params`. Each key in `models` names a run.
It identifies the implementation unless the entry also specifies `kind`.
Shared loss, physics and grid batching belong under `train`. The run seed is
`seed`. Keep the data split seed under `preprocessing.split`.
Relative paths belong to the file declaring them. Use `plasma-surrogate models`
to inspect available input kinds and backends.

## Table Only

```yaml
run_dir: runs/product_example
checkpoint_dir: checkpoints
runtime:
  input_mode: table_only
  structure:
    adapter_mode: none
    provider_mode: fixed

dataset:
  type: csv_npz
  root: data/product_dataset
  index_csv: index.csv
  cond_columns: [pressure, power, gap]
  fields_npz_column: fields_npz
  case_id_column: case_id
  targets:
    - id: electron_density
      source_key: electron_density_field
      role: density_electron
      positive: true
      field_family: density
      default_region: all_domain
      value_transform: identity
      units: m^-3

preprocessing:
  scalers:
    target_transforms:
      electron_density:
        value_transform: identity
        scaler: zscore
        fit_scope: all
        clip:
          mode: none

models:
  global_mlp:
    epochs: 10
    model_cfg: {hidden: [16, 16]}
train:
  loss:
    supervised: {mask: none}
inference:
  single:
    cond: {pressure: 100, power: 150, gap: 0.01}
  qoi: {enabled: false}
```

This all-grid example needs an index with `case_id`, `axis` (zero for steady
cases), the three condition columns, and `fields_npz`. Each target archive
contains the declared `[H,W]` field. No plasma geometry is required by this
configuration. Run `run --config example.yaml` to preprocess, train,
predict and reevaluate. `audit` checks inputs without feature generation;
`features` prepares shared geometry features without requiring target files.
If no spatial feature or domain-restricted preprocessing is requested,
`features` returns `skipped` with a reason. An all-grid feature request needs a
declared `task_spec.grid_spec.shape` or the configured coordinate arrays;
it does not infer its grid from unavailable teacher fields.
For plasma-only fitting or loss, supply the actual domain and select those
regions explicitly.

The residual and dense vector-field variants use the same global training lane
with the following model entry.

```yaml
models:
  global_resmlp:
    epochs: 80
    lr: 8.0e-4
    model_cfg:
      backend: torch
      width: 64
      blocks: 2
      activation: gelu
      dropout: 0.0
      weight_decay: 0.0
      residual_scale: 1.0
```

For dense connectivity, change the key to `global_densemlp` and replace
`residual_scale` with `growth_rate: 16`. Shared options are `width`, `blocks`,
`activation` (`gelu` or `silu`), `dropout`, `weight_decay`, and
`backend: torch`. Unknown or variant-incompatible model options fail fast.
Install the optional Torch dependency for these variants. Selecting a
Torch-backed model loads it lazily; no environment-variable opt-in is required.

Use physical bounds when rare but valid regimes must survive fitting. Bounds
are specified in physical units and persisted in both physical and transformed
spaces:

```yaml
preprocessing:
  scalers:
    target_transforms:
      electron_density:
        value_transform: log10_floor
        floor: 1.0e-30
        scaler: zscore
        fit_scope: plasma_only
        clip:
          mode: physical_bounds
          min: 1.0e8
          max: 1.0e19
```

The supported `preprocessing.scalers.target_transforms.<target>.value_transform`
values are `identity`, `log10`, `log10_floor`, `log1p`, and `signed_log1p`.
The raw `dataset.targets[].value_transform` remains `identity`;
these runtime transformations do not rewrite source teachers or their units.
Compare representations using physical validation metrics, since losses and
selection scores measured in different transformed spaces are not directly
comparable. Torch-backed models use the same saved transform when restoring
physical outputs; this does not add a differentiable nonlinear inverse to
physical auxiliary losses. Those requiring a linear target transform continue
to require `identity`.

## Table Plus Structure

```yaml
runtime:
  input_mode: table_plus_structure
  structure:
    feature_profile: geom_v1_mainline
    adapter_mode: grid_pack
    provider_mode: fixed
eval_protocol:
  mode: dual_axis
  primary_split: interp
  interp_weight: 0.5
  extrap_weight: 0.5
eval:
  primary_metric: surrogate_quality_score
  objective_mode: min
  target_vars_for_score: auto
```

For case-varying parts, make the row-to-geometry relation explicit and persist
split static/case packs. `case_structure_feature_pack.npz` carries `case_ids`;
training and evaluation reject misaligned rows.

```yaml
runtime:
  input_mode: table_plus_structure
  structure:
    feature_profile: part_lite_v1
    descriptor_profile: none
    adapter_mode: coord_pack
    provider_mode: parametric_parts

dataset:
  structure_npz_column: structure_npz

preprocessing:
  coord_features:
    enabled: true
    channels_from_profile: part_lite_v1
    static_output: features/static_spatial_feature_pack.npz
    case_structure_output: features/case_structure_feature_pack.npz
    require_case_variation: true
    scaling:
      enabled: true
      mode: zscore
      fit_scope: train_split
```

Static channels and case channels are reassembled in registered profile order.
Raw supervision geometry is materialized separately from transformed model
features, so case masks also control target-scaler fitting, loss, validation,
and evaluation. A static fallback is used only when the case pack does not
declare raw mask/distance channels.

`preprocessing.coord_features.scaling.channel_modes` sets `none`, `zscore`,
or `minmax` for individual channels in the selected pack. It uses the same
fit cases and mask as the other channels. The fitted per-channel scalers are
saved and reused by training and inference. For example, the [conference
FFNO recipe](../configs/experimental/gec_ccp_nn_operator_comparison_v1/seed_412/n78/ffno.yaml)
specifies `channel_modes: {solid_proximity: zscore}` to reproduce the
scaling recorded in its training artifacts.

A table-only baseline can still use case geometry as objective metadata without
feeding it into the model. Declare that intent explicitly:

```yaml
runtime:
  input_mode: table_only
  structure:
    feature_profile: none
    adapter_mode: none

preprocessing:
  coord_features:
    enabled: true
    usage: supervision_only
    channels_from_profile: part_lite_v1
    static_output: features/static_spatial_feature_pack.npz
    case_structure_output: features/case_structure_feature_pack.npz
```

`usage: supervision_only` affects scaler fitting, loss, checkpoint selection,
and evaluation, but never extends the model condition vector.

All `csv_npz` targets use the same fixed 2D grid across cases. The
`dataset.validation.reject_same_input_different_output` check compares source
conditions, the raw axis, and the structure reference. These can differ from
the effective inputs after preprocessing.

### Case input fields

For `table_plus_structure` grid models, add fixed-grid input maps to the
ordered channels using the same input NPZ used by train and infer. A named
profile is optional. Each declared input maps an NPZ key to its physical unit.

```yaml
runtime:
  input_mode: table_plus_structure
  structure: {feature_profile: none, adapter_mode: grid_pack, provider_mode: fixed}
dataset:
  structure_npz_column: structure_npz
preprocessing:
  coord_features:
    enabled: true
    channels: [material_coefficient, y, x]
    case_input_fields:
      material_coefficient: '1'
    scaling:
      enabled: true
      fit_scope: train_split
      mask_scope: all
```

Each declared key must contain a finite `[H, W]` array on the shared grid.
An explicit channel list preserves its order. Declared keys absent from that
list are appended in alphabetical order. Omit
`models.<name>.input_features.features` to use the saved order.
Supply the keys in each inference `geom.structure_npz` with the original units.
Only include data available at prediction time. The existing scaler handles
numeric transformation. Physics terms consume their own configured coefficients
and boundary data.
The material-only archive does not need a duplicate shared mask. With all-grid
target transforms, unmasked supervision and all-domain evaluation, these inputs
also work without a plasma mask. A varying plasma domain still requires each
case's actual `mask_plasma`.

## Time and Phase

Use the time or phase as a condition when training a snapshot model. For CSV
data with measured time, point the axis column at the original time values
and identify the simulation or observation trajectory for each row.

```yaml
dataset:
  axis_column: time_s
  base_case_id_column: trajectory_id
  split_group_column: trajectory_id
preprocessing:
  axis_schema:
    mode: time
    unit: s
```

Supply `inference.single.axis.value` in the same unit. The optional `unit`
labels raw time values in the schema and audit. The fitted condition scaler
still controls how time enters the model. Existing datasets whose time column
was normalized during export can omit the unit. Recover the original time
column from the source data when a physically measured interval is required.

For the GEC source CSVs, use the existing converter with
`--mode transient --time-unit s --dst-root <path>` and supply the source root
as required by the dataset. This preserves the `@ t=...` values in `axis`.
Set `preprocessing.axis_schema.unit` to the same unit. The converter checks
that the four field files have the same time sequence and records the chosen
unit in `conversion_summary.json`.

The temporal pairing files index the original dataset row order and record
the training partition selected by `preprocessing.scalers.fit_split`.
Time pairs join consecutive samples of the same trajectory whose endpoints
both belong to that partition. The saved deltas use the original time values.
In `phase_sincos` mode, a phase is measured in cycles and wrapping pairs
require the complete trajectory in training. Snapshots without a
`base_case_id` contribute no pair.

Standalone train and infer use the scalar time or encoded phase at each
requested snapshot. The saved pairs are preprocessing artifacts for future
trajectory-based methods.

## Training

For standalone `fit`, `preprocessing.scalers.fit_split` selects the
train/validation/test membership as well as the matching scaler artifacts.
The public preprocessing operation prepares that split only. Benchmark
preprocessing follows `eval_protocol`: `single` prepares `random`,
`primary_axis` prepares its `primary_split`, and `dual_axis` prepares `interp`
and `extrap`. An explicit scaler fit split must belong to that selection.

For a geometry holdout, map the CSV's geometry ID into the case metadata and
refer to the mapped key in the split settings:

```yaml
dataset:
  base_case_id_column: layout_id
  split_group_column: layout_id
preprocessing:
  split:
    structure_holdout:
      enabled: true
      required: true
      group_key: split_group
eval_protocol:
  mode: primary_axis
  primary_split: structure_holdout
```

Here `layout_id` is a CSV column, while `split_group` is the loaded case key.
The same operating condition may occur in different geometry partitions;
every case belonging to one geometry group stays in one partition. An unused
random split is not created as a prerequisite for this operation.

### Use only a fixed split

Use `preprocessing.split.fixed_interp.only: true` to execute a declared
train/validation/test membership when automatic splits are irrelevant to the
experiment. Standalone training selects `interp` by default in this mode.
For a benchmark use the following settings with the dataset and models.

```yaml
preprocessing:
  split:
    fixed_interp:
      only: true
      path: path/to/membership.json
eval_protocol:
  mode: primary_axis
  primary_split: interp
```

Use a JSON object with `train`, `val`, and `test` arrays of case IDs, or give it
inline as `membership`. Split membership is used for both scaler fitting and
evaluation. Select membership appropriate to the task, including which
trajectories or shapes are held out. The `interp` artifact name identifies the
configured evaluation lane. Its scientific interpretation follows the actual
membership rather than a separate automatic grouping rule.
The supported names are `random`, `interp`, `extrap`, and
`structure_holdout`. Scaler fitting uses the
training cases from the selected split.

```yaml
train:
  loss:
    protocol: plasma_surrogate_v3
    supervised:
      type: huber
      huber_delta: 1.0
      mask: plasma_only
      normalization: sample_mean
      spatial:
        gradient_weight: 0.10
        gradient_spacing: [1.0, 1.0]
        gradient_normalization: target_rms  # none | target_rms
        gradient_epsilon: 0.05
        multiscale_weight: 0.05
        multiscale_scales: [2, 4]
        boundary_weight: 0.25
        boundary_band_px: 2.0
        boundary_distance_channels: [distance_any]
    group_weighting:
      mode: uniform_by_group
  fno:
    selection:
      mode: best_val_spatial_objective
      eval_every_n_epochs: 2
      warmup_epochs: 8
      spatial:
        point_weight: 1.0
        gradient_weight: 0.10
        gradient_normalization: target_rms
        gradient_epsilon: 0.05
        boundary_weight: 0.25
        boundary_band_px: 2.0
        gradient_spacing: [1.0, 1.0]
      case_aggregation:
        median_weight: 1.0
        p90_weight: 0.25
        worst_weight: 0.10
```

Set `train.unet_like.batch_size_cases` for shared grid batching, including
FNO and FFNO. Keep each model’s own settings in its named section.
For `best_val_spatial_objective`, choose `selection.warmup_epochs` and
`eval_every_n_epochs` so at least one validation score is measured. A
one-epoch check needs `warmup_epochs: 0`.

The same loss and selection contract applies to FNO, coordinate DeepONet,
coordinate MLP/POD residual, and field-output baselines. Model names do not
change metric semantics.

For grouped selection, `models.<name>.selection.group_weights` controls family
shares and `selection.weights` divides each share among that family's targets.
Omitting both gives equal shares per family and equal target weights within
each family. Equal weights on four targets spanning three families therefore
do not imply equal weights per target. The saved selection history reports the
effective target weights; see [checkpoint selection](04_training_models.md#checkpoint-selection).

For POD-DeepONet with structural descriptors, use `descriptor_branch`.
Prediction uses the condition vector and the configured descriptor.

POD-DeepONet can select a compact basis from training energy and stabilize its
coefficient auxiliary loss:

```yaml
models:
  deeponet_pod:
    model_cfg:
      hidden: [192, 192]
      branch:
        activation: gelu
        activate_last_hidden: true
        descriptor:
          mode: raw
          normalization: none
      coeff_loss_weight: 0.02
      basis:
        rank: 24                 # maximum rank per target
        min_rank: 6
        energy_threshold: 0.99999
        coeff_std_floor_rel: 0.01
        fit_scope: train_only
        per_var: true
        center: true
```

`energy_threshold` must be in `(0, 1]`; `coeff_std_floor_rel` must be in
`[0, 1]`. Both are optional and default to disabled. Basis fitting never uses
validation or test targets.

Descriptor and condition dimensions are taken from the actual fitted input
artifacts. `descriptor.normalization` also accepts `train_zscore`, whose mean and
standard deviation are fitted from training rows and stored in the checkpoint.
Hidden layers include their configured activation, including the final hidden
layer. Set `branch.activate_last_hidden` explicitly when selecting a different topology.

Version 3 defaults to `uniform_by_group`: every non-empty `field_family` gets
equal influence, and targets within a family share that influence. Therefore
`target_role_schema.json` must cover every trained output exactly once. Use
`uniform_by_target` only when every target channel should have equal influence,
or `none` for a sum of the per-target contributions.

Target-family balancing can also be selected explicitly:

```yaml
train:
  loss:
    protocol: plasma_surrogate_v3
    group_weighting:
      mode: uniform_by_group
```

Spatial terms can be overridden without replacing the other version-3
defaults:

```yaml
train:
  loss:
    protocol: plasma_surrogate_v3
    supervised:
      spatial:
        gradient_weight: 0.10
        multiscale_weight: 0.05
        multiscale_scales: [2, 4]
```

Finite differences use only edges whose two cells are active in the supervised
mask. Multiscale terms use masked pooling, so neither term crosses the plasma
boundary.

`gradient_normalization: target_rms` makes the gradient term dimensionless per
case. `gradient_epsilon` prevents nearly uniform target fields from producing
an unstable divisor. The defaults are `none` and `0.05`.

For the mainline plasma DeepONet with case-varying geometry, pool the
case-level sensor set in the branch while retaining local geometry in the
trunk:

```yaml
runtime:
  input_mode: table_plus_structure
  structure:
    feature_profile: part_lite_v1
    adapter_mode: coord_pack
    provider_mode: parametric_parts

train:
  loss:
    supervised:
      spatial:
        # Chamber/plasma edge plus the nearest case-varying part surface.
        boundary_distance_channels: [distance_any, part_sdf_nearest]
models:
  deeponet_plasma:
    input_features:
      mode: geom_feature_pack
      features:
        - x
        - y
        - mask_plasma
        - distance_signed
        - distance_any
        - normal_x
        - normal_y
        - curvature_proxy
        - boundary_band
        - part_sdf_nearest
        - part_sdf_second
        - part_gap_proxy
        - solid_proximity
    model_cfg:
      trunk_input_mode: geom_feature_pack
      branch_mode: set_mlp_pool
      sensor_pool_mode: set_mlp_pool
```

`deeponet_plasma` and coordinate MLP models accept `coord_pack` (or `auto`,
which resolves to it). Descriptor adapters are accepted only by model lanes
that explicitly load and validate descriptor artifacts.

Opt-in custom grouped heads for supported grid/operator models:

```yaml
models:
  fno:
    model_cfg:
      backend: torch
      output_heads:
        mode: custom_groups
        strict: true
        groups:
          density:
            targets: [electron_density, ion_density]
          thermal:
            targets: [electron_temperature]
          electrostatic:
            targets: [plasma_potential]
```

Model-grid physics terms are configured separately from the supervised loss
protocol under `train.physics`:

```yaml
train:
  physics:
    symbols:
      potential: plasma_potential
    terms:
      poisson:
        weight: 0.1
```

An enabled term with a positive weight is active. An omitted term enable flag
defaults to true for a positive weight. To disable all terms set
`train.physics.enabled: false`. See [Physics Training](04_training_models.md#physics-training)
for supported training paths and their required inputs.

## Benchmark

Choose models that can consume the same inputs. This example uses the same
preprocessing and evaluation protocol as the [structure comparison](../configs/foundation/benchmark_gec_structure.yaml).
Use the saved order of the spatial feature channels by omitting explicit channel lists.

```yaml
models:
  fno:
    model_cfg: {n_modes: 4}
  ffno:
    model_cfg: {n_modes: 4}
eval_protocol:
  mode: primary_axis
  primary_split: interp
eval:
  primary_metric: surrogate_quality_score
  mask_metrics: plasma_only
```

Set spectral modes in `models.<name>.model_cfg.n_modes`.
The value used for construction is recorded in the checkpoint.

Use the benchmark evaluation split for comparison. `cv.enabled`
is rejected because supported preprocessing fits transforms for the configured
split, and cross-validation needs independently fitted transforms for each fold.

## Saved Model Requests

`checkpoint_dir` is shared by infer, evaluate and viz. It is relative to
`run_dir` or absolute; operation-specific sections contain only their options.

```yaml
run_dir: runs/comparison
checkpoint_dir: models/ffno/eval_protocol/interp/checkpoints
inference:
  single:
    cond: {pressure: 100, power: 150, gap: 0.01}
  qoi: {enabled: false}
```

An included single, batch or optimize block runs unless `enabled: false`.
Single conditions and batch inputs are required; no input values are invented.
An explicitly disabled set of operations records `skipped` and its reason.
Missing requested inputs or failed operations produce a nonzero CLI exit.
An optional unavailable diagnostic records its reason without inventing a value.

Use `inference.batch.cases`, `inference.batch.conds`, or `inference.batch.csv`.
The CSV option declares `path` and `cond_columns`; paths in its structure column
are relative to the CSV. Cases may each supply `geom.structure_npz`.
Evaluation reads the saved held-out pairs; viz reads the selected model's
saved result paths, coordinates and case regions.

To evaluate an archive saved outside the selected checkpoint's normal `eval/`
directory, use an evaluation request:

```yaml
run_dir: runs/comparison
checkpoint_dir: candidates/C/checkpoints
evaluation:
  predictions_path: saved_pairs/winner_predictions.npz
```

`evaluation.predictions_path` is relative to this YAML or absolute. It defaults
to `eval/test_predictions.npz` beside the selected checkpoint. Run
`plasma-surrogate evaluate --config evaluate.yaml`; the output remains the
selected model's `eval/summary.json`, with its resolved input archive path.
The archive must match the saved checkpoint, test case and target order, and
pass content verification. Its saved mask and metric region are reused.
`evaluation.case_pairs` can request pair diagnostics on the same saved fields.

## Optimization

Optional inference-time derived fields:
these gradient helpers use grid-index spacing. Their output names do not
assert physical electric-field units or enable a dimensioned PDE operator.

```yaml
inference:
  derived_fields_strict: false
  derived_fields:
    - id: electric_field
      operator: negative_gradient
      source: plasma_potential
    - id: electric_field_magnitude
      operator: vector_magnitude
      sources: [electric_field_x, electric_field_y]
```

```yaml
inference:
  qoi:
    enabled: true
    uniformity: {target: electron_density, region: all_domain}
  optimize:
    backend: random
    n_trials: 20
    space: {pressure: [50, 150], power: [100, 300], gap: [0.005, 0.02]}
    geom: {geom_id: default}
    objective:
      mode: weighted_sum
      terms:
        - key: uniformity
          direction: min
          weight: 1.0
    constraints:
      - key: uniformity
        upper: 0.2
```

The uniformity bound is an example dimensionless coefficient-of-variation
limit; choose application limits and condition ranges for the selected model.
An infeasible search reports that outcome and never invents a best candidate.

## File path ownership

`run_dir`, `dataset.root`, `preprocessing.split.fixed_interp.path` and
`models.<name>.initial_weights_path` are relative to the declaring YAML. Shared
batch and per-case `geom.structure_npz` paths follow the same rule; CSV row paths
are relative to the CSV. Checkpoint paths are relative to the saved run. Generated
settings use `core.config.write_config` so moving the YAML preserves the source.
