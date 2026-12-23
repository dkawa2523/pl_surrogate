# 05 Inference and evaluation

## From a saved model to physical fields

Run the small table example from the repository root. The same commands work
with your own YAML. After fitting, `predict` needs the fitted artifacts,
the operating conditions, and any geometry required by the checkpoint.
It does not reopen the training index or teacher fields.

```powershell
python -m plasma_surrogate fit --config configs/examples/table.yaml
python -m plasma_surrogate predict --config configs/examples/table.yaml
python -m plasma_surrogate plot --config configs/examples/table.yaml
python -m plasma_surrogate evaluate --config configs/examples/table.yaml
```

`predict` takes new inputs. `plot` renders saved cases and training history.
`evaluate` recomputes held-out errors from the saved test pairs. A new
prediction without truth cannot supply those errors.

For a standalone fit, `run_dir` contains `checkpoints/`, `inference/`,
`eval/` and `viz/`. To use a comparison, set `run_dir` to the comparison
root and select its model and split in `checkpoint_dir`.

| Fitted model | Checkpoint path relative to `run_dir` |
|---|---|
| Standalone | `checkpoints` (default) |
| Single random split comparison | `models/<model_id>/checkpoints` |
| Named comparison split | `models/<model_id>/eval_protocol/<split>/checkpoints` |

Use the run name from `models` as `model_id`, even if its `kind` is
different. Named splits are `interp`, `extrap` and `structure_holdout`.
An explicit checkpoint outside the standalone default writes predictions to
`predictions/` beside the selected `checkpoints/`, with `eval/` and `viz/`
at that same level. Keep the same selection for all three operations.

For example, save the following request as `predict.yaml` for an FFNO fitted
on the declared three conditions with shared geometry. `run_dir` is relative
to this YAML. `checkpoint_dir` is relative to `run_dir` or absolute.

```yaml
run_dir: runs/comparison
checkpoint_dir: models/ffno/eval_protocol/interp/checkpoints
inference:
  single:
    cond: {c0: 0.2, c1: 0.4, c2: 0.8}
  qoi:
    enabled: false
```

Run `plasma-surrogate predict --config predict.yaml`. Supply at least one
`single`, `batch` or `optimize` block. An operation with `enabled: false` is
excluded. Explicitly disabling every operation records `skipped`. A batch
uses `conds` alone or a nonempty combination of `cases` and `csv`.
When both sources are present, explicit cases come first.

The loader matches checkpoint metadata with the runtime input mode, saved
grid, base geometry, target and feature schemas, prediction settings and
preprocessing digest. The checkpoint split selects the fitted condition,
target and spatial transforms. An incompatible artifact requires a new
`prepare` and `fit` with the current sources.

### Python reuse and saved results

The following code uses the standalone example fitted above. One predictor
can process multiple requests. `save_outputs=True` saves fields and replaces
the current case index. Omit it for in-memory predictions.

```python
from plasma_surrogate.infer import InferenceCase, Predictor

predictor = Predictor.load("runs/examples/table", inference={"qoi": {"enabled": False}})
request = {"c0": 0.25, "c1": 0.75}
result = predictor.predict(request, save_outputs=True)
density = result.fields_phys["ne"][0]
mask = result.geometry["mask_plasma"] > 0.5
print(density[mask].mean(), result.metadata["targets"])

rows = predictor.predict_batch([
    InferenceCase("baseline", request, geom={}, axis={}),
    InferenceCase("variant", {"c0": 0.30, "c1": 0.75}, geom={}, axis={}),
])
print(rows[1]["artifacts"]["fields_phys"])
```

Each scalar in `fields_phys` retains its shape `[1,H,W]` in the saved NPZ.
Use index `[0]` for a 2D plot. Python paths follow the working directory.
`Predictor.load` also accepts `checkpoint_dir`, `geometry_provider` (a
provider or an equivalent geometry directory) and `output_dir`. A custom
output directory holds its own result index. The CLI `plot` command uses
the standard directories in the table above.

`cases_summary.json` records case IDs, conditions, axis, geometry, QoI,
diagnostics, metadata and paths relative to the output directory. The CSV
is a scalar summary. `single/<case_key>/` contains `fields_phys.npz`,
`fields_model.npz`, `derived.npz`, `geometry.npz`, `qoi.json`,
`diagnostics.json` and `metadata.json`. Geometry preserves coordinates and
the domain for each case. Metadata includes units, actual condition and
feature order, selected case fields, descriptor profile, checkpoint identity,
fitted split, prediction settings and axis schema. `plot` reads the saved
domain for each case and writes its figures and tables under `viz/`.

### Per-case structure inputs

If the checkpoint consumes per-case grid features or descriptors, supply the
case geometry alongside the operating conditions. The same setting works with
the default checkpoint and with `checkpoint_dir`:

```yaml
inference:
  single:
    cond: {power: 0.6}
    geom:
      structure_npz: structures/design_12.npz
```

The path is relative to the inference YAML. For `inference.batch.cases`, use
`geom.structure_npz` in each case. For `inference.batch.csv`, set
`structure_npz_column` to the CSV column name. Its cells are paths relative to
the CSV. Supply the arrays selected by the saved feature declaration,
including `part_mask_stack` in fitted slot order for
descriptors. A request may supply a new structure file. Inference uses the
fitted feature order and scalers and records the file's SHA-256 digest.

Use the fitted reference geometry assets or an equivalent copy at
`dataset.geometry_root` for a checkpoint that relies on them. The coordinate grid and fixed channels of a compact
grid checkpoint must match the fitted grid. Descriptors can use a different
plasma mask on that grid. In that case, boundary, wafer and permittivity data
for the new mask are unavailable and prediction requires `phi_mode: direct`.
Use a single or batch request for new structure files. The NPZ selector is exclusive with
`geom_param` and alternative geometry selectors.
With a `parametric_parts` provider and a fixed domain, an explicit
`geom.geom_param` may generate coil masks, slot distances, geometric
summaries and source features from the fitted part definitions. These
generated fields use the same static maps, channel order and scalers.
`inference.optimize.geom_space` searches those parameters. Case-specific
descriptors, arbitrary material fields, vacuum inputs and varying domains
still require a case NPZ and cannot be optimized through this generator.
The optional comparison probe records a skip reason
for these checkpoints. Held-out benchmark evaluation and standalone inference
remain available.

For varying plasma domains on the same grid, set
`preprocessing.coord_features.case_varying_domain: true` during preprocessing.
Each case supplies its mask through its structure NPZ. Preprocessing derives
its raw distances and uses those case masks for fitted features, supervised
loss, and held-out metrics. Inference requires the NPZ for each request, even
for a table-only model that used case geometry for supervision. This path
checks the base coordinates and gets the domain from the NPZ. Case-specific
Dirichlet, wafer and permittivity data are outside this path. Use direct
prediction with case-aligned supervised losses. Diagnostics that require those
assets report why they are unavailable.

An explicitly declared all-domain table path does not require unused plasma
geometry. Its metadata records `domain_kind: all_domain`; plasma-specific QoI
and diagnostics are not enabled by treating the full grid as plasma.

For alternative-part geometry manifests, use `geom.alternative_id`.
Diagnostics record the actual
coordinate source and selected alternative. A batch-only request omits the
single-case run, and an explicitly supplied empty batch is rejected.

## Optional QoI and diagnostics

Set `inference.qoi.enabled: false` for field predictions without QoI. By
default, uniformity uses a configured target or the unique positive target.
When neither resolves, a field prediction reports that uniformity is
unavailable. An explicit uniformity target must match a prediction field.
Uniformity and weighted CV are undefined at exactly zero mean. The raw mean
remains available, and the result records `zero_mean` with its selected point
count. An optimization objective requiring that unavailable CV cannot select
the candidate as a valid optimum.

`inference.qoi.bohm_flux_proxy` reports the proxy
`max(ion_density, 0) * sqrt(max(electron_temperature, 0) + 1e-6)`.
It omits the charge/mass coefficient of a physical Bohm flux. Its output keys
use the full `bohm_flux_proxy_` prefix and include the definition and
`bohm_flux_proxy_is_physical_flux: false`. Units, when available, are the
declared density units multiplied by the square root of the declared
temperature units; the output does not claim particle-flux units. Defaults
require unique ion-density and electron-temperature roles in the saved target
metadata. A missing or ambiguous role records an unavailable reason. Explicit
`density_target` and `temperature_target` override role selection and must
match prediction fields. The `_area_mean` and `_area_cv` quantities use
coordinate channel 0 as weights, recording that definition and coordinate
source; interpreting them as an axisymmetric area statistic requires radial
coordinates. This proxy uses the same configured uniformity region.

Set `inference.ood.physics.enabled: false` to disable the potential Laplacian
and Dirichlet diagnostic group. Basic field statistics remain available, and
disabled measurements carry a reason. An explicitly enabled
`inference.ood.boundary_operator` remains an independent request. Omitting the
physics switch retains the available potential diagnostics.

Basic `min_<field>`, `max_<field>` and `finite_ratio_<field>` diagnostics inspect
the entire stored grid, including values outside a declared plasma domain.
`field_statistics_scope: all_grid` records that scope; min/max use finite values
and the finite ratio still reports nonfinite stored values. For physical-domain
conditions, use `domain_min_<field>`, `domain_max_<field>` and
`domain_finite_ratio_<field>`. They use the current case's declared domain
(`mask_plasma`, or full-grid support for `domain_kind: all_domain`), with
`domain_nonfinite_count_<field>` identifying invalid values there. An active
nonfinite value makes domain min/max unavailable with a reason; it is not
silently removed. An invalid value outside that domain does not invalidate
the domain statistics. These diagnostics never clip or change predictions.

For an axis window, a mean of field predictions can still be calculated
when QoI is unavailable. A numerical QoI or diagnostic contributes to a
window mean only when all samples provide a finite value. Selecting an
entire case with `window_max` requires finite uniformity in all samples.
Window means are saved as their own prediction case, with the input sample
keys recorded in diagnostics. A window maximum also receives an independent
case key. Its `aggregation.selected_sample_key` identifies the chosen snapshot,
so two windows sharing a peak preserve their respective requests.
`statistics_aggregation: mean_of_sample_statistics` identifies window-mean
diagnostics, including mean per-sample minima/maxima rather than extrema of the
averaged field. Scope labels and unavailable domain-statistic reasons are
preserved across the window.
`window_mean` requires identical coordinates and domains for every sample.
It saves the physical prediction mean, model-space prediction mean, and mean
of per-sample derived fields separately. With nonlinear transforms, inverse
transforming the model-space mean differs from the physical mean. Derived
fields are not recomputed from the mean. Aggregation metadata records these
definitions. These are snapshot operations, not a history-based dynamics model.

Dirichlet error requires a supplied mask with active points and a supplied
boundary value. Boundary-operator outputs require the selected fields and a
nonempty boundary band. Unavailable diagnostics record their reason and omit
the measurement and map. `wafer_only` requires a wafer mask.

The `potential_grid_laplacian_mae` diagnostic is the mean absolute
unit-index Laplacian of potential with pointwise permittivity weighting. Its
optional map and RMS use the same proxy. A dimensioned PDE residual requires
the coordinate system, grid spacing, equation terms, and boundary data.
Missing case permittivity or boundary data leaves the corresponding diagnostic
unavailable with a reason. Coordinate source and permittivity provenance are
recorded alongside the measurements.

## Physics Symbols

Physics, OOD diagnostics, and boundary-operator diagnostics resolve targets from
explicit symbols first, then unique target role/family metadata. Training reads
symbols and active terms from `train.physics`. Inference-specific symbol
overrides belong under `inference.ood.physics.symbols`.

```yaml
train:
  physics:
    symbols:
      potential: plasma_potential
    terms:
      poisson:
        weight: 0.1
```

This Poisson training term regularizes the model-space field on a
unit-index grid. The inference Laplacian proxy above describes its own
calculation on reconstructed potential.

## Derived Fields

Learned targets are checkpoint outputs listed in `output_layout.vars`. Derived
fields are inference-time products computed from physical-space learned targets.
They are not training targets and are not fed into loss.

By default, inference writes `E_mag` only when a unique potential can be
resolved from `inference.ood.physics.symbols` or target-role metadata.
The gradient operations, including `E_mag`, use grid-index
spacing, so their values are potential change per grid step.
Optional `inference.derived_fields` entries can request `negative_gradient`,
`vector_magnitude`, or `electric_field_magnitude`. Missing sources are skipped by
default; set `derived_fields_strict: true` to fail fast.

## Metrics

The `evaluate` command verifies the checkpoint, its preprocessing and the
saved test cases and prediction pairs in `eval/test_predictions.npz`. It
recomputes metrics from the matching prediction and truth arrays. Standalone
training writes these pairs. A benchmark can retain them in each model lane by
setting `eval.save_test_predictions: true`. This option stores full
fields and can use substantial disk space.

To evaluate a retained benchmark lane, point `run_dir` at the benchmark output
root and select its checkpoint relative to that root.

```yaml
run_dir: runs/comparison
checkpoint_dir: models/ffno/eval_protocol/interp/checkpoints
```

The result is written to `eval/summary.json` beside the selected checkpoint
directory. Evaluation reuses the saved prediction, truth, and metric region.
It opens the checkpoint for metadata and weight digest verification and uses
the saved preprocessing artifacts. The original teacher files are only needed
when producing the saved predictions.

For pairs saved elsewhere, such as an archive produced after validation-only
candidate selection, set `evaluation.predictions_path`:

```yaml
run_dir: runs/comparison
checkpoint_dir: candidates/C/checkpoints
evaluation:
  predictions_path: saved_pairs/winner_predictions.npz
```

Run `plasma-surrogate evaluate --config evaluate.yaml`. The explicit archive
path is relative to this YAML, or absolute; it is not relative to `run_dir`.
Omitting it retains the selected model's `eval/test_predictions.npz` default.
The same checkpoint, preprocessing, case order, target order and payload checks
apply to either path. Evaluation uses the archive's saved metric region, writes
the result beside the selected checkpoint, and records the resolved
`predictions_path` in the summary. It reads the original archive without copying
or modifying it and does not generate new predictions.

The current archive includes a digest of the saved arrays and metadata, including
the case order, mask, and metric region. Evaluation rejects a mismatch and
reports the verified digest as `prediction_payload_hash` and the selected region
as `metric_region`. The current format requires both fields and finite mask
values. Recreate incompatible artifacts through the current training path.

`evaluate` reports per-target mappings such as `rmse` and `rmse_plasma`.
Comparison leaderboards expose the same quantities in dynamic columns.

- `test_rmse_<var>`
- `test_r2_<var>`
- `test_rmse_<var>_plasma`
- `test_r2_<var>_plasma`

The evaluation expects the declared target set. An absent field, an empty
evaluation region, or non-finite active values mark that target invalid and
record a reason. An undefined R² for a constant target or one active point is
reported independently of a valid RMSE. Group metrics require every applicable
member to have a finite measurement.
`validity_flags` describes the selected comparison region.
`validity_flags_all` describes the full domain for CLI evaluation.

Spatial-distribution rows keep the selected region intact: non-finite active
truth or predictions invalidate measurements instead of silently dropping
points. Empty regions, zero truth norms, constant-field gradients, and
unconfigured physical bounds produce missing measurements with reasons.
Summary columns ending in `_n_valid` show contributing case counts; `n_cases`
is the total. Optional physical diagnostics in the quality table also expose
eligible counts and reasons separately from the primary score.
Masked pooling ignores excluded values before arithmetic. Spatial gradient
diagnostics use stencils whose required neighboring points are in the selected
region; values outside that region do not define a boundary derivative.

### Evaluate changes between held-out cases

To measure a model's response to a controlled change, supply case IDs from the
checkpoint's test partition in the evaluation YAML.

```yaml
run_dir: runs/example
evaluation:
  case_pairs:
    - reference: shape_a_at_operating_point_1
      variant: shape_b_at_operating_point_1
```

Each row in `eval/summary.json` reports the error of `variant − reference`
for each target in physical space. RMSE has the target's unit. Relative L2
divides the difference error by the norm of the true difference. Both cases
must share a coordinate grid. The plasma region is the intersection of their
two masks. A zero true difference makes relative L2 undefined. An empty
intersection leaves both metrics undefined. The result records the reason.

In a benchmark, `eval.case_pairs` accepts the same list for `single`
or `primary_axis`. The lane's `summary.json` uses the configured metric
region. A plasma-only region uses the intersection, and an all-domain region
uses the entire grid. These results are held-out diagnostics. Model and
checkpoint selection continue to use the validation results. Choose pairs
whose operating inputs or geometry match the change being tested.
When the benchmark retained its fields, supply different pairs in
`evaluation.case_pairs` and run `evaluate` to reuse the same predictions.

## Benchmark Tables

`fit` writes `leaderboard.csv` for a comparison. Each model row carries
`model_id`, target RMSE and R², `surrogate_quality_score`, primary metric
reliability, selection values and split provenance. `target_metrics_valid`
gates primary metric reliability. `diagnostics/diagnostics.csv` holds
available quality components, validity flags, eligible counts,
boundary/deep-region contrast, continuity ratios and distribution summaries.

Set `eval.mask_metrics` to `none` for the full grid or `plasma_only`
for the plasma region. When a compact pack's domain differs from the reference
geometry, Dirichlet and wafer breakdowns are unavailable with a recorded reason.
Boundary bands derived from the case domain remain available.
With `signed_quantile`, each case uses its own distances inside the domain.
Boundary-type metrics classify that same selected band. Dirichlet and wafer
masks can overlap. Interface points belong to neither mask.

For one scored target, the default benchmark primary metric is its physical
RMSE in the selected evaluation region. For multiple targets, set
`eval.primary_metric` explicitly: for example, `test_rmse_temperature` for
all-domain temperature error, `test_rmse_temperature_plasma` for plasma-only
temperature error, or `surrogate_quality_score` with a suitable
`eval.quality_score` configuration. Combining physical RMSE values across
different units would require an explicit scientific choice, so the benchmark
does not choose one target or a mixed-unit average implicitly.
Model selection uses the validation results. Sweep selection and final test
reporting are separate phases as described below.
The default `composite_v3` uses held-out error, available boundary/deep
contrast, continuity and the sign penalty for declared positive targets. A single-case
probe may add an observation to diagnostics. Its physics values are excluded
from comparison. The optional probe summary includes a reason when it was skipped.

Continuity compares mean gradient magnitude and absolute Laplacian magnitude
over centers whose complete finite-difference stencil lies inside the selected
region. Grid edges use one-sided gradients; Laplacians require an interior
cross stencil. Excluded values, including nonfinite values, cannot affect these
measurements. Missing stencils, nonfinite stencil values, or a zero reference
norm make that component undefined. Diagnostics record eligible point counts,
valid target counts, and reasons for each target. A weighted continuity term
requires both components for every scored target; otherwise the composite is
unavailable for selection. Choose a score appropriate for the target fields,
or explicitly set `continuity: 0` when that comparison is not meaningful.

Every quality row records the effective quality protocol version and a SHA-256
definition hash over all resolved defaults. `multiscale_scales` declares
the pooling scales used by the spatial score.

Dual-axis reports suffix per-split evidence with `_interp` and `_extrap`.
Only defined metric quantities are combined. Epochs, counts and provenance
stay separate. A missing or invalid lane or mismatched quality definition
invalidates combined quality. The dual validation value separately requires
both validation values to be reliable and have matching objective definitions.
Independent seed selection for a particular axis uses its own suffixed
validation value.

## Validation-only sweeps

Add `sweep` at the YAML root and call `fit`. Training disables test
evaluation for every candidate and ranks finite, reliable validation values.
Every active lane must retain the same train/validation/test membership and
validation meaning: metric/version, effective weights, targets/units, fitted
target transforms, validation truth and region. An active validation loss also
includes its actual physics or POD auxiliary contribution. A difference reports
the first differing setting and stops before final test evaluation. Model
architecture, optimizer, condition transforms and input features may differ
when they do not change that validation definition.

For example, add the following to a comparison containing a run named
`global_mlp`.

```yaml
sweep:
  params:
    models.global_mlp.lr: [0.001, 0.003]
  objective:
    model_id: global_mlp
    metric: auto_primary
    mode: auto
```

`auto_primary` resolves to the training validation selector, also named
`validation_selection_value`. `min` or `max` must agree with the selector.
With multiple models, `sweep.objective.model_id` is required. That model
determines the winning trial. The selected trial reports final test results
for every explicitly configured model. Ties retain the first candidate.

Dual-axis selection uses the declared validation weights. If either axis
has a validation case in the other axis's test set, combined trial selection
is rejected. Run separate searches with `eval_protocol.mode: primary_axis`
and `primary_split: interp` or `primary_split: extrap` in distinct run
directories. The axes can have different winners.

The winner is locked before test inference. Its saved checkpoints are restored
through the fitted `Predictor`. The sweep directory records each phase.

- `sweep/comparison_conditions.json`: common validation definition.
- `sweep/summary.csv`: validation rankings; trial test state is `not_requested`.
- `sweep/winner_lock.json`: selected configuration/checkpoint identities before
  any final test computation.
- `sweep/locked_best_config.yaml`: selected training recipe pointing at its
  trial directory. Use a new output directory if deliberately training it again.
- `sweep/locked_best_result.json`: final status, actual leaderboard location and
  reusable evaluation request paths.
- `sweep/selected_requests/<model>_<split>.yaml`: requests for the ordinary
  `evaluate --config` command.

Final test pairs and reports live beside the selected trial checkpoints. These pairs are retained even when
`eval.save_test_predictions` is false; nonselected trials have no test pairs or
test metrics. Checkpoint metadata continues to describe its original training
phase (`test_evaluation: not_requested`); the model summary and final result
describe the completed saved-model evaluation. The original metadata and
weights stay unchanged. Existing nonempty sweep directories are rejected.
The sweep reserves `run_dir` and `sweep`.

## Saved Missing Measurements

Saved result JSON and CLI JSON use standard JSON numbers: unavailable numerical
values are `null`, with the existing reason, validity flags and eligible counts.
Numerical Python APIs retain NaN for undefined measurements. A null value is
never a zero score or a feasible objective; consumers must check availability.
For example, a constant truth field has undefined R² even when RMSE is valid.
CV divides by the absolute nonzero mean and is invariant to positive unit
rescaling; a zero mean remains undefined.

## Optimization Objective

To search conditions for the standalone table example, save a new request
beside the `runs` directory and call `predict` with that file.

```yaml
run_dir: runs/examples/table
inference:
  qoi:
    uniformity: {target: ne, region: plasma}
  optimize:
    backend: random
    seed: 7
    n_trials: 8
    space: {c0: [0.1, 0.5], c1: [0.5, 0.9]}
    objective:
      terms: [{key: uniformity, direction: min, weight: 1.0}]
    output: {save_fields: top_k, top_k: 2}
```

The YAML default bounds are the selected split's training ranges. Available
backends are `random`, `optuna`, `csv` and `two_stage`. The Python method
`predictor.optimize` accepts explicit `space`, `geom_space`, `n_trials`,
`geom` and `axis`. Use `geom_space=None`, `geom={}` and `axis={}` for shared,
steady geometry. The optimizer saves `optimize/trials.csv`, `trials.json`,
`summary.json` and `best.json` in the prediction output. Check the status
and feasibility before passing `best_cond` and `best_geom_param` to another
prediction. `output.save_fields` controls trial field retention with `all`,
`top_k` or `none`.

The product objective mode is `weighted_sum`. Terms read scalar QoI first and
then scalar diagnostics. Constraints affect feasibility and `search_value`.
A random search with `backend_cfg.initial_cond` fixes only the first condition
vector. Each trial, including the first, draws any requested geometry within
`geom_space`. CSV candidates must satisfy both declared spaces. A repeated
metric contributes once per configured term to the weighted sum.

Use `inference.benchmark_probe.enabled: true` for a comparison
probe. Its model summary records `status`, `skip_reason`, `objective_value`,
`search_value` and constraint violations under `optimize`. A failed objective
sets `probe_failed` and invalidates the run independently of test metric
reliability. Set `inference.optimize.enabled: false` to request only
single and batch probes.

`no_feasible` means a finite objective was evaluated but no feasible candidate
was found. There is no best input, objective value, or saved best prediction;
trial records retain the evidence. This completed search has exit code zero.
Check `optimize.status` before using an optimum. `failed` means no finite objective could be
evaluated. Required-operation failures and invalid evaluations propagate to the
task status and nonzero CLI exit. Unavailable optional diagnostics are reported
independently and do not become zero-valued observations.
