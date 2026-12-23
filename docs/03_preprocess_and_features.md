# 03 Preparation and features

Choose the entry point that matches the available inputs.

| Command | Reads | Produces |
| --- | --- | --- |
| `audit` | Condition table and raw targets | Coverage, ranges and issues under `data_cleaning/` |
| `features` | Declared shared geometry | Geometry cache under `featurization/`, without requiring the case index or targets |
| `prepare` | Dataset, geometry, required case inputs and split settings | Feature packs, memberships and fitted transforms under `preprocessing/` |
| `fit` | Training settings and the same declared data | Prepared data if needed, selected checkpoints and held-out results |

Run `prepare` again when input data, geometry, sampling or fitted feature
settings change. The completed preparation is marked by
`run_dir/resolved_config.yaml`, which stores the effective configuration and
a source digest. Training checks these before reuse. A failed rebuild cannot
supply a completed preparation to prediction or evaluation.

`preprocessing.sampling.deeponet` configures sensor and query sampling.
Use `uniform_fixed` with the required counts and seed for each task.

The `run` command executes the ordered root-level `steps` list. Without
explicit steps, it runs `fit`. A single-model run with `inference` and no
comparison settings continues with `predict` and `evaluate`.

## Files under `preprocessing/`

| File or directory | Contents |
| --- | --- |
| `schema.json` | Ordered targets with roles and units, grid metadata, geometry digest, condition order and snapshot axis |
| `split/split_<name>_v1.json` | Ordered training, validation and test case IDs for one requested split |
| `features/*_meta.json` | Channel order, shape, declared input units and storage groups for each feature pack |
| `scalers/by_split/<name>/cond_scaler.json` | Condition statistics, fitted training membership digest, target transforms and clipping bounds |
| `scalers/by_split/<name>/y_scalers.json` | Affine parameters for each target |
| `scalers/by_split/<name>/coord_feature_scaler.json` | Spatial channel transforms applied after the distance transform |
| `scalers/by_split/<name>/distance_transform_stats.json` | Training-derived distance scales |
| `validation/report.json` | Prepared splits, selected features and applied coordinate source |
| `validation/repro_hashes.json` | Digests of the split plan and configured sampling tasks |
| `validation/runtime_schema_hashes.json` | Target and feature schema digests |

## Target Transforms

`preprocessing.scalers.target_transforms.<target>` is the source of truth for
runtime target value transforms, scaler type, fit scope, and clipping. The
resolved contract is written to scaler artifacts and loaded through
`TransformBundle`.

The supported value-transform choices and equations are listed in the
[YAML reference](06_yaml_reference.md). Select transforms using physical
validation results and reuse the saved choice at inference. A transformed-space
score does not establish physical positivity or accuracy. The raw dataset
declaration continues to use `value_transform: identity`.

Clipping modes are `none`, train-only `quantile`, and explicit
`physical_bounds`. Prefer `physical_bounds` when low-power, off-state, or other
rare physical regimes are meaningful. Quantile clipping removes
the clipped tails from both training and inverse prediction.

`dataset.targets[]` describes how to read raw fields and attach metadata. It
does not replace preprocessing target transform config.

For `fit_scope: plasma_only`, target statistics use the raw domain selected
for spatial supervision and evaluation. A compact structure pack supplies one
shared mask for a fixed domain or one mask per case for varying domains. The
base geometry supplies the mask when no compact structure pack is configured.
Each split fits its transforms on its own training cases.

## Selecting data for fitting

`preprocessing.split` controls the seed, ratios, interpolation mode, fixed
membership and group selection. For a standalone model the active split is
`preprocessing.scalers.fit_split`, normally `random`. Setting
`preprocessing.split.fixed_interp.only: true` selects only `interp`.
When `fixed_interp.path` supplies the selected split, `fit` checks the
file's ordered memberships against the prepared split. After changing any
partition, run `prepare` again. Neither `predict` nor `evaluate` needs that
external partition file.

For comparisons, set `eval_protocol.mode` to `single` for `random`,
`primary_axis` for the selected `primary_split`, or `dual_axis` for both
`interp` and `extrap`. Each model uses the transforms fitted on its own
training partition. Specifying a fit split outside the requested protocol
is an error. Each saved checkpoint records its split.

An explicit structure holdout requires usable structure groups. It does not
fall back to a case-wise split or require an unused condition-based split to
succeed. Repeated operating conditions across held-out geometry groups are
compatible with a study of new geometries at known operating points. Compare
the actual input-field contents as well as group IDs before claiming shape
generalization.

## Grid and membership

The loader derives the C-order `[C,H,W]` field layout from the ordered targets
and grid shape in `schema.json`. It also checks the fitted coordinate source,
coordinate array digest and reference geometry. The grid records
`domain_kind: plasma` for a supplied domain or `domain_kind: all_domain`
for full-grid support. Plasma-dependent calculations require domain data.

Fitting and held-out evaluation check the complete ordered split plan and
the training membership used for scaling. Partitions must be nonempty and
case IDs must be unique within and across them. To exclude unused examples
in a controlled subset, set `preprocessing.split.fixed_interp.allow_unassigned`
to `true`. Prediction on a new input uses the fitted transforms and checkpoint
without reading training memberships or sampling indices.

The supported product layout is a fixed 2D grid. Time and phase currently
condition a single field snapshot. The axis schema records the time unit when
one is declared. Temporal pairing stays within the same identified trajectory
and training partition. Current inference can aggregate snapshot predictions
over a declared axis window. History-window training, sequence models, and
other field layouts are future extensions.

## Runtime Structure

Set `runtime.input_mode` to `table_only` or `table_plus_structure`.

An optional feature profile expands a named recipe into ordered channels. Adapter
mode selects how an eligible model consumes them. Provider mode selects the
geometry source. A `table_only` model may also have spatial supervision whose
geometry is consumed by fitting, loss, or evaluation. With
`table_plus_structure`, either explicit `coord_features.channels` or a profile
declares model inputs. The saved ordered channels and fitted transformations
are authoritative. The feature pack records the actual channel order.

For case-varying domains, each case archive's `mask_plasma` defines its geometry
region. Fixed-domain input fields reuse shared geometry or declared all-grid
support. Selected channels determine which additional geometry data are
needed. Declared `case_input_fields` provide spatial model inputs and units. Model
features use fitted transforms where configured. Spatial supervision and
evaluation read raw masks and distances from the compact packs independently
of the model's feature list. Source observation validity describes where
measured values are available.

## Feature Rules

- Feature order is an artifact contract.
- Explicit channel order is retained, including user-defined input fields.
  Declared input fields omitted from the channel list are appended in sorted
  order. Each field's declared unit is saved with the feature metadata.
- Fitting and prediction consume the same ordered feature list.
- Descriptor profiles describe the model's optional structure-vector inputs.
- Missing required feature artifacts should fail before model construction.
- `smooth_structure_v1` is an available order-invariant recipe when structure
  imprinting is a risk. It uses coordinates, plasma mask, signed distance,
  boundary proximity, and union-of-solids proximity, and excludes raw normals,
  curvature, and nearest/second-part summaries.
