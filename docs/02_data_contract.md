# 02 Data Contract

`audit` inspects raw target shapes, real numeric dtypes and finite/NaN/±Inf
coverage without loading geometry or changing fields. Nonfinite raw points give
`needs_review`. Their relevance depends on the selected training domain. Preprocessing validates
the actual selected support. Invalid array representations fail the audit.

Structure holdout metadata reports `group_disjoint` for partitioned group IDs.
The value `structure_content_identity: unverified` indicates that the
actual input fields may recur under different group labels. Experiments
that claim shape generalization must also compare the actual declared inputs.

`dataset.type` explicitly selects `csv_npz` or the built-in `synthetic` example.
Omitting the type is an error. The `csv_npz` reader uses case IDs,
condition columns, an axis column, and references to field and structure
archives to build the internal fixed 2D grid representation. Product datasets
declare predicted fields through `dataset.targets[]`.

External roots such as `run_dir`, `dataset.root`, and `preprocessing.split.fixed_interp.path`
are relative to the YAML file that declares them. `index_csv`, per-case target
and input archive references, and `geometry_root` are relative to
`dataset.root`. A direct Python dictionary uses normal current-directory paths.
Reading a dataset does not search another directory when a path is missing.

`dataset.geometry_root` can point directly to the directory containing
`mask_plasma.npy` or to a parent with a `geometry/` child. Relative paths are
resolved under `dataset.root`. The default is its `geometry/` child. Reading
and auditing the condition/target table do not require geometry. A selected
spatial feature, plasma-only transform/loss, descriptor or diagnostic checks
the assets it actually consumes.

```yaml
dataset:
  type: csv_npz
  root: data
  index_csv: index.csv
  cond_columns: [power, pressure]
  targets:
    - id: electron_density
      source_key: electron_density_field
      role: density_electron
      positive: true
      field_family: density
      default_region: plasma_only
      value_transform: identity
      units: m^-3
      dtype: float32
```

For this declaration a row of `data/index.csv` can be written as follows.

```csv
case_id,axis,power,pressure,fields_npz
sample_01,0,100,15,fields/sample_01.npz
```

The archive `data/fields/sample_01.npz` must contain the real two-dimensional
array `electron_density_field`. The loader accepts `[H,W]` and `[1,H,W]` and
removes the leading singleton axis. All cases and targets share the grid shape.
Use unique case IDs and supply enough cases for nonempty training, validation
and test partitions. When making predictions, pass the declared scalar names
`power` and `pressure` in the same physical units.

## Target declaration

Each target has a logical `id`. Its `source_key` selects the array in the
archive and defaults to the ID. The loader reads physical values as
`float32` and requires `value_transform: identity`. The declared `units` and
`dtype` describe those values. Training transforms are set separately under
`preprocessing.scalers.target_transforms.<id>`.

Diagnostics use `role`, `field_family` and `positive`. For example, a positive
density can still have negative predicted values, which the diagnostics
can flag. `default_region` records metadata. The loss and evaluation settings
determine which points enter each calculation.

The order of `dataset.targets` is saved in `preprocessing/schema.json`.
The loader derives the runtime target order and role lookup from this list.
The same file records coordinate order, shape, source, declared coordinate
units, and the reference geometry digest.

## Case inputs and masks

- Scalar conditions are keyed by column name and may be physical values such
  as pressure or power outside `[0,1]`. The case axis separately stores
  the declared time or phase value. When a trajectory identifier is supplied,
  it is available for grouping samples before fitting or pairing.
- Case-varying plasma geometry supplies `mask_plasma` on the grid. A configured feature may
  also consume part masks, coil masks, or explicitly declared spatial fields.
  Spatial model inputs must be available when making predictions.
- A fixed-domain material-input archive only needs the declared arrays. It
  need not duplicate a shared plasma mask. An all-domain path can omit plasma
  geometry when fitted transforms, model inputs, losses and evaluation do not
  request it. The grid then records `domain_kind: all_domain`. Explicit
  physical coordinates can still be supplied independently.
- `valid_field_mask`, when present in a producer's archive, describes where
  field observations are available. `mask_plasma` describes geometry. The
  supervised loss and evaluation each select the regions they consume. The
  structure reader loads the geometric masks and declared input fields used
  by that path. Observation coverage belongs with the observation consumer.

## Role resolution

Use explicit `train.physics.symbols` or `inference.ood.*.symbols` for a
particular calculation. Where a role is inferred, the calculation uses
a unique `role` and then a unique `field_family` in the ordered target list.
Missing or ambiguous required roles raise an error.

## Coordinates

Set `preprocessing.coord_grid_source` to select the coordinate encoding.

| Value | Data |
| --- | --- |
| `normalized` | Dimensionless generated coordinates |
| `coord_grid` | `coord_grid.npy` with two components on the field grid |
| `rz_linear` | `r_coords.npy` and `z_coords.npy` |

Requested arrays must exist, be finite, and match the field shape. Set
`task_spec.grid_spec.coord_units` using the coordinate component names.
Units describe the input values. Differential proxies computed at unit
index spacing remain proxies.

## Transform boundary

Runtime value transforms, scalers, fit scope, and clipping are configured under
`preprocessing.scalers.target_transforms.<target>`. The fitted scaler and
transform artifacts for the chosen split are loaded through `TransformBundle`,
which applies the training transform and restores physical values for inference
and evaluation.

## DeepONet sampling and reuse

The training bundle uses the tasks listed in the current
`preprocessing/validation/repro_hashes.json` and checks each index and its
metadata. Only `uniform_fixed` sampling is implemented. A previous sampling
directory on its own cannot enable a task after preprocessing is rerun. For
inference the checkpoint carries the selected model inputs. Training-only
sampling indices are unnecessary.
