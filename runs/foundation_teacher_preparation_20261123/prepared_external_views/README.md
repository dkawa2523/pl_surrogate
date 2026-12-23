# New COMSOL teachers connected to the prepared surrogate inputs

This reference-only view was written after both new compact cohorts completed
their raw, conversion and integrity audits. Every new field/structure payload
was rechecked against the audit checksum, expected case, shape, original
domain, coordinates, target units and process inputs. Readiness is recorded
in `preparation_status.json`; it was not inferred from a partial index or a
solver status label alone.

| View | Fixed training | Fixed validation | New test | Interpretation |
| --- | --- | --- | --- | --- |
| `geometry485/` | Existing 400 | Existing 75 | Center 10 | New physical geometries at the training-center operating tuple. |
| `mixed505/` | Same existing 400 | Same existing 75 | Original pilot 30 | New geometry plus operating-condition extrapolation. |

The two test cohorts are not pooled into one macro score. They use the same
ten new geometries, not forty independent geometries. The historical 75-case
test set remains in the original clean550 view and is not part of these new
test views. Original raw files, input views, indexes and case records were
not changed or deleted.

Each view contains:

- `index_table.csv`: pp/pp0 plus thirty complete per-coil scalar conditions;
- `index_union_sdf_cm.csv`: pp/pp0 plus a physical case-input SDF;
- `split_membership.json`: exact 400/75/10 or 400/75/30 membership;
- `preprocess_table.yaml` and `preprocess_union_sdf_cm.yaml`: ordinary public
  preprocessing requests with no selected production training budget.

Both CSV variants use absolute references to the original teacher payloads.
The shared `new_shape_inputs/` contains ten analytic Euclidean union SDFs in
cm, constructed with the same recorded input-only function used for the
existing 110 geometries. Repeated operation cases reuse the same corresponding
shape input. Source compact SDFs were not relabeled or overwritten.

Conditions pp and pp0 retain their original numeric values; the source model
uses `Psp=pp[W]` and `p0=pp0[torr]`. Coordinates and the new SDF are cm; primary
targets are ne/ni in m^-3, phi in V, and electron temperature in eV under the
documented numeric-equivalent `plas.Te(V)` convention. No target clipping or
temperature-number conversion is performed by this view. The two prior
off-state training candidates are retained. New cases are all retained and
are not silently labeled as ignited or removed by this preparation.

## Actual use of a fixed new case

`saved_smoke_demo/` contains new output directories from public
`InferenceEngine.from_run(...).single_run(...)`, using each existing two-epoch
smoke checkpoint unchanged. Both models received the fixed first center case
`layout_n2_s01_geometry_center`. Required four fields, saved physical arrays,
coordinates, masks, target units and actual input values were verified; the
FFNO input also matched its physical SDF checksum and cm declaration. Saved
checkpoint files were unchanged before and after this reuse.

This demonstrates that the new real inputs/teachers are connected to the
existing surrogate foundation. It is not a production accuracy acceptance or
a test-based model selection. No retraining was performed. The new 485/505
preprocessing requests have been generated and parsed, but were not executed;
the completed full preprocessing checks remain the two 550-case routes.

## Public CSV/NPZ audit of all four new requests

After preparation, all four configurations were actually run through the
ordinary `python -m plasma_surrogate audit --config ...` entrypoint, using
CPU thread limits 2. `public_audit_status.json` records every command, exit
code, report path and checksum. All four exited zero:

| Request | Cases read | Conditions | Raw target arrays checked |
| --- | --- | --- | --- |
| geometry485 / table | 485 | 32 | 1,940 |
| geometry485 / union SDF | 485 | 2 | 1,940 |
| mixed505 / table | 505 | 32 | 2,020 |
| mixed505 / union SDF | 505 | 2 | 2,020 |

Each target array was float32, 440×600, with 264,000 finite values and no
shape, missing-input or nonfinite-condition violations. Counts above include
repeated reads across requests and are not counts of independent teachers.

The public audit's scope is raw input/target inspection. Its
`active_domain_validity: unverified` declaration is preserved: it does not
select a physical domain or replace the independent COMSOL/domain audits.
It also does not generate or fit feature transforms. For the spatial inputs,
a separate read using the existing `case_structure_io` decoder checked all
case references to 105 distinct required SDF NPZ files per view for numeric
finite arrays and the correct shape. That check is input decoding, not
preprocessing.

Only audit reports/manifests were produced in the four new run directories.
No preprocessing/scaler or checkpoint directory was created. The new 485/505
preprocessing requests and training budgets therefore remain unexecuted and
unselected, respectively. Original input views, indexes, configurations and
case results were unchanged.
