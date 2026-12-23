# Public preparation and smoke checks

These files prepare existing COMSOL teachers for the surrogate foundation.
They do not select a production training budget or establish model accuracy.
All original dataset files and the 550/50 cohort partition remain unchanged.

| Configuration | Inputs | Executed |
| --- | --- | --- |
| `preprocess_table_clean550.yaml` | 32 conditions: pp, pp0, complete six-slot coil vector | Public preprocess on all 550 cases; fixed 400/75/75. |
| `preprocess_union_sdf_cm_clean550.yaml` | pp, pp0, shared coordinates, case union SDF in cm | Public preprocess on all 550 cases; fixed 400/75/75 and all 110 input layouts. |
| `smoke_table_12.yaml` | Same table representation | Public train, infer, evaluate; 6/3/3 cases, 2 epochs, CPU. |
| `smoke_union_sdf_cm_12.yaml` | Same spatial representation | Public train, infer, evaluate; 6/3/3 cases, 2 epochs, CPU. |

The full configuration names explicitly describe preprocessing. Their epoch,
learning-rate and model-capacity budgets have not been chosen for production.
Choose and record those settings before using a full recipe for training;
library defaults are not an approved production protocol. The small budgets
in the smoke configurations are exclusively route-verification settings.

Use the ordinary entrypoint, for example from the repository root:

```powershell
.venv-torch/Scripts/python.exe -m plasma_surrogate preprocess --config runs/foundation_teacher_preparation_20261123/prepared_configs/preprocess_table_clean550.yaml
```

The existing completed output is preserved under `prepared_runs/`. Use a new
run directory for a new execution rather than overwriting this record.

## Units and data origin

`source_unit_headers.json` preserves original COMSOL target CSV headers and
the actual model's parameter expressions. The raw numerical parameters feed
`Psp = pp[W]` and `p0 = pp0[torr]`; the input numbers were not converted to SI.
The source probe independently observed pp0=0.017931 giving p0=2.390596782 Pa.
Coordinates are r/z in cm. The existing ne/ni targets are m^-3 and phi is V.

COMSOL exports `plas.Te (V)`. The established dataset represents electron
temperature in eV: kBT/e expressed in volts and kBT expressed in electronvolts
have the same numeric value. No numerical conversion to K or J was performed.
This convention is also stored in each configuration's task metadata.

The historical compact `union_sdf` is derived using converter grid-index
steps. It was not simply labeled cm. `build_prepared.py` creates a separate
analytic Euclidean signed-distance input from each original physical coil
rectangle and the original physical coordinate arrays. The new input contains
only `union_sdf`; teachers are never used to generate it. All 110 layouts were
checked for finite values and for sign agreement with independent rectangle
containment. Original structure arrays are retained by the source index.

## Actual checks

`public_check_status.json` records the executed CLI commands, exit codes and
CPU environment (`CUDA_VISIBLE_DEVICES=-1`, thread limits 2). All six smoke
commands exited zero. The full table preprocessing independently confirmed:

- exact 32-condition and four-target order;
- source r/z coordinates and cm unit declarations;
- fixed train400/validation75/test75 membership and train-only scaler identity;
- training-condition means and physical phi mean/std against raw training NPZ;
- no full-data model training or checkpoint creation.

The full spatial preprocessing also completed through the public entrypoint.
`full_spatial_preprocess_verification.json` checks all 550 stored SDF arrays
against their physical source inputs, including their order and `cm` unit.
An independent grouped-moment calculation used exactly the 400 training rows
(80 physical input files, 105,600,000 grid values). Its SDF mean/std were
8.047198516826375 / 5.294028038018652 cm, agreeing with the saved fit to f64
roundoff. The all-550 contrast was 8.63589341837801 / 5.704554714228184 cm and
was not the fitted transform. Target transforms and training-case identity
matched the table representation. No full spatial model was trained.

Both smoke models preserved the source physical teacher fields exactly.
Independent active-plasma RMSE matched the saved evaluation, and ordinary
saved inference reproduced the retained test predictions. Maximum relative L2
differences were 9.79554e-8 (GlobalMLP) and 1.19121e-9 (FFNO). Checkpoint files
were unchanged by inference and evaluation. These are functionality checks;
the two-epoch errors are not production accuracy results.

The first independent condition-scaler check incorrectly accumulated the CSV
float64 values instead of the actual declared float32 model encoding. It was
corrected to reproduce that input representation before independent float64
accumulation. No product source, data, scaler or numerical tolerance changed;
the initial diagnostic is retained as `reference_dtype_initial_check.json`.

`build_prepared.py` and `run_public_checks.py` are recorded preparation scripts
inside this run, not new permanent product stages or model implementations.
