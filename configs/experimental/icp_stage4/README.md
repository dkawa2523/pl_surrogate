# ICP Stage4 Core4 Structure Evaluation

Use [the current operator workflow](../../../README_ICP.md) for the
359 ignited cases, dimension and union-SDF inputs, and Bohm-flux optimization.
The separate Core4 comparison here uses the full 360 cases. Its structure
runs learn geometry through spatial features with only `pp` and `pp0` as
scalar conditions.

For a one-epoch fixed-geometry example using all seven scalar conditions and
the linear dataset, run from the repository root with an installed Torch build.

```powershell
$py = ".venv-torch/Scripts/python.exe"
$example = "configs/experimental/icp_stage4/icp_stage4_core4_cno_smoke.yaml"
& $py -m plasma_surrogate run --config $example
& $py -m plasma_surrogate plot --config $example
```

The example evaluates CNO and restores it for one case and a two-case batch.
Find results under `runs/examples/icp_core4_cno`.

For the product-boundary policy, see
`docs/icp_stage4_external_vs_core.md`. In short, ICP-specific objectives,
coil-series constraints, line-profile plots, and publication color scales stay
in external scripts/configs; the core package keeps only generic field-learning
and optimization features.

## Config Policy

The Core4 generator shares the recipes in `configs/benchmarkrun_ext0520/gec.yaml`
and sets the ICP data, centimetre axes, profiles and loss weights.
`conference_structure_feature_study.yaml` and prior `generated*` directories
document past studies. Generate a fresh root for a different comparison.

## Dataset

ICP_stage4 is treated as 60 coil-structure groups times 6 process conditions,
for 360 cases. The Core4 targets are `ne`, `ni`, `Te`, and `phi` on a fixed
grid. Splits use `split_group` so cases from the same coil structure stay in
one split.

Primary dataset roots:

- `data/outputs_icp_stage4_enriched_360_csv_npz_core4_struct_spatial_v1`
- `data/outputs_icp_stage4_enriched_360_csv_npz_core4_part_sdf_lite_v1`

Reference roots:

- `data/outputs_icp_stage4_enriched_360`
- `data/outputs_icp_stage4_enriched_360_csv_npz_core4_linear`

Before training, check:

- `index.csv` has 360 rows and `index_smoke.csv` has 36 rows.
- `cond_columns` are `pp, pp0` for structure datasets.
- `structure_npz` exists for structure datasets.
- `part_sdf_lite_v1` conversion includes per-case `part_mask_stack` if
  `part_lite_v1` will be evaluated.
- `nncoil` slice counts are reported separately because the fixed test split is
  not perfectly balanced by coil count.

Read-only audit:

```powershell
py -3 scripts\audit_icp_stage4_core4_dataset.py `
  --dataset-root data\outputs_icp_stage4_enriched_360_csv_npz_core4_part_sdf_lite_v1 `
  --source-root data\outputs_icp_stage4_enriched_360
```

## Convert

Linear reference dataset:

```powershell
py -3 scripts\convert_outputs_icp_stage4_enriched_to_csv_npz_core4.py `
  --dst-root data\outputs_icp_stage4_enriched_360_csv_npz_core4_linear
```

Structure spatial dataset:

```powershell
py -3 scripts\convert_outputs_icp_stage4_enriched_to_csv_npz_core4.py `
  --structure-spatial-v1 `
  --dst-root data\outputs_icp_stage4_enriched_360_csv_npz_core4_struct_spatial_v1
```

Part dataset for both `icp_part_sdf_lite_v1` and `part_lite_v1`:

```powershell
py -3 scripts\convert_outputs_icp_stage4_enriched_to_csv_npz_core4.py `
  --part-sdf-lite-v1 `
  --dst-root data\outputs_icp_stage4_enriched_360_csv_npz_core4_part_sdf_lite_v1
```

The part conversion writes fixed-slot SDF channels and `part_mask_stack`.
`icp_part_sdf_lite_v1` uses the SDF slots; `part_lite_v1` uses order-invariant
part summary channels derived from the stack.

For an existing Core4 dataset created before `part_mask_stack` was persisted,
prepare a corrected dataset without rereading the roughly 50 GB raw COMSOL
exports. Field NPZ files are hard-linked when the filesystem permits it:

```powershell
.venv-torch\Scripts\python.exe scripts\prepare_icp_stage4_part_lite_dataset.py `
  --src-root data\outputs_icp_stage4_enriched_360_csv_npz_core4_part_sdf_lite_v1 `
  --dst-root data\outputs_icp_stage4_enriched_360_csv_npz_core4_part_lite_v2
```

## Generate Configs

Run the following commands in one PowerShell session. Use a fresh output
root for each profile or budget.

```powershell
$py = ".venv-torch/Scripts/python.exe"
$scripts = "experiments/icp_stage4/scripts"
$r = "runs/icp_stage4_core4_frozen"
$models = @("global_mlp", "deeponet_pod", "unet", "unetpp", "unetpp_attn", "fno", "ffno", "cno", "cno_operator_unet")
& $py "$scripts/generate_icp_stage4_core4_benchmark_configs.py" --part-lite-v1 --primary-split structure_holdout --sizes smoke full --models @models --full-epochs 80 --out-root "$r/configs" --run-root $r
```

Use `--part-sdf-lite-v1` for fixed slots or `--structure-spatial-v1`
for the spatial profile. Each flag supplies its own default data directory.
Use `--dataset-root` to override the location.

For structure configs, the generator writes:

- `dataset.cond_columns: [pp, pp0]`
- `runtime.input_mode: table_plus_structure`
- `runtime.structure.feature_profile` matching the selected profile
- robust condition scaling
- structure-group held-out train/validation/test splits
- required `base_case_id` grouping with fail-fast split validation
- strict case feature-pack and physical `r/z` coordinate contracts
- `log10_floor` for `ne` / `ni`, `log1p` for `Te`,
  `signed_log1p` for `phi`
- train-split-only fitted quantile bounds applied symmetrically during inverse transforms
- plasma-only supervised Huber loss with target weights
- explicit `inference.qoi.uniformity` and positive postprocess defaults

Use `--linear-target-preprocessing` only for legacy comparison.

## Run Training And Evaluation

```powershell
$roots = @("--config-root", "$r/configs", "--run-root", $r)
& $py "$scripts/run_icp_stage4_core4_benchmarks.py" @roots --sizes smoke --models ffno deeponet_pod
& $py "$scripts/run_icp_stage4_core4_benchmarks.py" @roots --sizes full --models @models
& $py "$scripts/summarize_icp_stage4_core4_benchmarks.py" @roots --sizes full --models @models --out-dir "$r/summary"
```

Each fit stores the command, effective configuration, package and execution
log under `$r/<size>/.records/<model>/`. Reusing a result requires matching
completion evidence. Six groups in the smoke data suffice for an integration
check. Use the full 60 groups for a structure comparison with disjoint
training, validation and test groups (48/6/6, 288/36/36 cases).

Before optimizing, inspect case-level errors in physical units, gradients,
multiscale errors and clipping at fitted bounds. The earlier UNO tuning
and spatial learning studies used archived settings. The current comparison
and validation-only seed selection are described in
[the operator workflow](../../../README_ICP.md).

## Optimize Coil Structure And Process

Set $ffnoRun to a current trained FFNO run with the parametric parts provider.
The resolved configuration supplies the dataset, index and reference conditions.
The saved part masks define the coil slot order. Search results are saved in
optimize/summary.json, optimize/best.json and optimize/trials.csv.
The best fields and geometry are referenced in cases_summary.json.

Process + layout smoke:

```powershell
.venv-torch\Scripts\python.exe experiments\icp_stage4\scripts\run_icp_part_sdf_shape_optimize.py `
  --run-dir $ffnoRun `
  --model ffno `
  --out-dir reports\icp_stage4_part_lite_v1_optimize_smoke\ffno `
  --reference-case-id case_g002_op01 `
  --space-mode layout `
  --condition-mode dataset_bounds `
  --n-trials 32 `
  --n-initial 16 `
  --top-k 4 `
  --local-trials-per-seed 4
```

Final candidate search:

```powershell
.venv-torch\Scripts\python.exe experiments\icp_stage4\scripts\run_icp_part_sdf_shape_optimize.py `
  --run-dir $ffnoRun `
  --model ffno `
  --out-dir reports\icp_stage4_part_lite_v1_optimize_final\ffno `
  --reference-case-id case_g002_op01 `
  --space-mode layout `
  --condition-mode dataset_bounds `
  --n-trials 512
```

The layout and transform searches default to `two_stage` with a normalized
`weighted_sum` objective. Use `--space-mode coil_series` for scrambled Sobol
sampling with geometry diversity selection (`structure_diversity`), or replay
explicit layout candidates with `--backend csv --candidate-csv <path>`.
Feasible trials are selected first, and physics / boundary terms are
configured as ordinary objective terms or constraints. Re-score the top FFNO
candidates with UNet/CNO before selecting 3-5 designs for high-fidelity COMSOL
validation.
