# GEC-CCP Trustworthy v2 Benchmark Runbook

This runbook rebuilds and evaluates the 27 / 54 / 78-case GEC-CCP benchmark
after the data-leakage and structure-input review. Run all commands from the
repository root in Windows PowerShell.

Do not reuse `data/outputs_merged_td_csv_periodic_ext0520` or
`runs/gec_ccp_trustworthy_v1` for v2 results. Those artifacts omit `PA`, do not
carry the exact case structure through every model, and predate split-specific
train-only transforms and validation-only selection.

## 1. Environment

```powershell
Set-Location C:\Users\user\Desktop\pl_surrogate
py -3.10 -m venv .venv-torch
.\.venv-torch\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv-torch\Scripts\python.exe -m pip install -r requirements-cuda-cu128-py310.txt
.\.venv-torch\Scripts\python.exe -m pip install -e ".[dev]"
```

## 2. Build the v2 dataset

The default source is:

```text
data/outputs_merged_td_all_success_pa_ext0520
```

Convert all 78 solutions. The converter now uses `PP0,Td,gamma,PA` by default,
preserves `base_name` and structure provenance, and emits deterministic nested
`index_27.csv`, `index_54.csv`, and `index_78.csv` files.

```powershell
.\.venv-torch\Scripts\python.exe scripts/convert_outputs_merged_td_to_csv_npz.py
```

Enrich each base structure from the real COMSOL MPHTXT `edg` connectivity and
geometric entity IDs. This creates 12 fixed semantic boundary slots per
base2/base3/base4 alternative; the plasma mask is preserved because these are
boundary-line features, not solid regions.

```powershell
.\.venv-torch\Scripts\python.exe external_tools/structure_converter/convert_mphtxt_to_parametric_parts.py
```

The resulting dataset is:

```text
data/outputs_merged_td_csv_periodic_ext0520_v2
```

Basic checks:

```powershell
(Import-Csv data/outputs_merged_td_csv_periodic_ext0520_v2/index.csv).Count
(Import-Csv data/outputs_merged_td_csv_periodic_ext0520_v2/index_27.csv).Count
(Import-Csv data/outputs_merged_td_csv_periodic_ext0520_v2/index_54.csv).Count
(Import-Csv data/outputs_merged_td_csv_periodic_ext0520_v2/index_78.csv).Count
```

Expected values are `78`, `27`, `54`, and `78`. Every subset must contain all
three `PA`, `PP0`, and `base_name` levels. Preprocessing also fails if the
case-specific structure features do not vary.

## 3. Choose the comparison recipes

The 19 named recipes and its intended comparison roles are listed below. All
models predict the four fixed-grid fields `ne`, `ni`, `Te`, and `phi`. “Neural
Operator” is an architecture-family label in this benchmark; it does not by
itself establish generalization to unseen resolutions or device geometries.

| Model ID | Family and input lane | Implementation and intended characteristic | Primary reference |
| --- | --- | --- | --- |
| `global_mlp` | Neural Network; table only | Maps the operating-condition vector directly to all flattened grid values. It is the simplest vector-to-field reference and has no explicit spatial inductive bias. | Hornik, Stinchcombe & White, [*Multilayer feedforward networks are universal approximators* (1989)](https://doi.org/10.1016/0893-6080%2889%2990020-8) |
| `global_resmlp` | Neural Network; table only | Adds LayerNorm residual MLP blocks to the same direct vector-to-field mapping. This is a repository-specific vector-regression derivative, not an image ResMLP reproduction. | Residual-connection origin: He et al., [*Deep Residual Learning for Image Recognition* (2016)](https://arxiv.org/abs/1512.03385) |
| `global_densemlp` | Neural Network; table only | Concatenates features from successive dense MLP blocks, then compresses them before full-field output. This is a repository-specific vector-regression derivative, not convolutional DenseNet. | Dense-connectivity origin: Huang et al., [*Densely Connected Convolutional Networks* (2017)](https://arxiv.org/abs/1608.06993) |
| `deeponet_pod` | Reduced-order Neural Operator; descriptor branch | Fits per-variable, train-only POD bases and predicts their coefficients from conditions plus the case structure descriptor. It separates spatial compression from coefficient regression. | Lu et al., [*A comprehensive and fair comparison of two neural operators (with practical extensions) based on FAIR data* (2022)](https://arxiv.org/abs/2111.05512) |
| `unet` | Neural Network; structure grid pack | Small 2D encoder-decoder with encoder-to-decoder skip connections. It provides a local, multiscale CNN baseline on the fixed grid. | Ronneberger, Fischer & Brox, [*U-Net: Convolutional Networks for Biomedical Image Segmentation* (2015)](https://arxiv.org/abs/1505.04597) |
| `unetpp` | Neural Network; structure grid pack | Depth-2 nested U-Net with dense skip pathways and no attention gates. It tests whether finer encoder-decoder feature fusion improves field reconstruction. | Zhou et al., [*UNet++: A Nested U-Net Architecture for Medical Image Segmentation* (2018)](https://arxiv.org/abs/1807.10165) |
| `unetpp_attn` | Neural Network; structure grid pack | Uses the same nested U-Net backbone with learned attention gates on skip information. It tests selective suppression of less relevant spatial features. | [UNet++](https://arxiv.org/abs/1807.10165); attention-gate origin: Oktay et al., [*Attention U-Net* (2018)](https://arxiv.org/abs/1804.03999) |
| `unet_operator_v2` | CNN/operator hybrid; structure grid pack | Repository production candidate with residual U-Net stages, anti-aliased downsampling, resolution-restoring upsampling, skip fusion, and condition FiLM at every scale. | [U-Net](https://arxiv.org/abs/1505.04597); FiLM: Perez et al., [*FiLM: Visual Reasoning with a General Conditioning Layer* (2018)](https://arxiv.org/abs/1709.07871) |
| `fno` | Neural Operator; structure grid pack | Applies learned 2D spectral convolutions to retained Fourier modes and combines them with pointwise paths. It is the main global spectral operator baseline. | Li et al., [*Fourier Neural Operator for Parametric Partial Differential Equations* (2021)](https://arxiv.org/abs/2010.08895) |
| `ffno` | Neural Operator; structure grid pack | Factorizes the spectral operation into axis-wise 1D Fourier mixing with local paths. It tests a more parameter-efficient spectral construction. | Tran et al., [*Factorized Fourier Neural Operators* (2023)](https://arxiv.org/abs/2111.13802) |
| `coord_mlp_fourier` | Coordinate Neural Network; coordinate structure pack | Decodes each position from the condition vector and case-specific point features after Fourier feature encoding. It targets continuous coordinate dependence without grid convolution. | Tancik et al., [*Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains* (2020)](https://arxiv.org/abs/2006.10739) |
| `coord_mlp_siren` | Coordinate Neural Network; coordinate structure pack | Uses sinusoidal layers and SIREN initialization to decode condition- and geometry-dependent point values. It targets smooth fields while retaining higher-frequency spatial detail. | Sitzmann et al., [*Implicit Neural Representations with Periodic Activation Functions* (2020)](https://arxiv.org/abs/2006.09661) |
| `coord_mlp_pod_residual` | Reduced-order/coordinate hybrid; coordinate structure pack | Predicts a train-only POD coarse field and adds a coordinate MLP residual using Fourier-encoded position and auxiliary geometry features. It tests global low-rank structure plus local correction. | [POD-DeepONet](https://arxiv.org/abs/2111.05512); [Fourier features](https://arxiv.org/abs/2006.10739) |
| `u_no` | Neural Operator; structure grid pack | Repository **U-NO-lite** combining low-mode Fourier global mixing, local convolutions, and residual paths. It is not a complete reproduction of the original multiresolution U-shaped operator. | Rahman, Ross & Azizzadenesheli, [*U-NO: U-shaped Neural Operators* (2022)](https://arxiv.org/abs/2204.11127) |
| `cno` | Neural Operator; structure grid pack | Repository **CNO-lite** built from local residual convolution blocks. It is a lightweight screening baseline, not the full continuous-discrete CNO construction. | Raonić et al., [*Convolutional Neural Operators for robust and accurate learning of PDEs* (2023)](https://arxiv.org/abs/2302.01178) |
| `cno_operator_unet` | CNO/operator hybrid; structure grid pack | Adds multiscale U-Net resolution changes, anti-aliased downsampling, skip fusion, and per-scale condition FiLM to the local CNO-style blocks. | [CNO](https://arxiv.org/abs/2302.01178); [U-Net](https://arxiv.org/abs/1505.04597); [FiLM](https://arxiv.org/abs/1709.07871) |
| `geom_deeponet_pod` | Geometry-aware reduced-order Neural Operator; descriptor branch | Uses the case-specific `struct_desc_v2` geometry descriptor to predict train-only, per-variable POD coefficients. It is the explicit geometry-aware POD-DeepONet lane. | Lu et al., [POD-DeepONet extension (2022)](https://arxiv.org/abs/2111.05512) |
| `geom_deeponet_siren` | Geometry-aware Neural Operator; hybrid pack + descriptor | A branch MLP processes conditions and the structure descriptor, while a SIREN trunk processes case-specific spatial features; their latent products generate each field. | [DeepONet](https://doi.org/10.1038/s42256-021-00302-5); [SIREN](https://arxiv.org/abs/2006.09661) |
| `deeponet_plasma` | Neural Operator; coordinate structure pack | Lightweight plasma-specific branch-trunk model. The branch uses conditions and field/sensor descriptors, while the trunk uses coordinates, Fourier features, and case-specific point features. | Lu et al., [*Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators* (2021)](https://doi.org/10.1038/s42256-021-00302-5) |

The references identify the architectural origin. `global_resmlp`,
`global_densemlp`, `unet_operator_v2`, `coord_mlp_pod_residual`, `u_no`, `cno`,
and `cno_operator_unet` contain benchmark-specific adaptations and must not be
presented as exact reproductions of the cited paper implementations.

Except for the deliberately table-only baselines, every generated config uses
case-specific `part_lite_v1` spatial features and/or a case-specific
`struct_desc_v2` vector. Strict input contracts reject a silent fallback to a
fixed geometry.

The 19 names cover 17 implementations. Attention is an option on U-Net++.
The two descriptor POD names in this study specify the same estimator,
recipe and seed. Retain both labels in the comparison and count them as
one method when interpreting independent evidence.

## 4. Generate and fit

Use an unused root. One protocol and its recipes live in
`configs/benchmarkrun_ext0520/gec.yaml`. These commands generate and run
19 names × 3 sizes × 3 seeds, with interpolation and extrapolation per run.

```powershell
$python = ".\.venv-torch\Scripts\python.exe"
$run = "runs/rebuild_20261221/production/gec_selection"
& $python scripts/generate_benchmarkrun_ext0520_configs.py --run-root $run
& $python scripts/run_benchmarkrun_ext0520.py --run-root $run --stop-on-failure
```

Both commands accept `--models`, `--sizes` and `--seeds`. The runner
checks completed records against their frozen source, configuration and
output. Preserve failures and use a new destination for a changed recipe.
For the separately budgeted three-method repeat, generate into its own
root with `--study spatial_v3`. Pass `--sizes 78 --models global_mlp
deeponet_pod fno` to the runner and summary.

## 5. Select and plot

```powershell
& $python scripts/summarize_gec_ccp_trustworthy.py --run-root $run
& $python scripts/plot_gec_ccp_all_best_publication_fields.py --selection-manifest "$run/validation_selected/best_by_model.csv" --out-root "$run/publication"
```

Read `summary/all_seeds.csv` and `summary/selected_by_size.csv`.
Each size, name and axis requires seeds 411, 412 and 413. The lowest
validation objective wins, with ties resolved by lower seed. The manifest
is for the largest requested size. Test quality and R² are reporting
metrics. Validation on one axis can overlap test cases on the other,
so select separately. Inspect actual seed offsets and check score
definitions, units and domains before comparisons.

## 6. Runtime estimate

Historical planning figures on the RTX 5060 Ti workstation with GPU0 used sequentially:

| Work | Expected wall time |
| --- | ---: |
| Data conversion + exact structure enrichment | under 10 seconds measured |
| Config generation | under 1 second measured |
| n=27 one-epoch POD end-to-end smoke | about 8 seconds measured |
| All 19 models, n=78, one seed, dual-axis | about 1.5–2 hours |
| All 19 models, n=78, three seeds | about 4–6 hours |
| All 19 models, n=27/54/78, one seed | about 3–5 hours |
| All 19 models, n=27/54/78, three seeds | about 9–15 hours |

A separate structure-holdout training pass adds roughly one single-lane run,
about 40–60% of the dual-axis time. Plotting and summary generation are small
compared with training.

## Interpretation limit

In the available 78 cases, `Td` and `base_name` are perfectly associated:
`Td=0.30 -> base2`, `Td=0.16 -> base3`, and `Td=0.03 -> base4`. The corrected
pipeline can learn with the true case structure and can report a real
structure-disjoint holdout, but that holdout simultaneously changes `Td`.
Independent causal claims about geometry require new crossed simulations in
which multiple structures are evaluated at the same operating conditions.
