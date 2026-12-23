# ICP_stage4 Multi-Field Structure Dataset

This dataset is organized for the unified ICP coil-design problem setting:

```text
process scalar conditions + coil structure feature maps
  -> 2D fields: ne, ni, Te, phi, Aphi_real, Aphi_imag, P_abs
```

## Inputs

- Scalar process conditions available in this source dataset: `pp, pp0`
- Geometry source columns: `llcoil, rrc, nncoil, rrce, zzc`
- Geometry source columns are used to generate structure features only. They
  are not scalar model inputs.

Future datasets can add process columns such as coil power, bias power,
pressure, gas flow rate, gas composition, RF frequency, substrate temperature,
and wall temperature when those quantities are present in the source manifest or
new COMSOL runs.

## Structure Features

Each `structure_features/*.npz` contains:

- `mask_plasma`, `mask_coil`, `valid_field_mask`, `outside_mask`
- `part_mask_stack`
- `sdf_coil_01` ... `sdf_coil_06`
- `r_coords`, `z_coords`

This supports both fixed-slot SDF features and order-invariant part summary
features such as `part_lite_v1`.

## Targets

Each `fields/*.npz` contains the configured targets and matching
`valid_<target>` masks: `ne, ni, Te, phi, Aphi_real, Aphi_imag, P_abs`.

Complex COMSOL phasor values are converted with
`complex_field_mode=magnitude`.
`preserve_target_values=True` records whether
numeric target floors are disabled. Declared complex conversion, float32
storage and fill values outside each target's valid mask still apply.

## Files

- `index.csv`: all 30 cases
- `index_smoke.csv`: 18 smoke cases
- `conversion_summary.json`: conversion and target stats
- `dataset_spec.json`: problem-level input/output schema
