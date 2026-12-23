# ICP causal electromagnetic surrogate v1

## Purpose

This experiment changes the learned relationship from a flat
`coil structure + process -> plasma fields` map to the explicit causal chain

`coil structure + process -> electromagnetic driver -> plasma response`.

The first driver is the complex azimuthal magnetic vector potential
`Aphi_real, Aphi_imag`. The optional second driver is the time-averaged electron
absorption power density `P_abs`. The response fields remain `ne, ni, Te, phi`.

This is deliberately one U-Net with two heads, not a collection of correction
terms. The response head receives the predicted driver fields, so they are not
auxiliary labels that can be ignored.

## Data contract

- Preserve `mf.Aphi` as real and imaginary channels. Do not convert it to magnitude.
- Keep every target in physical linear units, followed by a training-split z-score.
- Use the order-independent `icp_coil_source_v1` structure profile:
  `x, y, mask_plasma, distance_signed, distance_any, mask_coil`.
- Coil geometry is supplied by the spatial `mask_coil`; coil indices and per-part
  SDF channels are not model inputs.
- `P_abs` is derived from the existing electric-field and electron-current
  phasors as `-0.5*real(Jel dot conj(E))` in W/m3. Signed local values are
  retained; the volume-integrated absorbed power is the physical consistency check.

Convert the currently available Aphi data with:

```powershell
python scripts/convert_outputs_icp_stage4_enriched_to_multifield_structure_npz.py `
  --src-root data/outputs_icp_stage4_enriched_360 `
  --dst-root data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_v1 `
  --target-profile causal_em_v1 --overwrite
```

Generate the Aphi + derived P_abs dataset with:

```powershell
python scripts/convert_outputs_icp_stage4_enriched_to_multifield_structure_npz.py `
  --src-root data/outputs_icp_stage4_enriched_360 `
  --dst-root data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1 `
  --target-profile causal_em_v1 --derive-pabs-from-phasors --overwrite
```

## Generated configurations

Run `python experiments/icp_stage4/scripts/generate_icp_stage4_causal_em_v1.py`.
It creates these local experiment configurations:

- `benchmark_icp_stage4_causal_em_v1_aphi_unet.yaml`
- `benchmark_icp_stage4_causal_em_v1_aphi_unet_smoke.yaml`
- `benchmark_icp_stage4_causal_em_v1_aphi_pabs_unet.yaml`
- `benchmark_icp_stage4_causal_em_v1_aphi_pabs_unet_smoke.yaml`

Both configurations are executable with the current source data.

## Training objective and evaluation

The full run uses 70 epochs, learning rate `3e-4`, a two-level U-Net and a
sample-mean Huber loss. `ne, ni, Te, phi` each have weight 1.0. The complete EM
driver group has weight 0.2 so the physical response remains the primary task.
No gradient penalty, multiscale penalty, clipping, or log transform is used in
this first causal baseline.

Select checkpoints on validation loss, but accept the recipe only when the
structure-holdout report shows all of the following against the current U-Net:

- lower median and p90 gradient relative L2 for `ne, ni, Te, phi`;
- lower median physical relative L2 without sacrificing the worst cases;
- visibly continuous fields without coil-mask or SDF seam transfer;
- useful Aphi real/imag field accuracy and phase, not only magnitude accuracy;
- improvement across at least three seeds before attributing the gain to the
  causal representation.

For the P_abs extension, additionally report signed local error, integrated
absorbed-power error, and whether it improves Te and density holdout errors. If
it does not, retain the simpler Aphi-only model.
