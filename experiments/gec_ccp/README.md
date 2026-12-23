# GEC-CCP saved-model experiments

The current CPU experiments use the saved FNO or FFNO interpolation checkpoint,
its training-fitted transforms and the case's structure NPZ. They require the
GEC case index, the declared physical r,z grid in metres and an installed Torch
environment with Optuna. The CMA-ES sampler also requires `cmaes`.

## Small FFNO profile inversion

From the repository root, train the 27-case example and provide a held-out
case plus a fresh output directory. Skip the first command when reusing the
same current-format model.

```powershell
$python = ".\.venv-torch\Scripts\python.exe"
$run = "runs/examples/gec/structure"
$out = "runs/examples/gec/pap"
& $python -m plasma_surrogate fit --config configs/foundation/benchmark_gec_structure.yaml
& $python scripts/run_gec_ccp_ffno_pap_inverse_example.py --run-root $run --out-root $out --case-id case_td030_pa050_pp0_3_gamma_007__steady --trials 20 --optimizer tpe --include-gamma --cpu-threads 1
& $python scripts/plot_gec_ccp_pap_problem_setup.py --run-dir $out --no-conference-copy
```

The pseudo-PAP observation samples the original COMSOL electron density at
19 radii from 0 to 90 mm and z = 12.7 mm. `pap_observation.csv` fixes the noisy
profile shared by all trials. `trials.csv` records PP0, PA, gamma and physical
profile relative L2 error. Compare the initial, truth-input and best losses
in `summary.json`. An improved fit to the noisy observations does not prove
recovery of the true parameters. The four-epoch model is a functional check.

For replay, `scripts/animate_gec_ccp_pap_field_loss_trials.py --run <output> --out <new-directory>`
shows physical fields with the recorded loss history. The PCA animation in
`scripts/animate_gec_ccp_pap_inverse_trials.py --run <output>` requires
`--include-gamma` during the search. Both check the recorded weights before
predicting the trial inputs again.

## Other current experiments

The 78-case recipes default to the fixed runs under
`runs/rebuild_20261221/production/gec_selection/seed_<seed>/n78/<model>`.
Interpolation training uses the configured seed plus one. Supply the relevant
run as `--run-root` and use a new `--out-root` to preserve previous measurements.

- `scripts/run_gec_ccp_ne_profile_assimilation.py` estimates surrogate uncertainty
  on validation cases and adds a covariance-weighted linear residual and
  setpoint priors. The fixed PP0 and PA search ranges must contain the chosen
  held-out setpoints.
- `scripts/run_gec_ccp_sensor_input_optimization.py` and its multi-sensor driver
  compare TPE, CMA-ES and uniform random search on fixed physical observations.
- The two `scripts/run_gec_ccp_wafer_bohm_optimization*.py` runs use the same
  first positive-z plasma layers and annular area weights. Their objective
  functions differ. The first minimizes the maximum relative deviation for
  one structure. The second compares the smoothed area RMS across three
  structures while retaining each baseline's minimum mean flux.

## Historical reports

One-off GEC-CCP plotting and analysis utilities live here so that mainline
scripts stay limited to reusable entry points.

Archived utilities may require the data, settings and source version used
when the reports were created. Preserve their existing outputs under
`reports/` and `runs/`.
