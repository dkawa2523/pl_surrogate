# POD spatial-tuning inputs

These three current-format inputs are the frozen scientific bases consumed by
`scripts/run_gec_ccp_pod_spatial_tuning.py`. Their source configurations remain
unchanged under `runs/gec_ccp_spatial_v3/configs/seed_{411,412,413}/n78/`.
Each input records its original path and SHA-256 under `metadata`.

The original target transforms, split policy, optimizer, loss, selection and
POD controls are retained. Coordinates explicitly select the original r/z
arrays. Spatial channel scaler types are declared from the saved interpolation
and extrapolation scaler artifacts; those two lanes agree on the types.
The absence of the final hidden activation in that experiment is expressed as
`branch.activate_last_hidden: false`, a numerical topology choice.

The current tuning script writes to `runs/gec_ccp_pod_spatial_tuning_current`
by default. Completed original configurations and learned assets are preserved.
