# Existing COMSOL teachers for surrogate-foundation preparation

This is a new, reference-only view of the existing 600-case v43 COMSOL dataset.
No solver was run, no teacher was synthesized, and no source index or NPZ was
modified. The original dataset remains intact.

| File | Purpose |
| --- | --- |
| `index_all_600.csv` | All 600 source cases, with cohort and off-state annotations. |
| `index_clean_550.csv` | 400 train / 75 validation / 75 test cases with distinct coil geometry across splits. |
| `split_membership_clean_550.json` | Fixed case assignments; preserve these when preparing train-fitted transforms. |
| `index_repeated_anchors_50.csv` | Repeated-geometry validation/test anchors, with their matching training layout. These are controls, not unknown shapes. |
| `repeated_geometry_controls.json` | Explicit geometry matches behind the control partition. |
| `off_state_cases.json` | The two previously identified off-state candidates, retained in the training cohort. |
| `cohort_manifest.json` | Source and output identities, units, comparison tolerance, counts and limits. |

The clean cohort contains 80 training, 15 validation and 15 test layouts.
Identity is checked from physical coil positions and sizes, not layout names.
Active coils are sorted radially and compared as `(r_center, z_center, width,
height)` in cm. The absolute tolerance is `1e-7 cm`, matching the existing
COMSOL exported-corner QA tolerance. The closest cross-split maximum-component
differences are 0.50346 cm (train/validation), 2.39487 cm (train/test), and
0.94436 cm (validation/test). All exceed that tolerance.

Set a reader's dataset root to this directory and choose the required index.
Field and structure references are absolute paths to the original payloads.
Set `dataset.geometry_root` to the absolute original geometry directory named
in `cohort_manifest.json`. Use the saved fixed membership through the existing
split interface; do not create new random assignments from layout IDs.

Thirty scalar coil columns are included as a complete alternate input:
six slots, each with active flag, r/z center, width and height. Inactive slots
are explicitly zero. The legacy five scalar geometry parameters are a
projection and cannot distinguish every irregular coil arrangement. All new
geometry values come from the same raw coil table used by COMSOL, never from
the target plasma fields.

Coordinates use cm, as stated in the original COMSOL CSV headers. The primary
teachers are ne, ni, Te and phi; their original units and the COMSOL electron
temperature convention must be carried into the chosen public configuration.
The process values pp/pp0 are copied unchanged; this view does not guess their
parameter-unit expressions. Source-specific EM teachers are not inference
inputs by default.

Both off-state candidates remain in the 400-case training set. The flag
records the existing ignition audit and is not a newly fitted classifier.
This preparation does not establish new surrogate accuracy. The held-out
data were previously inspected, so they are not a new blind test, and they
do not demonstrate varying-material or history-model performance.
