# Validation report

## Overall assessment: Ready to use as a training/evaluation plan, with explicit execution caveats

This validation covers lineage, configuration identity, saved metrics, split counts, dataset scope, and report packaging. It does not validate any new trained model because no training, inference, optimization, or COMSOL run was executed.

## Verified checks

- The top-level adopted-materials entry identifies UNO training seed 1237 as the conference learning checkpoint.
- Both frozen checkpoint metadata files identify `model_type=u_no` and `uno_impl_version=uno_lite_v1`.
- The conference UNO protocol split is 287 train / 36 validation / 36 test over 359 ignited cases.
- Scalar condition dimensions are 7 for Dimension and 2 for SDF; spatial channels are documented separately.
- Recomputed four-field mean RMSE from the adopted source CSV matches the report values:
  - Dimension-UNO: 5.558508%
  - SDF-UNO: 4.650005%
- The combined dataset summary matches 957 ignited cases and 685 / 136 / 136 splits.
- The v43 ignition audit identifies two separate off-state candidates.
- All report CSV files parse successfully and `artifact.json` is valid JSON.
- The portable report passed canonical artifact validation and exact structural packaging.

## Material interpretation fixes

1. v38 is a late development stress baseline, not the conference-adopted baseline.
2. U-Net v4 is the design/provenance basis; the conference checkpoint itself is UNO-lite.
3. Gradient and multiscale terms were not active training-loss terms in the adopted UNO run.
4. The adopted optimization used eight times more global trials for SDF and remained surrogate-only.
5. SDF representability, empirical support, and COMSOL-validated accuracy are separate claims.

## Remaining caveats

- The next model suite and numerical gates are pre-registered proposals, not achieved results.
- `Br_mag` and `Bz_mag` are v43-only supervised fields and cannot be silently used as 957-case targets.
- DIM-X is necessary to distinguish SDF effects from the legacy Dimension model's missing per-coil variables, but it must remain an audit until trained under the same protocol.
- The HTML package received structural-only QA because no compatible installed Chromium executable was available. The canonical payload, runtime roots, and semantic fallback passed; browser interaction and rendered chart geometry were not verified on this host.

## Reproducible artifacts

- `artifact.json`
- `report.html`
- `MODEL_FEATURE_REGISTRY.csv`
- `SOURCE_CONFLICT_AUDIT.csv`
- `CONFERENCE_MODEL_METRICS.csv`
- `PLANNED_MODEL_SUITE.csv`
- `EVALUATION_GATES.csv`
- `DATASET_SPLITS.csv`

