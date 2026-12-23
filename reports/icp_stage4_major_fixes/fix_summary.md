# ICP Stage4 major review fixes

Date: 2026-07-14 (Asia/Tokyo)

## Outcome

- Prepared `data/outputs_icp_stage4_enriched_360_csv_npz_core4_part_lite_v2`.
- Generated strict smoke/full configs under
  `configs/experimental/icp_stage4/generated_major_fixes_part_lite_v2_e80`.
- Full preflight resolves to 288/36/36 cases and 48/6/6 structure groups,
  with zero case, structure-group, and `(pp, pp0)` tuple overlap.
- Re-ran corrected one-epoch FFNO and POD-DeepONet smoke jobs. Both passed.
- Smoke is deliberately non-selectable because its test partition has only two
  structure groups; the full 60-group dataset is the scientific evaluation route.

## Fixed contracts

- Required `base_case_id` structure holdout; removed the 358/1/1 result from
  selectable evidence through fail-closed protocol reliability checks.
- Selection and tuning use validation history only. Test metrics are final
  reporting-only, including multi-seed UNO recipe ranking.
- Fitted target, coordinate-feature, and distance-transform scalers on the
  selected training split; inference selects the checkpoint's matching split lane.
- Recorded source commit and dirty-state hashes in the run manifest.
- Stored per-case descriptors and case IDs; validated exact dataset/pack order.
- Enforced fixed six-part slots with inactive zero masks and excluded inactive
  slots from descriptor and nearest/second-part distance calculations.
- Applied fitted quantile bounds symmetrically before inverse log transforms to
  avoid first-epoch overflow; reduced high-magnitude density statistics in float64.
- Hardened coil layout conversion against duplicate/out-of-range/non-integer
  indices, invalid active flags, empty rasters, and `active_count != nncoil`.
- Made physical `r/z` coordinates and case feature packs strict fail-fast inputs.

## Verification

- Dataset preparation: 360/360 packs, 60 groups, active coil counts 2--6 each
  occur in 72 cases; preparation wall time 22.1 s.
- Full field audit: all four targets have finite rate 1.0 across 360 cases.
- Corrected smoke: FFNO 25.9 s, POD-DeepONet 26.1 s, combined wall time 54.3 s.
- Unit tests: 603 passed, 116 deselected.
- Integration tests: 21 passed, 28 deselected.
- Additional train/model tests after the final patch: 174 passed, 13 deselected.
- `git diff --check`: passed.

## Retraining time estimate

Estimates are for the local RTX 5060 Ti 16 GB, sequential execution, and include
the evaluation performed by each benchmark run.

| Scope | Estimated wall time |
|---|---:|
| Dataset preparation | 22.1 s actual |
| FFNO + POD one-epoch smoke | 54.3 s actual |
| POD-DeepONet, 80 epochs, one seed | 0.5--0.7 h |
| FFNO, 80 epochs, one seed | 1.8--2.5 h |
| Selected UNO, 70 epochs, one seed | 1.7--2.2 h |
| Selected UNO, three seeds | 5--6.5 h |
| Selected UNO + FFNO, three seeds each | 10.5--14 h |
| Four UNO recipes, three seeds each | 20--26 h |

Summary CSV generation is sub-minute after predictions exist. The estimates are
derived from prior local runs (UNO 7,100--8,933 s at 70 epochs; FFNO 5,485 s at
60 epochs and 8,507 s at 80 epochs) adjusted for the corrected 288/36/36 split.

## Remaining evaluation limitations

- With seed 7, the six full-test structures cover `nncoil={2,5,6}` but not 3 or
  4. Report metrics by `nncoil` and add a stratified/grouped repeat before making
  a coil-count-wide claim.
- Standard parametric inference cannot yet switch fixed slots active/inactive;
  use dataset/reference-case structure packs for 2--5 coil inference until that
  provider contract is extended.
- The source manifest hashes code state, but not the complete dataset contents.
  The converter should also gain explicit extent validation before future raw
  MPHTXT regeneration.
- No corrected full training was launched in this change. The smoke metrics are
  integration evidence only, not replacement scientific results.
