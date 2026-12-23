# ICP Stage4 workflows

The maintained workflow is intentionally small. See [README_ICP.md](../../README_ICP.md) for the physics and experiment contract, the [dimension/SDF learning and Bohm-optimization model case](../../docs/icp_axisymmetric_dimension_sdf_bohm_model_case.md) for the U-Net baseline, and the [ICP SDF operator training specification](../../docs/icp_sdf_operator_training_for_structure_optimization.md) for the reproducible UNO/CNO/FFNO/FNO structure-optimization workflow.

## Maintained entry points

- `generate_icp_stage4_response_inventory_v1.py`: base response-inventory U-Net configuration.
- `generate_regular_layout_representation_v1.py`: matched union-SDF and dimension U-Net configurations.
- `optimize_bohm_flux_sdf_hierarchical_layout_v1.py`: hierarchical unequal-layout SDF optimization.
- `optimize_bohm_flux_hybrid_cmaes_lbfgs_v1.py`: dimension baseline and matched optimizer utilities.
- `plot_best_bohm_profile_high_resolution.py` restores both selected candidates and checks their wafer profiles.
- `summarize_bohm_representation_validation.py`: optimization and held-out ICP error comparison.
- `bohm_flux_core.py`: shared physical Bohm-flux and radial-uniformity metric.
- `run_icp_axisymmetric_operator_case_v1.py`: staged GPU-gated screening,
  three-seed final training, evaluation, and CMA-ES/L-BFGS optimization for
  dimension and union-SDF UNO/CNO/FFNO/FNO models.
- `collect_operator_case_spatial_plots.py`: CPU-only collection of
  truth/prediction/absolute-error plots from validation-selected checkpoints.

The separate [Core4 comparison](../../configs/experimental/icp_stage4/README.md) has its own generation, training, summary and layout search commands. Other standalone plans in `scripts/` are historical experiment or publication helpers. They are retained only when an existing run or report needs them for provenance. New workflows must not import optimization logic from a historical script; shared logic belongs in `bohm_flux_core.py` or the product package.

## Validation order

1. Run configuration-generation unit tests.
2. Run training smoke configuration.
3. Inspect truth/prediction/error spatial plots.
4. Run optimization smoke mode.
5. Run the full optimizer and export ICP validation candidates.

Historical run directories are immutable evidence. Write new results to a new versioned directory.
