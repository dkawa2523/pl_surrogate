# COMSOL execution status: resolved

The earlier COMSOL 6.4 license expiration was resolved on 2026-08-26
(Asia/Tokyo). All three v32 variants completed successfully:

- original equal-size/equal-height coils;
- left-to-right size gradient: 0.60 / 1.00 / 1.40 cm;
- size gradient plus axial offsets: -0.5 / 0 / +0.5 cm.

The pre-declared size-only gate was evaluated from the COMSOL Bohm-flux
profile. Its relative change from the anchor was 0.377%, below the 2.0%
threshold, so the combined size-height case was run. After constraining its
effective heights to the central 50% of the training-structure distribution,
its COMSOL response was 6.209% relative to the anchor.

Authoritative records:

- COMSOL run manifest: `artifacts/comsol_validation/uno_gradient_geometry_v32/run_manifest.json`
- evaluation summary: `evaluation_summary.json`
- final figure: `00_bohm_flux_gradient_geometry_comsol_comparison.svg`
