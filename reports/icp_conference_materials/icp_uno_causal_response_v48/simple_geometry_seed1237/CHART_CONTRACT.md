# Simple-geometry validation chart contract

- Question: On fixed COMSOL validation cases, do Formal Dimension, Formal SDF, and E1 reproduce the Bohm-flux response caused by one visually simple coil intervention at a time?
- Scope: seed 1237; the fixed `case_g023_op03` operating point; no retraining and no use of these COMSOL validation labels for checkpoint selection.
- Cases: anchor, middle-coil radial shift -2.5 cm, middle-coil radial shift +2.5 cm, left-to-right size gradient 0.60/1.00/1.40 cm, and height-only gradient -0.25/0/+0.25 cm.
- Primary figure: static Matplotlib small multiples. Each intervention column contains the actual coil layout, COMSOL/model Bohm-flux profiles, and zero-based grouped bars of profile relative-L2 error.
- Response figure: physical Bohm-flux change from the common anchor, preserving sign and radial position; Dimension is expected to be exactly flat when its seven scalar inputs are unchanged.
- Spatial figure: COMSOL ion-density truth, E1 ion-density prediction, and absolute error for one intervention from each factor (right shift, size gradient, mild height gradient), with a common truth/prediction scale per case.
- Data sufficiency: 5 fixed geometries, 20 equal-area radial bins per geometry, 4 compared series (COMSOL plus three models), and full 440x600 physical fields for spatial QA.
- Metric: profile relative L2 = `100 * ||prediction - COMSOL||_2 / ||COMSOL||_2`; lower is better. Response is `prediction(case) - prediction(anchor)` in physical Bohm-flux units.
- Palette: hard two-root cap plus neutrals. COMSOL is black, Formal Dimension grey dashed, Formal SDF blue dash-dot, and E1 orange solid with markers. Line styles and markers retain distinction in grayscale.
- Outputs: PNG and SVG under this directory; CSV/NPZ evidence and a validation report are retained alongside them.
- Final QA: inspect exported PNGs at chat/laptop scale, parse SVGs, independently recompute the headline profile errors, and verify geometry/COMSOL provenance and identical operating conditions.
