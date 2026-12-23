# Chart contract: response-preserving SDF operator v35

- Analytical question: Does a geometry-general SDF operator improve the Bohm-flux response to unseen per-coil height gradients without using those COMSOL cases for training or model selection?
- Primary takeaway to test, not assume: Compared with fixed v29, v35 should preserve the COMSOL response direction while moving the predicted/COMSOL response magnitude ratio toward 1 and reducing absolute profile error.
- Cases: equal-height anchor; height offsets -0.25 / 0 / +0.25 cm; height offsets -0.50 / 0 / +0.50 cm. Coil sizes and operating conditions are fixed across the three external cases.
- Evidence grain: 20 wafer-radius bins for each of three cases; three training seeds; structure-group holdout metrics; two non-anchor external response comparisons.
- Main chart family: faceted highlighted multi-series line chart with a compact coil-layout panel above each profile. All profile panels use one shared linear y-scale.
- Supporting chart family: grouped bar/dot comparison for absolute relative-L2 error and response gain; ideal response gain is shown as a neutral reference at 1.
- Models: COMSOL, Dimension-UNO, fixed local-field SDF v29, response-preserving SDF v35.
- Selection firewall: the external height-gradient COMSOL profiles are not used for training, early stopping, checkpoint selection, calibration, or post-processing.
- Palette: neutral black for COMSOL, grey dashed for Dimension-UNO, pink dotted for v29, blue solid for v35. Line style and marker shape duplicate color distinctions.
- Delivery: reproducible standalone SVG and PNG in this directory. The PNG is the chat-visible QA surface; the SVG is the publication/editing surface.
- Required caveat: all labelled training structures use a common height within each structure, so per-coil differential height remains an unseen joint geometry mode.
