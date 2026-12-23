# Chart contract: additive per-coil response operator v36

- Analytical question: Does an explicitly additive, shared per-coil response operator transfer the learnt common-height response to unseen differential coil heights?
- Primary comparison: COMSOL, Dimension-UNO, fixed local-field SDF v29, and additive-response SDF v36 on the anchor and two height-gradient levels.
- Evidence grain: 20 radial bins per case, three seeds, structure-group validation/test metrics, and two external response vectors relative to the anchor.
- Main chart: three faceted profile panels with compact coil layouts; one shared linear y-scale.
- Supporting chart: absolute relative-L2 error, response gain, and response-direction cosine. Error axes start at zero; ideal response metrics use a neutral reference at 1.
- Palette and non-colour encoding: COMSOL black solid; Dimension grey dashed; v29 pink dotted circles; v36 blue solid squares.
- Selection statement: external height cases are excluded from gradient updates, early stopping, checkpoint/seed selection, calibration, and post-processing. They were inspected during the v35-to-v36 architecture iteration, so this is a development validation rather than an untouched final test.
- Delivery: static Matplotlib SVG and PNG, inspected at the PNG delivery size and parsed as SVG.
- Caveat: no labelled training structure contains differential within-structure coil height, so the result tests inductive transfer rather than supervised interpolation of that joint mode.
