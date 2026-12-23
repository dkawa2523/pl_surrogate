# isolated v41-CVJ-U validation

Decision: **stop**. External response gain must be >= 0.60 for both cases and the three-seed median must be >= 0.55.

- Mild gain: 0.4180 (v38 0.4296); L2 1.8780% (v38 1.8741%).
- Strong gain: 0.4193 (v38 0.4280); L2 3.3592% (v38 3.3202%).
- Direction cosine: 0.9907 / 0.9940.
- Anchor L2: 1.1856% (v38 1.1856%); exact numerical anchor preservation = True.

External individual-height COMSOL was used only after training and checkpoint selection. It remains a development stress test, not a pristine final test set.
