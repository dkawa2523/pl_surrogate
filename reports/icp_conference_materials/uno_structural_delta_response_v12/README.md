# Anchor-bias-free structural response evaluation

This standalone postprocessing compares left and right middle-coil shifts using delta responses relative to the equal-spacing anchor. Absolute anchor accuracy is not part of the score. A response skill of 0% is the Dimension-UNO no-response reference; positive values improve on it and negative values do not.

The evaluation separates structural representation, non-zero responsiveness, and COMSOL response accuracy. No training data or checkpoint was changed.
