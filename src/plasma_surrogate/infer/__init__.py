"""Predict physical fields with fitted inputs from a saved run."""

from plasma_surrogate.infer.cases import InferenceCase
from plasma_surrogate.infer.engine import InferenceResult, Predictor

__all__ = ["Predictor", "InferenceCase", "InferenceResult"]
