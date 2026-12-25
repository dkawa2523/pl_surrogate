"""Public API for fixed-grid surrogates."""

from .advisory import advise, briefing
from .design import confirm, search
from .geometry import encode_geometry
from .inference import Predictor, features, plot, run_prediction, score
from .measurement import measure
from .physics import evaluate_physics
from .signals import encode_signals, realize_signals
from .table import read_task
from .training import audit, fit, fit_files

__all__ = [
    "read_task",
    "audit",
    "measure",
    "fit",
    "fit_files",
    "features",
    "plot",
    "search",
    "confirm",
    "advise",
    "briefing",
    "Predictor",
    "run_prediction",
    "score",
    "evaluate_physics",
    "encode_geometry",
    "encode_signals",
    "realize_signals",
]
