"""Public API for learning, querying and evaluating physical fields."""

from .advisory import advise, briefing
from .data import task_cases, write_npz
from .design import confirm, search, training_usage
from .geometry import encode_geometry
from .inference import Predictor, features, plot, run_prediction, score
from .measurement import measure
from .observables import observe_tensor
from .physics import evaluate_physics
from .signals import encode_signals, realize_signals
from .table import check_training_override, read_task
from .training import audit, fit, fit_files

__all__ = [
    "read_task",
    "task_cases",
    "write_npz",
    "check_training_override",
    "audit",
    "measure",
    "observe_tensor",
    "fit",
    "fit_files",
    "features",
    "plot",
    "search",
    "confirm",
    "training_usage",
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
