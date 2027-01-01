"""Public API for learning, querying and evaluating physical fields."""

from typing import TYPE_CHECKING

from .advisory import advise, briefing
from .data import write_npz
from .design import can_rank_designs, confirm, training_usage
from .geometry import encode_geometry
from .measurement import measure, plot, score
from .observables import observe_tensor
from .physics import evaluate_physics
from .results import features, fit_files
from .signals import encode_signals, realize_signals
from .table import check_training_override, initialization_files, read_task, task_cases

if TYPE_CHECKING:
    from .exploration import search
    from .inference import Predictor, run_prediction
    from .training import audit, fit
    from .validation import cross_validate


def __getattr__(name):
    """Reading a saved field should not load the predictor or fitting code."""
    if name in ("audit", "fit"):
        from . import training

        return getattr(training, name)
    if name == "cross_validate":
        from .validation import cross_validate

        return cross_validate
    if name in ("Predictor", "run_prediction"):
        from . import inference

        return getattr(inference, name)
    if name == "search":
        from .exploration import search

        return search
    raise AttributeError(name)


__all__ = [
    "read_task",
    "task_cases",
    "write_npz",
    "check_training_override",
    "audit",
    "cross_validate",
    "measure",
    "observe_tensor",
    "fit",
    "fit_files",
    "initialization_files",
    "features",
    "plot",
    "search",
    "can_rank_designs",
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
