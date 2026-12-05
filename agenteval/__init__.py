"""agenteval: reliability-focused evaluation for tool-using agents, offline and online."""
from .evaluators import Evaluator, Score, build_evaluator, evaluate_trace, register
from .runner import Experiment, TrialResult, load_experiment, run_episode, run_experiment
from .task import Dataset, Task, load_dataset
from .trace import Span, Trace

__version__ = "0.1.0"

__all__ = [
    "Dataset", "Evaluator", "Experiment", "Score", "Span", "Task", "Trace", "TrialResult",
    "build_evaluator", "evaluate_trace", "load_dataset", "load_experiment", "register",
    "run_episode", "run_experiment",
]
