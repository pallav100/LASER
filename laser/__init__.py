"""What an experiment.py may use: declare Hugging Face links and names, tune stages, and add training
algorithms, rewards, extra metrics, data cleanup, small before/after steps, or override parts of a built-in algorithm. Model loading, dataset download, inference and evaluation are fixed."""
from . import paths  # noqa: F401
from .registry import METHODS, REWARDS, EVALUATORS, FORMATTERS, METRICS, register_method, register_reward, register_formatter, register_metric, register_evaluator
from .spec import DatasetSpec, Stage, EvalSpec, Experiment, EvalResult

__all__ = ["DatasetSpec", "Stage", "EvalSpec", "Experiment", "EvalResult",
           "register_method", "register_reward", "register_formatter", "register_metric", "register_evaluator"]
