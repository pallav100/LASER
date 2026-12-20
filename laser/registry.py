"""Plugin registries. Every pluggable piece (methods, rewards, evaluators, formatters) is a named function in one. Built-ins register on import;
an experiment folder adds more with the same decorators.

    from laser import register_reward

    @register_reward("my_reward")
    def my_reward(record, response, **params) -> float: ...
"""
from __future__ import annotations

from typing import Any, Callable


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, Callable] = {}
        self.meta: dict[str, dict[str, Any]] = {}

    def register(self, name: str, **meta):
        def deco(fn):
            self._items[name] = fn
            self.meta[name] = meta
            return fn
        return deco

    def get(self, name_or_fn):
        if callable(name_or_fn):
            return name_or_fn
        if name_or_fn not in self._items:
            raise KeyError(f"unknown {self.kind} '{name_or_fn}'. Available: {sorted(self._items)}")
        return self._items[name_or_fn]

    def names(self) -> list[str]:
        return sorted(self._items)


# EVALUATORS and METRICS meta `docs`: {metric name, or "prefix_*": one-line definition}, shown next to results in the UI
METHODS = Registry("method")          # fn(ctx: StageContext) -> dict ; meta: defaults, smoke, needs, description
REWARDS = Registry("reward")          # fn(record, response, **params) -> float
EVALUATORS = Registry("evaluator")    # fn(records, responses, **params) -> EvalResult | dict
METRICS = Registry("metric")          # fn(records, responses[, ctx]) -> dict[str, float]   (extra evaluation metrics; ctx: see runner._metric)
FORMATTERS = Registry("formatter")    # fn(raw_row) -> record dict | None

register_method = METHODS.register
register_reward = REWARDS.register
register_evaluator = EVALUATORS.register
register_formatter = FORMATTERS.register
register_metric = METRICS.register
