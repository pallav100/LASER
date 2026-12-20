"""The evaluation interface. laser runs the model, the experiment supplies the scoring.

Per evaluation (base model, then each stage) laser generates one response per eval record, saves them, then calls:
  evaluator  fn(records, responses, **EvalSpec.params[, ctx]) -> EvalResult | {metric: value}    EvalSpec.evaluator: a registered name or a function
  metrics    fn(records, responses[, ctx]) -> {metric: value}                                     EvalSpec.metrics and Stage.metrics: extra numbers
             built in, measured in every evaluation: token_usage (avg_tokens, truncation_rate, tokens_<benchmark>, compression_ratio)
  reward     fn(record, response, **params) -> float                                               the experiment's own (laser/rewards); scored by the built-in `reward_mean` evaluator
What each one is given:
  records    [{"prompt", "response"?, "meta"}]: the eval rows after the DatasetSpec formatter; meta["benchmark"] names the benchmark when there are several
  responses  [str], one per record, in order
  ctx        {"label": "base" | stage, "n_tokens": [int], "max_new_tokens": [int, the cap of each record's benchmark], "summary": {label: metrics of earlier evaluations}}
laser then writes benchmarks/<label>/metrics.json (metrics, details, per_record_pass for the paired McNemar test in `compare`) and
benchmark_summary.json, saves them to the experiment's Hugging Face repo, and the UI shows them. In a notebook this is the eval:<label> phase.
Experiment-specific evaluators, rewards and metrics live in experiments/<name>/eval/ and register with @register_evaluator / _reward / _metric.
"""
from . import reward_mean, token_usage  # noqa: F401
