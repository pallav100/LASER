from ..registry import REWARDS, register_evaluator
from ..spec import EvalResult


@register_evaluator("reward_mean")
def reward_mean(records, responses, reward, reward_params=None, pass_threshold=1.0):
    """Mean of the experiment's reward (a registered name or a function) over the eval set, and the share scoring >= pass_threshold (accuracy for 0/1 rewards)."""
    fn = REWARDS.get(reward)
    scores = [float(fn(r, resp, **(reward_params or {}))) for r, resp in zip(records, responses)]
    passed = [s >= pass_threshold for s in scores]
    metrics = {"reward_mean": sum(scores) / len(scores), "accuracy": sum(passed) / len(passed)}
    for b in sorted({(r.get("meta") or {}).get("benchmark") for r in records} - {None}):     # eval data given as a list of benchmarks
        sel = [p for r, p in zip(records, passed) if (r.get("meta") or {}).get("benchmark") == b]
        metrics[f"acc_{b}"] = sum(sel) / len(sel)
    return EvalResult(metrics=metrics, details={"scores": scores}, per_record_pass=passed)
