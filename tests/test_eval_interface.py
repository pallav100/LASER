"""The evaluation interface: an experiment's evaluator and metric get the records, the responses and ctx, and their numbers
reach metrics.json and the summary (no model: generation is replaced by fixed responses).

    python tests/test_eval_interface.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("LASER_HOME", str(ROOT))
sys.path.insert(0, str(ROOT))

from laser import DatasetSpec, EvalSpec, Experiment, register_evaluator, runner

seen = {}


@register_evaluator("test_exact")
def exact(records, responses, ctx, answer_key="answer"):
    seen["evaluator"] = ctx
    ok = [r["meta"][answer_key] == resp for r, resp in zip(records, responses)]
    return {"accuracy": sum(ok) / len(ok)}


def tokens(records, responses, ctx):
    seen["metric"] = ctx
    return {"avg_tokens": sum(ctx["n_tokens"]) / len(responses)}


records = [{"prompt": f"q{i}", "meta": {"answer": "yes" if i % 2 else "no"}} for i in range(4)]
runner.generate = lambda model, prompts, *a, **k: (["yes"] * len(prompts), [3] * len(prompts))
exp = Experiment(name="t", base_model="test/tiny", stages=[], eval=EvalSpec(DatasetSpec("test/x", "x.jsonl"), "test_exact",
                 dict(answer_key="answer"), max_new_tokens=8, metrics=[tokens]))
run_dir, summary = Path(tempfile.mkdtemp()), {}
runner._evaluate(exp, "base", "model", run_dir, records, summary)

for who in ("evaluator", "metric"):
    assert set(seen[who]) == {"label", "n_tokens", "max_new_tokens", "summary"} and seen[who]["label"] == "base", seen[who]
    assert seen[who]["n_tokens"] == [3] * 4 and seen[who]["max_new_tokens"] == [8] * 4
saved = json.loads((run_dir / "benchmarks/base/metrics.json").read_text())
assert saved["metrics"] == {"accuracy": 0.5, "avg_tokens": 3.0, "truncation_rate": 0.0} == summary["base"], saved   # token_usage is always measured; an experiment metric of the same name wins
print("eval interface test OK")
