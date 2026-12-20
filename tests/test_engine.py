"""The engine around the methods: registries, datasets, the built-in evaluator and metric, overrides, phase selection, and how the
runner hands an experiment's own functions (reward, reward_shaping, evaluator, metrics, hooks) to methods and evaluations.

    python tests/test_engine.py

No model: generation is replaced by fixed responses and training by a stub method that records what it was given. Generic on purpose:
nothing here depends on the shipped experiments.
"""
import json
import shutil
import tempfile
from pathlib import Path

import _tiny  # noqa: F401  (paths)

from laser import DatasetSpec, EvalResult, EvalSpec, Experiment, Stage, datasets, paths, register_method, runner
from laser.registry import EVALUATORS, METHODS, METRICS, REWARDS, Registry


def refused(fn, words, kind=SystemExit):
    try:
        fn()
    except kind as e:
        assert any(w in str(e) for w in words), (words, str(e))
        return
    raise AssertionError(f"accepted, expected a refusal mentioning {words}")


# ---- registry ---------------------------------------------------------------------------------------------------
reg = Registry("thing")
f = reg.register("a", note=1)(lambda: 1)
assert reg.get("a") is f and reg.meta["a"] == {"note": 1} and reg.names() == ["a"]
g = lambda: 2
assert reg.get(g) is g, "a function is used as it is"
refused(lambda: reg.get("b"), ["unknown thing 'b'", "Available: ['a']"], KeyError)
assert REWARDS.names() == [] or all(not n.startswith("math_exact") for n in REWARDS.names()), "laser ships no rewards"
assert {"reward_mean"} <= set(EVALUATORS.names()) and "token_usage" in METRICS.names()
docs = {**EVALUATORS.meta["reward_mean"]["docs"], **METRICS.meta["token_usage"]["docs"]}
assert {"reward_mean", "accuracy", "acc_*", "avg_tokens", "truncation_rate", "tokens_*", "compression_ratio"} <= set(docs), "built-ins define every metric they emit"
assert all(isinstance(v, str) and 0 < len(v) <= 120 for v in docs.values()), "docs are one-liners"
print("registry OK")

# ---- datasets ---------------------------------------------------------------------------------------------------
rows = [{"q": f"q{i}", "a": str(i)} for i in range(10)]
datasets.fetch_rows = lambda spec: rows
fmt = lambda r: None if r["a"] == "3" else {"prompt": r["q"], "meta": {"answer": r["a"]}}
recs = datasets.build_records(DatasetSpec("o/d", "x.jsonl", format=fmt))
assert len(recs) == 9 and recs[0] == {"prompt": "q0", "meta": {"answer": "0"}}, "a formatter turns rows into records; None drops a row"
assert len(datasets.build_records(DatasetSpec("o/d", "x.jsonl", format=fmt, clean=lambda rs: rs[::2]))) == 5, "clean runs on the whole list"
assert len(datasets.build_records(DatasetSpec("o/d", "x.jsonl", format=fmt, limit=4))) == 4
assert datasets.build_records(DatasetSpec("o/d", "x.jsonl"))[0] == rows[0], "default: identity"
ev = datasets.build_eval_records([DatasetSpec("o/a", "x.jsonl", name="aa", format=fmt, limit=2), DatasetSpec("o/b", "x.jsonl", name="bb", format=fmt, limit=3)])
assert [r["meta"]["benchmark"] for r in ev] == ["aa"] * 2 + ["bb"] * 3, "a list of benchmarks: each record tagged with its benchmark"
assert "benchmark" not in datasets.build_eval_records(DatasetSpec("o/a", "x.jsonl", format=fmt))[0]["meta"]
refused(lambda: DatasetSpec("not-a-repo", "x"), ["owner/name"], ValueError)
assert DatasetSpec("Owner/My-Data", "x").name == "my_data"
print("datasets OK")

# ---- built-in evaluator and metric --------------------------------------------------------------------------------
reward_mean, token_usage = EVALUATORS.get("reward_mean"), METRICS.get("token_usage")
records = [{"prompt": "p", "meta": {"answer": "yes", "benchmark": b}} for b in ("aa", "aa", "bb", "bb")]
responses = ["yes", "no", "yes", "yes"]
exact = lambda r, resp, bonus=0.0: float(resp == r["meta"]["answer"]) + bonus
res = reward_mean(records, responses, reward=exact)
assert isinstance(res, EvalResult) and res.metrics == {"reward_mean": 0.75, "accuracy": 0.75, "acc_aa": 0.5, "acc_bb": 1.0} and res.per_record_pass == [True, False, True, True]
assert reward_mean(records, responses, reward=exact, reward_params={"bonus": 0.5}).metrics["reward_mean"] == 1.25, "reward_params reach the reward"
assert reward_mean(records, responses, reward=exact, pass_threshold=2.0).metrics["accuracy"] == 0.0, "pass_threshold sets what passes"
plain = [{"prompt": "p", "meta": {"answer": "yes"}}] * 2
assert set(reward_mean(plain, ["yes", "no"], reward=exact).metrics) == {"reward_mean", "accuracy"}, "one dataset: no per-benchmark keys"

ctx = {"label": "base", "n_tokens": [10, 20, 30, 40], "max_new_tokens": [40, 40, 30, 50], "summary": {}}
m = token_usage(records, responses, ctx)
assert m == {"avg_tokens": 25.0, "truncation_rate": 0.25, "tokens_aa": 15.0, "tokens_bb": 35.0}, m      # one of four hit its cap (30 of 30)
m = token_usage(plain, ["a", "b"], {**ctx, "label": "s", "n_tokens": [10, 30], "max_new_tokens": [50, 50], "summary": {"base": {"avg_tokens": 40.0}}})
assert m == {"avg_tokens": 20.0, "truncation_rate": 0.0, "compression_ratio": 0.5}, "a stage: tokens relative to the base model"
assert "compression_ratio" not in token_usage(plain, ["a", "b"], {**ctx, "label": "s", "n_tokens": [1, 1], "max_new_tokens": [5, 5], "summary": {}}), "no base evaluation: no ratio"
print("evaluator + metric OK")

# ---- overrides and phase selection --------------------------------------------------------------------------------
def make_exp(**stage_kw):
    return Experiment(name="eng", base_model="test/base", stages=[Stage("one", "stub", DatasetSpec("o/d", "x.jsonl", format=fmt), params=dict(k=1), **stage_kw),
                                                                     Stage("two", "stub", DatasetSpec("o/d", "x.jsonl", format=fmt))],
                      eval=EvalSpec(DatasetSpec("o/e", "x.jsonl", format=fmt, limit=4), "reward_mean", dict(reward=exact), max_new_tokens=16))


given = []


@register_method("stub", defaults=dict(k=0, other="x"), smoke=dict(k=99), reward_shaping=True)
def stub(ctx):
    given.append(ctx)
    Path(ctx.out_dir).mkdir(parents=True)      # the method contract: the trained checkpoint lands in ctx.out_dir
    (Path(ctx.out_dir) / "config.json").write_text("{}")
    return {"history": []}


@register_method("stub_no_shaping", defaults={})
def stub_no_shaping(ctx):
    return {"history": []}


e = make_exp()
runner.apply_overrides(e, ["one.k=5", "one.name=\"txt\"", "eval.max_new_tokens=8", "hf_repo=me/repo"], smoke=False)
assert e.stages[0].params == {"k": 5, "name": "txt"} and e.eval.max_new_tokens == 8 and e.hf_repo == "me/repo", "values parsed as JSON, else text"
refused(lambda: runner.apply_overrides(make_exp(), ["nope.k=1"], False), ["no stage 'nope'"])
refused(lambda: runner.apply_overrides(make_exp(), ["hf_repo=bad"], False), ["owner/name"])
e = make_exp()
runner.apply_overrides(e, [], smoke=True)
assert e.stages[0].params["k"] == 99 and e.stages[0].dataset.limit == 16 and e.eval.dataset.limit == 4 and e.eval.max_new_tokens <= 32, "smoke shrinks data and steps"

train, evaluate = runner.select_phases(make_exp(), None)
assert train("one") and evaluate("base")
train, evaluate = runner.select_phases(make_exp(), ["train:one", "eval:two", "base"])
assert train("one") and not train("two") and evaluate("two") and evaluate("base") and not evaluate("one")
refused(lambda: runner.select_phases(make_exp(), ["train:base"]), ["--stages train:base"])
refused(lambda: runner.select_phases(make_exp(), ["three"]), ["--stages three"])
print("overrides + phases OK")

# ---- the runner: what reaches methods and evaluations -------------------------------------------------------------
tmp = Path(tempfile.mkdtemp())
paths.RUNS_DIR = runner.RUNS_DIR = tmp / "training_runs"
runner.resolve_model = lambda repo, name=None: str(tmp / "base")
runner.generate = lambda model, prompts, *a, **k: (["yes"] * len(prompts), [5] * len(prompts))
runner.free_gpu = lambda: None

hooks, shaping = [], (lambda rw, ln, p: rw)
e = make_exp(reward=exact, reward_params={"bonus": 1.0}, reward_shaping=shaping, before=lambda i: hooks.append(("before", sorted(i))),
             after=lambda i: hooks.append(("after", i["result"]["stage"])), metrics=[lambda recs, resps: {"stage_only": 1.0}], exclude_metrics=["truncation_rate"])
e.eval.metrics = [lambda recs, resps, ctx: {"every": float(len(ctx["n_tokens"]))}]
e.eval.after = lambda i: hooks.append(("eval", i["label"]))
rd = runner.run_experiment(e, run_id="r1")
one, two = given[-2], given[-1]
assert one.params == {"k": 1, "other": "x"} and one.reward({"meta": {"answer": "yes"}}, "yes") == 2.0, "method defaults + stage params; reward with reward_params bound"
assert one.reward_shaping is shaping and two.reward_shaping is None and two.reward is None
assert one.model_path == str(tmp / "base") and two.model_path.endswith("stages/one/checkpoint"), "default start: the previous stage"
assert ("before", ["hf_repo", "params", "records", "run_dir", "save_to_hf", "stage", "start_model"]) in hooks and ("after", "one") in hooks
assert [x for x in hooks if x[0] == "eval"] == [("eval", "base"), ("eval", "one"), ("eval", "two")]
summary = json.loads((rd / "benchmark_summary.json").read_text())
assert {"accuracy", "avg_tokens", "truncation_rate", "every"} <= set(summary["base"]) and "stage_only" not in summary["base"], "token usage and EvalSpec.metrics in every evaluation"
assert "stage_only" in summary["one"] and "truncation_rate" not in summary["one"] and "compression_ratio" in summary["one"], "Stage.metrics and exclude_metrics apply to that stage"
assert json.loads((rd / "stages/one/result.json").read_text())["method"] == "stub"

n = len(given)
runner.run_experiment(make_exp(), run_id="r1")
assert len(given) == n, "same run_id: finished stages and evaluations are skipped"

e = make_exp()
e.eval.evaluator = lambda recs, resps, ctx, threshold=0: {"custom": float(ctx["label"] == "base") + threshold}
e.eval.params = {"threshold": 0.5}
assert json.loads((runner.run_experiment(e, run_id="r2", stages=["base"]) / "benchmark_summary.json").read_text())["base"]["custom"] == 1.5, "an evaluator function, with ctx and params"

e = make_exp(start_from="two")
refused(lambda: runner.run_experiment(e, run_id="r3", skip_eval=True), ["has not run"])
bad = make_exp(reward_shaping=shaping)
bad.stages[0].method = "stub_no_shaping"
refused(lambda: runner.run_experiment(bad, run_id="r4", skip_eval=True), ["does not take a reward_shaping"])
bad = make_exp(overrides={"advantages": lambda *a: None})
refused(lambda: runner.run_experiment(bad, run_id="r5", skip_eval=True), ["cannot override"])
refused(lambda: Experiment(name="x", base_model="a/b", stages=[Stage("base", "stub")], eval=make_exp().eval), ["not 'base'"], ValueError)
refused(lambda: Experiment(name="x", base_model="a/b", stages=[Stage("s", "stub"), Stage("s", "stub")], eval=make_exp().eval), ["unique"], ValueError)
print("runner OK")

# ---- a stage stops before training when it lacks what its method needs (METHODS meta `needs`) ------------------------------
trained = []


@register_method("stub_needs", defaults={}, needs=["prompt", "reward", "chosen"])
def stub_needs(ctx):
    trained.append(ctx)
    Path(ctx.out_dir).mkdir(parents=True)
    return {"history": []}


with_chosen = lambda r: {**fmt(r), "chosen": "c"} if fmt(r) else None
needs_exp = lambda **kw: Experiment(name="needs", base_model="test/base", stages=[Stage("s", "stub_needs", **kw)],
                                    eval=EvalSpec(DatasetSpec("o/e", "x.jsonl", format=fmt, limit=2), "reward_mean", dict(reward=exact)))
data, data_chosen = DatasetSpec("o/d", "x.jsonl", format=fmt), DatasetSpec("o/d", "x.jsonl", format=with_chosen)
refused(lambda: runner.run_experiment(needs_exp(dataset=data_chosen), run_id="n1"), ["trains against a reward", "Stage(reward=...)"])
refused(lambda: runner.run_experiment(needs_exp(dataset=data, reward=exact), run_id="n2"), ["missing ['chosen']"])
refused(lambda: runner.run_experiment(needs_exp(reward=exact), run_id="n3"), ["needs training records"])
assert not trained, "nothing trains when a need is missing"
runner.run_experiment(needs_exp(dataset=data_chosen, reward=exact), run_id="n4")
assert len(trained) == 1 and all("chosen" in r for r in trained[0].records), "with every need met the stage trains"
runner.run_experiment(make_exp(), run_id="n5")      # methods without `needs` are not checked
shutil.rmtree(tmp)
print("needs OK")
print("ALL OK")
