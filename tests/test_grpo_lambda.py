"""CPU checks for the GRPO-lambda experiment and the engine features it needs (no GPU, no downloads except the Qwen tokenizer).

    python tests/test_grpo_lambda.py
1. the three reward-shaping functions on hand-built batches
2. the math_verify reward and the chat formatters
3. engine: the reward_shaping param, a list of eval benchmarks, sampled decoding, the built-in token_usage metric, on a tiny random model
4. the experiment file loads, and its Colab notebook is generated
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("LASER_HOME", str(ROOT))
sys.path.insert(0, str(ROOT))

import torch

import importlib.util
_spec = importlib.util.spec_from_file_location('lr_under_test', ROOT / 'experiments/deepmath_grpo_lambda/data_sampling/length_rewards.py')   # loaded by path: the experiment's own import is tested in part 4
lr = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(lr)
efficiency_reward, shape_grpo_lambda, shape_lp, shape_plain = lr.efficiency_reward, lr.shape_grpo_lambda, lr.shape_lp, lr.shape_plain

# ---- 1. shaping -------------------------------------------------------------------------------------------------
correct = torch.tensor([[1., 1., 1., 1.], [1., 0., 0., 0.], [0., 0., 0., 0.], [1., 1., 0., 0.]])
lengths = torch.tensor([[100., 200., 300., 400.], [50., 60., 70., 80.], [10., 10., 10., 10.], [100., 300., 900., 900.]])
p = dict(lp_alpha=0.2, lam=0.25, seed=0)

eff = efficiency_reward(correct, lengths, 0.2)
assert torch.all(eff[1] == torch.tensor([1., 0., 0., 0.])), "one correct response: no length penalty (std undefined)"
assert torch.all(eff[2] == 0), "all-wrong group stays 0"
assert torch.all(eff[0] < 1) and torch.all(eff[0] > 0.8), "correct rewards stay in (1 - alpha, 1)"
assert eff[0, 0] > eff[0, 3], "shorter correct response is rewarded more"
assert eff[3, 2] == 0 and eff[3, 3] == 0 and eff[3, 0] > eff[3, 1], "wrong responses 0, within the 2 correct ones the shorter wins"

assert shape_plain(correct, lengths, p)[0] is correct
lp, info = shape_lp(correct, lengths, p)
assert info["efficiency_groups"] == 4 and torch.equal(lp, eff)

lam, info = shape_grpo_lambda(correct, lengths, p)          # 4 groups * 0.25 = 1 group: the group with the highest correctness ratio (row 0)
assert info["efficiency_groups"] == 1
assert torch.equal(lam[0], eff[0]) and torch.equal(lam[1:], correct[1:]), "only the top group is shaped"
lam0, info0 = shape_grpo_lambda(correct, lengths, {**p, "lam": 0.0})
assert info0["efficiency_groups"] == 0 and torch.equal(lam0, correct)
tie = torch.ones(8, 4)
t1, _ = shape_grpo_lambda(tie, torch.rand(8, 4) * 100, {**p, "lam": 0.25})
assert int(((t1 < 1).any(dim=1)).sum()) == 2, "all groups tied: exactly round(0.25 * 8) = 2 get shaped"
t2, _ = shape_grpo_lambda(tie, torch.rand(8, 4) * 100, {**p, "lam": 0.25, "lam_tie_break": "first"})
assert (t2[:2] < 1).any(dim=1).all() and not (t2[2:] < 1).any(), "lam_tie_break='first': ties keep batch order"
graded = torch.tensor([[0.9, 0.8, 0.3, 0.6]])        # a graded reward: correct_above decides what counts as correct
assert efficiency_reward(graded, torch.tensor([[10., 20., 30., 40.]]), 0.2, correct_above=0.5)[0, 2] == 0, "below correct_above: wrong"
assert torch.all(efficiency_reward(correct, lengths, 0.2, min_correct=5) == correct), "lp_min_correct above the group size: no penalty anywhere"
print("shaping OK")

# ---- 2. reward + formatters -------------------------------------------------------------------------------------
from laser.registry import FORMATTERS, REWARDS
import experiments.deepmath_grpo_lambda.eval.math_verify  # noqa: F401  (the experiment's own checker and formatters)

row = FORMATTERS.get("deepmath_chat")({"question": "What is 2+3?", "final_answer": "5", "difficulty": "3.5"})
assert row["prompt"].startswith("<|im_start|>user\nWhat is 2+3?") and row["prompt"].endswith("<|im_start|>assistant\n")
assert row["meta"] == {"answer": "5", "difficulty": 3.5}
assert FORMATTERS.get("math500_chat")({"problem": "p", "answer": "\\frac{1}{2}"})["meta"]["answer"] == "\\frac{1}{2}"
try:
    import math_verify  # noqa: F401
    r = REWARDS.get("math_verify")
    rec = {"meta": {"answer": "\\frac{1}{2}"}}
    assert r(rec, "<think>hmm</think> The answer is $\\boxed{0.5}$") == 1.0
    assert r(rec, "<think>hmm</think> $\\boxed{\\frac{2}{4}}$") == 1.0
    assert r(rec, "<think>hmm</think> $\\boxed{3}$") == 0.0
    assert r(rec, "<think>still thinking, cut off. \\boxed{0.5}") == 0.0, "no </think>: no answer"
    assert r(rec, "\\boxed{0.5}", require_think_close=False) == 1.0
    print("math_verify reward OK")
except ImportError:
    print("SKIPPED math_verify reward checks: pip install 'math-verify[antlr4_13_2]'")

# ---- 3. engine on a tiny random model ---------------------------------------------------------------------------
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
from laser import DatasetSpec, EvalSpec, Experiment, Stage, datasets, paths, register_reward, runner

tmp = Path(tempfile.mkdtemp())
paths.RUNS_DIR = runner.RUNS_DIR = tmp / "training_runs"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                     num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512))
model.generation_config.eos_token_id = tok.eos_token_id
tiny = tmp / "tiny"
model.save_pretrained(tiny)
tok.save_pretrained(tiny)


@register_reward("odd_length")
def odd_length(record, response):
    return float(len(response) % 2)


rows = [{"prompt": f"Say yes {i}.", "meta": {"answer": "1"}} for i in range(24)]
datasets.fetch_rows = lambda spec: rows
runner.resolve_model = lambda repo, name=None: str(tiny)
seen = []


def spy_shape(rewards, lengths, params):
    assert rewards.shape == lengths.shape and rewards.dim() == 2
    seen.append((rewards.shape, float(lengths.min())))
    return shape_grpo_lambda(rewards, lengths, {**params, "lp_alpha": 0.2, "lam": 0.5})


bench = [DatasetSpec("test/a", "x.jsonl", name="aa", limit=6), DatasetSpec("test/b", "x.jsonl", name="bb", limit=6)]
exp = Experiment(
    name="smoke_lambda", base_model="test/tiny", requirements=["math-verify"],
    stages=[Stage("lam", "grpo", DatasetSpec("test/t", "x.jsonl", limit=20), reward="odd_length", start_from="base",
                  params=dict(dtype="float32", group_size=4, prompts_per_step=4, beta=0.0, sort_by_length=True, gradient_checkpointing=True),
                  reward_shaping=spy_shape)],
    eval=EvalSpec(bench, "reward_mean", dict(reward="odd_length"), max_new_tokens=8, sampling=dict(temperature=0.7, top_p=0.9)))      # token_usage: built in
run_dir = runner.run_experiment(exp, run_id="r1", smoke=True)
summary = json.loads((run_dir / "benchmark_summary.json").read_text())
assert seen, "reward_shaping was never called"
hist = json.loads((run_dir / "stages/lam/result.json").read_text())["history"]
assert any("efficiency_groups" in h and "shaped_reward_mean" in h for h in hist), hist
for label in ("base", "lam"):
    m = summary[label]
    assert {"acc_aa", "acc_bb", "avg_tokens", "truncation_rate", "tokens_aa", "tokens_bb"} <= set(m), m.keys()
assert "compression_ratio" in summary["lam"] and "compression_ratio" not in summary["base"]
rows_out = [json.loads(l) for l in (run_dir / "benchmarks/base/responses.jsonl").read_text().splitlines()]
assert len(rows_out) == 8 and {r["meta"]["benchmark"] for r in rows_out} == {"aa", "bb"} and all("n_tokens" in r for r in rows_out)

# the registered methods: same loop, shaping built in; a second shaping, or one for a method that takes none, is refused
from laser import METHODS
assert {"grpo_lambda", "grpo_lp"} <= set(METHODS.names()) and METHODS.meta["grpo"]["reward_shaping"] and not METHODS.meta["grpo_lambda"].get("reward_shaping")
for method in ("grpo_lambda", "lora_sft"):
    try:
        runner.run_experiment(Experiment(name="bad_shape", base_model="test/tiny", eval=exp.eval, stages=[Stage("x", method, DatasetSpec("test/t", "x.jsonl"), reward="odd_length", reward_shaping=spy_shape)]), run_id=method, smoke=True, skip_eval=True)
        raise AssertionError(f"{method} accepted a reward_shaping")
    except SystemExit as e:
        assert "reward_shaping" in str(e), e
exp_m = Experiment(
    name="smoke_method", base_model="test/tiny", requirements=["math-verify"],
    stages=[Stage("lam", "grpo_lambda", DatasetSpec("test/t", "x.jsonl", limit=20), reward="odd_length", start_from="base",
                  params=dict(dtype="float32", group_size=4, prompts_per_step=4, beta=0.0, lam=0.5, lp_alpha=0.2))],
    eval=exp.eval)
rd = runner.run_experiment(exp_m, run_id="rm", smoke=True)
assert any("efficiency_groups" in h for h in json.loads((rd / "stages/lam/result.json").read_text())["history"])

bad = Experiment(name="bad", base_model="test/tiny", eval=exp.eval, stages=[Stage("x", "grpo", DatasetSpec("test/t", "x.jsonl"), reward="odd_length", params=dict(dynamic_sampling=True), reward_shaping=spy_shape)])
try:
    runner.run_experiment(bad, run_id="r2", smoke=True)
    raise AssertionError("reward_shaping + dynamic_sampling accepted")
except SystemExit as e:
    assert "dynamic_sampling" in str(e)
# common Hugging Face saving: hf_repo set -> every trained stage and every evaluation is pushed, to the default or the given paths
from laser import hub
pushed = []
hub.prepare = lambda repo: (pushed.append(("prepare", repo)), True)[1]
hub.files = lambda repo: []                # an empty repo: nothing to restore, no network
hub.push = lambda repo, local, dest, marker=None: pushed.append((repo, dest))
exp2 = Experiment(
    name="smoke_hub", base_model="test/tiny", hf_repo="user/results",
    stages=[Stage("a", "grpo", DatasetSpec("test/t", "x.jsonl", limit=20), reward="odd_length", start_from="base", checkpoint_path="models/a",
                  params=dict(dtype="float32", steps=1, group_size=2, prompts_per_step=2, max_new_tokens=8, beta=0.0)),
            Stage("b", "grpo", DatasetSpec("test/t", "x.jsonl", limit=20), reward="odd_length", start_from="base", eval_path="evals/b",
                  params=dict(dtype="float32", steps=1, group_size=2, prompts_per_step=2, max_new_tokens=8, beta=0.0))],
    eval=EvalSpec(bench, "reward_mean", dict(reward="odd_length"), max_new_tokens=8, before_training=True))
runner.run_experiment(exp2, run_id="r1")
dests = [d for r, d in pushed if r == "user/results"]
assert pushed[0] == ("prepare", "user/results"), "repo is checked before any training"
for want in ("base/eval", "models/a", "models/a/train_result.json", "a/eval", "b/checkpoint", "b/train_result.json".replace("b/", "b/checkpoint/"), "evals/b"):
    assert want in dests, (want, dests)
assert "a/checkpoint" not in dests and "b/eval" not in dests, dests
pushed.clear()
runner.run_experiment(Experiment(name="smoke_hub2", base_model="test/tiny", stages=exp2.stages, eval=exp2.eval), run_id="r1", smoke=True)
assert not pushed, "no hf_repo / smoke run: nothing is pushed"
shutil.rmtree(tmp)
print("engine OK")

# ---- 4. the real experiment definition and its notebook ----------------------------------------------------------
importlib_exp = None
paths.RUNS_DIR = runner.RUNS_DIR = ROOT / "training_runs"
real = runner.load_experiment("deepmath_grpo_lambda")
assert [s.name for s in real.stages] == ["lp", "grpo_lambda"] and all(s.start_from == "base" for s in real.stages)
shared = {k: v for k, v in real.stages[0].params.items() if k not in ("lp_alpha", "lam")}
for s in real.stages[1:]:
    assert {k: v for k, v in s.params.items() if k not in ("lp_alpha", "lam")} == shared, "arms differ in more than the shaping"
from laser_engine import notebook
_, phases = notebook._describe("deepmath_grpo_lambda", False, [], None)
assert [p["token"] for p in phases] == ["eval:base", "train:lp", "eval:lp", "train:grpo_lambda", "eval:grpo_lambda"]
print("experiment + notebook plan OK")
print("ALL OK")
