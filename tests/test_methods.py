"""Every training method, called the way the runner calls it, on a tiny random model (CPU, no downloads except the cached tokenizer).

    python tests/test_methods.py

Generic on purpose: synthetic records and toy rewards, not the shipped experiments. Each method runs with its defaults, with each optional
param, with combinations of them, and with the inputs it must refuse. The pure helpers (advantages, losses, shaping, padding) are checked
on hand-built tensors.
"""
import shutil
import tempfile
from pathlib import Path

import torch

from _tiny import make_tiny

from laser import METHODS
from laser.methods import StageContext
from laser.methods import grpo as G
from laser.methods.grpo_lambda import shape_grpo_lambda
from laser.methods.grpo_lp import efficiency_reward, shape_lp, shape_plain
from laser.methods.lora_sft import build_example, collate
from laser.rollout import HfRollout, make_rollout

tmp = Path(tempfile.mkdtemp())
MODEL, tok = make_tiny(tmp)
SFT = [{"prompt": f"Q{i}: say yes.", "response": "yes", "chosen": "yes", "rejected": "no", "meta": {"answer": "1"}} for i in range(16)]
SMALL = dict(dtype="float32")
runs = 0


_n = iter(range(10**9))


def alternating(record, response):         # 0, 1, 0, 1, ... in call order: with an even group size every group has reward spread, so every step updates
    return float(next(_n) % 2)


def odd_length(record, response):          # a reward of the response text; on a random model a group may tie, so no update is asserted with it
    return float(len(response) % 2)


def constant(record, response):            # no spread anywhere: nothing to learn from
    return 1.0


def run(method, params=None, records=SFT, reward=None, overrides=None, reward_shaping=None):
    """Train `method` from the tiny model with its smoke settings + `params`. Returns the result dict; the checkpoint must exist."""
    global runs
    runs += 1
    meta = METHODS.meta[method]
    out = tmp / f"{method}_{runs}"
    p = {**meta["defaults"], **meta.get("smoke", {}), **SMALL, **(params or {})}
    res = METHODS.get(method)(StageContext(MODEL, str(out), records, p, seed=0, reward=reward, overrides=overrides or {}, reward_shaping=reward_shaping))
    assert (out / "config.json").exists() and any(out.glob("*.safetensors")), f"{method}: no merged checkpoint written"
    return res


def refused(fn, words):
    try:
        fn()
    except SystemExit as e:
        assert any(w in str(e) for w in words), (words, str(e))
        return
    raise AssertionError(f"accepted, expected a refusal mentioning {words}")


# ---- lora_sft ---------------------------------------------------------------------------------------------------
ex = build_example(tok, "Q: hi", "yes", 64)
assert ex["labels"][:len(tok("Q: hi", add_special_tokens=False)["input_ids"])] == [-100] * len(tok("Q: hi", add_special_tokens=False)["input_ids"]), "prompt tokens carry no loss"
assert ex["input_ids"][-1] == tok.eos_token_id and ex["labels"][-1] == tok.eos_token_id, "the response ends with eos and is learned"
assert build_example(tok, "Q: hi", "yes " * 50, 8) is None, "longer than max_len: dropped"
b = collate([ex, build_example(tok, "Q: a much longer prompt here", "no", 64)], tok.pad_token_id, "cpu")
assert b["input_ids"].shape == b["labels"].shape == b["attention_mask"].shape and (b["labels"][0][b["attention_mask"][0] == 0] == -100).all()

r = run("lora_sft")
assert r["optimizer_steps"] == 2 and len(r["history"]) == 2 and r["train_examples"] == 16
r = run("lora_sft", dict(max_steps=None, epochs=2, batch_size=4, grad_accum=2))          # no step cap: epochs * (examples // (batch * accum))
assert r["optimizer_steps"] == 2 * (16 // 8) and {h["epoch"] for h in r["history"]} == {1, 2}
r = run("lora_sft", dict(max_steps=1, rank=4, alpha=8, dropout=0.0, lr=1e-3))
assert r["optimizer_steps"] == 1
r = run("lora_sft", dict(max_len=12), records=SFT + [{"prompt": "long " * 40, "response": "yes"}])
assert r["train_examples"] == 16, "over-long examples are dropped, the rest train"
refused(lambda: run("lora_sft", dict(max_len=2)), ["fewer than one optimizer step"])
refused(lambda: run("lora_sft", dict(batch_size=8, grad_accum=4)), ["fewer than one optimizer step"])
print("lora_sft OK")

# ---- dpo --------------------------------------------------------------------------------------------------------
r = run("dpo")
assert r["optimizer_steps"] == 2 and r["pairs"] == 16 and {"loss", "reward_accuracy", "reward_margin"} <= set(r["history"][0])
assert abs(r["history"][0]["reward_margin"]) < 1e-4, "step 1: policy == reference, so the margin starts at 0"
r = run("dpo", dict(beta=0.5, max_steps=None, epochs=1, batch_size=2, grad_accum=2, rank=8, alpha=16))
assert r["optimizer_steps"] == 16 // 4
r = run("dpo", dict(max_len=12), records=SFT + [{"prompt": "long " * 40, "chosen": "yes", "rejected": "no"}])
assert r["pairs"] == 16, "a pair with either side too long is dropped"
refused(lambda: run("dpo", dict(max_len=2)), ["fewer than one optimizer step"])
print("dpo OK")

# ---- grpo: the pure parts ---------------------------------------------------------------------------------------
rw = torch.tensor([[1., 0., 1., 0.], [2., 2., 2., 2.]])
adv = G.default_advantages(rw, {"scale_rewards": "group"})
assert torch.allclose(adv[0], torch.tensor([.5, -.5, .5, -.5]) / (rw[0].std() + 1e-4)) and torch.all(adv[1] == 0), "group-scaled; a flat group gets 0"
assert torch.equal(G.default_advantages(rw, {"scale_rewards": "none"})[0], torch.tensor([.5, -.5, .5, -.5])), "unscaled: reward minus group mean"

import random
s = G.PromptStream(list(range(10)), random.Random(0))
seen = s.take(10) + s.take(10)
assert sorted(seen[:10]) == list(range(10)) and sorted(seen[10:]) == list(range(10)) and not s.exhausted, "each prompt once per pass, endless"
s = G.PromptStream(list(range(10)), random.Random(0), fraction=0.3)
assert len(s.take(2)) == 2 and len(s.take(2)) == 2 and s.exhausted and s.take(2) == [], "data_fraction ends the stream"

parts = [(torch.ones(2, 3, dtype=torch.long), torch.ones(2, 3, dtype=torch.long), torch.ones(2, 2, dtype=torch.long), torch.ones(2, 2, dtype=torch.long), torch.zeros(2)),
         (torch.ones(1, 5, dtype=torch.long), torch.ones(1, 5, dtype=torch.long), torch.ones(1, 4, dtype=torch.long), torch.ones(1, 4, dtype=torch.long), torch.ones(1))]
pi, pm, c, cm, a = G.merge_parts(parts, pad_id=0)
assert pi.shape == (3, 5) and c.shape == (3, 4) and pm[0].tolist() == [0, 0, 1, 1, 1] and cm[0].tolist() == [1, 1, 0, 0], "prompts left padded, completions right padded"

lp = torch.zeros(2, 3, requires_grad=True)
mask, advs = torch.tensor([[1, 1, 0], [1, 1, 1]]), torch.tensor([1., -1.])
base = dict(clip_eps=0.2, beta=0.1, max_new_tokens=3)
out = {lt: G.loss_part(lp, lp.detach(), None, advs, mask, {**base, "loss_type": lt}, 2, 5) for lt in ("grpo", "dapo", "dr_grpo")}
assert all(o[1] == 0 for o in out.values()), "no reference: no KL"
assert torch.isclose(out["grpo"][0], torch.tensor((-1 + 1) / 2.)) and torch.isclose(out["dapo"][0], torch.tensor((-2 + 3) / 5.)) and torch.isclose(out["dr_grpo"][0], torch.tensor((-2 + 3) / 6.)), "the three normalisations"
part, kl, clipped, toks = G.loss_part(lp, lp.detach(), lp.detach() - 0.5, advs, mask, {**base, "loss_type": "grpo"}, 2, 5)
assert kl > 0 and toks == 5 and clipped == 0, "a reference adds a positive KL; ratio 1 clips nothing"
_, _, clipped, _ = G.loss_part(lp + 1.0, lp.detach(), None, advs, mask, {**base, "loss_type": "grpo"}, 2, 5)
assert clipped == 5, "ratio e > 1 + clip_eps: every token clipped"

ro = make_rollout("hf", MODEL, tok, dict(group_size=3, max_new_tokens=5, temperature=1.0, top_p=1.0))
assert isinstance(ro, HfRollout)
from transformers import AutoModelForCausalLM
tok.padding_side = "left"
pids, pmask, comp, cmask, fin = ro.generate(AutoModelForCausalLM.from_pretrained(MODEL), ["a", "a longer prompt"], "cpu")
assert pids.shape[0] == comp.shape[0] == 6 and comp.shape[1] <= 5 and (cmask.sum(dim=1) >= 1).all() and fin.dtype == torch.bool, "G rows per prompt, at least one counted token"
tok.padding_side = "right"
refused(lambda: make_rollout("other", MODEL, tok, dict(group_size=2, max_new_tokens=4, temperature=1.0, top_p=1.0)), ["rollout must be one of"])
print("grpo helpers + rollout OK")

# ---- grpo: the method, with each optional param and combinations ---------------------------------------------------
P = dict(steps=2, prompts_per_step=2, group_size=2, max_new_tokens=8)
assert len(run("grpo", P, reward=odd_length)["history"]) == 2, "a reward of the response text runs (updates only where a group has spread)"
r = run("grpo", P, reward=alternating)
h = r["history"]
assert len(h) == 2 and r["prompts"] == 16 and {"reward_mean", "completion_tokens", "truncated", "groups", "groups_all_correct"} <= set(h[0])
assert all("loss" in x or x.get("skipped") for x in h)

for variant in (dict(beta=0.0), dict(beta=0.1), dict(num_iterations=2), dict(loss_type="dapo"), dict(loss_type="dr_grpo"),
                dict(scale_rewards="none"), dict(sort_by_length=True), dict(gradient_checkpointing=True), dict(micro_batch_size=1),
                dict(temperature=0.7, top_p=0.9), dict(warmup_steps=0, lr=1e-4, max_grad_norm=0.5, rank=4, alpha=8, dropout=0.1),
                dict(beta=0.1, num_iterations=2, loss_type="dapo", sort_by_length=True, gradient_checkpointing=True)):      # and all together
    h = run("grpo", {**P, **variant}, reward=alternating)["history"]
    assert len(h) == 2 and any("loss" in x for x in h), variant

h = run("grpo", {**P, "dynamic_sampling": True, "lookup_prompts": 4, "max_chunks": 2}, reward=alternating)["history"]
assert all("prompts_drawn" in x and x["groups_with_signal"] <= 2 for x in h), "dynamic sampling draws extra prompts, keeps at most prompts_per_step groups"

r = run("grpo", {**P, "steps": 10, "data_fraction": 0.25}, reward=alternating)
assert len(r["history"]) == 2, "data_fraction 0.25 of 16 prompts = 4 = two steps of 2, then it stops"

long_prompts = SFT + [{"prompt": "word " * 200, "meta": {}} for _ in range(4)]
assert run("grpo", {**P, "max_prompt_tokens": 32}, records=long_prompts, reward=alternating)["prompts"] == 16, "long prompts dropped before training"

h = run("grpo", P, reward=constant)["history"]
assert all(x.get("skipped") and "loss" not in x for x in h), "no reward spread: the step is skipped, no update"

h = run("grpo", {**P, "correct_above": 2.0}, reward=constant)["history"]
assert h[0]["groups_all_wrong"] == h[0]["groups"] and h[0]["tokens_correct"] is None, "correct_above only changes what the log counts as correct"

calls = []
h = run("grpo", P, reward=alternating, overrides={"advantages": lambda rw, a: calls.append("adv") or rw - rw.mean(dim=1, keepdim=True),
                                                   "loss": lambda *x: calls.append("loss") or G.loss_part(*x)})["history"]
assert "adv" in calls and "loss" in calls

shaped = []
h = run("grpo", P, reward=alternating, reward_shaping=lambda rw, ln, a: shaped.append(ln.shape) or rw * 2)["history"]      # a tensor back
assert shaped and shaped[0] == (2, 2) and all("shaped_reward_mean" in x for x in h)
h = run("grpo", P, reward=alternating, reward_shaping=lambda rw, ln, a: (rw, {"my_info": 1}))["history"]                    # (tensor, info) back
assert all(x.get("my_info") == 1 for x in h), "the shaping's info dict lands in the history"

refused(lambda: run("grpo", {**P, "group_size": 1}, reward=alternating), ["group_size"])
refused(lambda: run("grpo", P), ["needs a reward"])
refused(lambda: run("grpo", {**P, "prompts_per_step": 40}, reward=alternating), ["fewer than prompts_per_step"])
refused(lambda: run("grpo", {**P, "dynamic_sampling": True}, reward=alternating, reward_shaping=lambda rw, ln, a: rw), ["dynamic_sampling"])
refused(lambda: run("grpo", {**P, "rollout": "other"}, reward=alternating), ["rollout must be one of"])
print("grpo method OK")

# ---- length-penalty shaping (grpo_lp / grpo_lambda), any reward scale -------------------------------------------------
c = torch.tensor([[1., 1., 1., 1.], [1., 0., 0., 0.], [0., 0., 0., 0.], [1., 1., 0., 0.]])
ln = torch.tensor([[100., 200., 300., 400.], [50., 60., 70., 80.], [10., 10., 10., 10.], [100., 300., 900., 900.]])
e = efficiency_reward(c, ln, 0.2)
assert torch.all(e[0] < 1) and torch.all(e[0] > 0.8) and e[0, 0] > e[0, 3], "correct: in (1 - alpha, 1), shorter scores higher"
assert torch.equal(e[1], c[1]) and torch.all(e[2] == 0), "one correct response: no spread, no penalty; all wrong: 0"
assert torch.equal(efficiency_reward(c, ln, 0.0), c), "alpha 0: no penalty"
assert torch.equal(efficiency_reward(c, ln, 0.2, min_correct=5), c), "min_correct above the group size: no penalty"
assert torch.isclose(efficiency_reward(c, ln, 0.2, min_correct=1)[1, 0], torch.tensor(0.9)), "min_correct 1: a lone correct answer gets alpha * sigmoid(0)"
graded = torch.tensor([[3.0, 2.5, 0.4, 1.2]])                                               # a graded reward on another scale
eg = efficiency_reward(graded, torch.tensor([[10., 20., 30., 40.]]), 0.2, correct_above=1.0)
assert eg[0, 2] == 0 and torch.all(eg[0, [0, 1, 3]] > 0.8), "correct_above picks the correct responses of a graded reward"

pp = dict(lp_alpha=0.2, seed=0)
assert shape_plain(c, ln, pp)[0] is c
assert torch.equal(shape_lp(c, ln, pp)[0], e) and shape_lp(c, ln, pp)[1]["efficiency_groups"] == 4
assert torch.equal(shape_grpo_lambda(c, ln, {**pp, "lam": 1.0})[0], e), "lam 1 = GRPO+LP"
assert torch.equal(shape_grpo_lambda(c, ln, {**pp, "lam": 0.0})[0], c), "lam 0 = plain GRPO"
lam, info = shape_grpo_lambda(c, ln, {**pp, "lam": 0.25})
assert info["efficiency_groups"] == 1 and torch.equal(lam[0], e[0]) and torch.equal(lam[1:], c[1:]), "the most-correct group is shaped"
tie = torch.ones(8, 4)
for tb in ("random", "first"):
    t, _ = shape_grpo_lambda(tie, torch.rand(8, 4) * 100, {**pp, "lam": 0.25, "lam_tie_break": tb})
    assert int((t < 1).any(dim=1).sum()) == 2, tb
t, _ = shape_grpo_lambda(tie, torch.rand(8, 4) * 100, {**pp, "lam": 0.25, "lam_tie_break": "first"})
assert (t[:2] < 1).any(dim=1).all(), "first: ties keep batch order"
a1, _ = shape_grpo_lambda(tie, ln.repeat(2, 1), {**pp, "lam": 0.25, "seed": 1})
a2, _ = shape_grpo_lambda(tie, ln.repeat(2, 1), {**pp, "lam": 0.25, "seed": 1})
assert torch.equal(a1, a2), "random tie-break is reproducible for a seed"

for method, extra in (("grpo_lp", {}), ("grpo_lp", dict(lp_alpha=0.5, correct_above=0.0, lp_min_correct=1)),
                      ("grpo_lambda", {}), ("grpo_lambda", dict(lam=1.0, lam_tie_break="first", lp_alpha=0.1)),
                      ("grpo_lambda", dict(lam=0.5, beta=0.1, loss_type="dapo", num_iterations=2))):
    h = run(method, {**P, **extra}, reward=alternating)["history"]
    assert len(h) == 2 and all("efficiency_groups" in x for x in h), (method, extra)
for method in ("grpo_lp", "grpo_lambda"):
    assert METHODS.meta[method]["defaults"]["dynamic_sampling"] is False
    refused(lambda: run(method, P, reward=alternating, reward_shaping=lambda rw, ln, a: rw), ["already shapes the reward"])
    refused(lambda: run(method, {**P, "dynamic_sampling": True}, reward=alternating), ["dynamic_sampling"])
print("grpo_lp / grpo_lambda OK")

shutil.rmtree(tmp)
print(f"ALL OK ({runs} training runs)")
