"""GRPO-lambda: GRPO whose efficiency (length-penalty) reward is applied only to the top `lam` fraction of groups of each batch
(Dai, Liu, Si: "Stable Reinforcement Learning for Efficient Reasoning", arXiv 2505.18086).

Groups are ranked by correctness ratio; the top `lam` fraction get the efficiency reward, the other groups keep the accuracy reward.
It is the `grpo` method with a built-in reward-shaping step (see grpo_lp.py), so every `grpo` parameter (rollout="hf"/"vllm", ...) works unchanged.

Extra params: lp_alpha (penalty strength, default 0.2), lam (fraction of groups penalised, default 0.2).
The reward function must score a response 1.0 (correct) or 0.0 (wrong). Needs dynamic_sampling=False.
"""
import torch

from ..registry import register_method
from . import grpo as _grpo
from .grpo_lp import _DEFAULTS as _LP_DEFAULTS, _OVERRIDABLE, _run, efficiency_reward


def shape_grpo_lambda(correct, lengths, params):
    """GRPO-lambda: rank the groups of the batch by correctness ratio; the top `lam` fraction get the efficiency reward,
    all other groups keep the accuracy reward. Ties (many groups are 100% correct) are broken at random, seeded by the batch."""
    P = correct.shape[0]
    k = int(round(params["lam"] * P))
    ratio = correct.mean(dim=1)
    if k == 0:
        return correct, {"efficiency_groups": 0}
    g = torch.Generator(device="cpu").manual_seed(int(params.get("seed", 0)) + int(correct.sum().item()))
    order = torch.argsort(ratio.cpu() + 1e-3 * torch.rand(P, generator=g), descending=True)   # noise < 1/G: only reorders ties
    top = torch.zeros(P, dtype=torch.bool)
    top[order[:k]] = True
    top = top.to(correct.device)[:, None]
    return torch.where(top, efficiency_reward(correct, lengths, params["lp_alpha"]), correct), {"efficiency_groups": k}


_DEFAULTS = {**_LP_DEFAULTS, "lam": 0.2}


@register_method("grpo_lambda", defaults=_DEFAULTS, smoke=_grpo.SMOKE, needs=["prompt", "reward"], overridable=_OVERRIDABLE,
                 description="GRPO-lambda: length penalty only on the top-lambda groups of each batch (params lam, lp_alpha); accuracy reward elsewhere.")
def grpo_lambda(ctx):
    return _run(ctx, shape_grpo_lambda)
