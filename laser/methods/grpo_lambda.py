"""GRPO-λ: GRPO whose length penalty (see grpo_lp.py) is applied only to the top `lam` fraction of the groups of each batch.

Groups are ranked by the share of correct responses; the top `lam` fraction get the length-penalised reward, the other groups keep their reward.
It is the `grpo` method with a built-in reward shaping, so every `grpo` parameter (rollout="hf"/"vllm", ...) works unchanged.

Params (on top of grpo_lp's lp_alpha, correct_above, lp_min_correct):
  lam              fraction of groups penalised per batch, 0 = plain GRPO, 1 = GRPO+LP             default 0.2
  lam_tie_break    "random": groups with the same correct share are ordered at random (seeded by the batch);
                   "first": in batch order                                                          default "random"
Needs dynamic_sampling=False: the shaping works on the whole batch.
"""
import torch

from ..registry import register_method
from . import grpo as _grpo
from .grpo_lp import _DEFAULTS as _LP_DEFAULTS, _OVERRIDABLE, _efficiency, _run


def shape_grpo_lambda(rewards, lengths, params):
    """Rank the groups of the batch by their share of correct responses; the top `lam` fraction get the length-penalised reward,
    all other groups keep their reward."""
    P = rewards.shape[0]
    k = int(round(params["lam"] * P))
    if k == 0:
        return rewards, {"efficiency_groups": 0}
    ratio = (rewards > params.get("correct_above", 0.5)).float().mean(dim=1).cpu()
    if params.get("lam_tie_break", "random") == "random":
        g = torch.Generator(device="cpu").manual_seed(int(params.get("seed", 0)) + int(rewards.sum().item()))
        ratio = ratio + 1e-3 * torch.rand(P, generator=g)       # noise < 1/G: only reorders ties
    order = torch.argsort(ratio, descending=True, stable=True)
    top = torch.zeros(P, dtype=torch.bool)
    top[order[:k]] = True
    top = top.to(rewards.device)[:, None]
    return torch.where(top, _efficiency(rewards, lengths, params), rewards), {"efficiency_groups": k}


_DEFAULTS = {**_LP_DEFAULTS, "lam": 0.2, "lam_tie_break": "random"}


@register_method("grpo_lambda", defaults=_DEFAULTS, smoke=_grpo.SMOKE, needs=["prompt", "reward"], overridable=_OVERRIDABLE,
                 description="GRPO with the length penalty only on the top-λ groups of each batch, ranked by correct share (params lam, lp_alpha, correct_above).")
def grpo_lambda(ctx):
    return _run(ctx, shape_grpo_lambda)
