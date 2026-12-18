"""GRPO+LP: GRPO with the efficiency (length-penalty) reward on EVERY group (Dai, Liu, Si: "Stable Reinforcement Learning for Efficient Reasoning", arXiv 2505.18086).

It is the `grpo` method with a built-in reward-shaping step, so every `grpo` parameter (rollout="hf"/"vllm", steps, group_size, ...) works unchanged.
Shortens reasoning, but can collapse accuracy: the baseline that `grpo_lambda` is compared against.

Extra param: lp_alpha (penalty strength, default 0.2). The reward function must score a response 1.0 (correct) or 0.0 (wrong).
Needs dynamic_sampling=False (shaping works on the whole batch).

The shaping functions are plain tensor functions, usable and testable without a GPU:
    shape(correct[P, G], lengths[P, G], params) -> (rewards[P, G], info)
    correct: 1.0 / 0.0 per sampled response      lengths: completion tokens per response (the stop token counts)
"""
from dataclasses import replace

import torch

from ..registry import METHODS, register_method
from . import grpo as _grpo


def efficiency_reward(correct, lengths, alpha):
    """Paper Eq. 1, per group: correct -> 1 - alpha * sigmoid((L - mean_correct) / std_correct), wrong -> 0.
    mean and std are over the correct responses of the same group; a group with fewer than 2 correct responses gets no penalty."""
    ok = correct > 0.5
    n = ok.sum(dim=1, keepdim=True).float()
    mean = (lengths * ok).sum(dim=1, keepdim=True) / n.clamp(min=1)
    var = (((lengths - mean) ** 2) * ok).sum(dim=1, keepdim=True) / (n - 1).clamp(min=1)
    z = (lengths - mean) / (var.sqrt() + 1e-6)
    penalty = torch.where(n >= 2, alpha * torch.sigmoid(z), torch.zeros_like(z))
    return torch.where(ok, 1.0 - penalty, torch.zeros_like(correct))


def shape_plain(correct, lengths, params):
    """GRPO: the 0/1 accuracy reward only (paper Eq. 2)."""
    return correct, {}


def shape_lp(correct, lengths, params):
    """GRPO+LP: the efficiency reward for EVERY group, from step 0 (the collapsing baseline)."""
    return efficiency_reward(correct, lengths, params["lp_alpha"]), {"efficiency_groups": correct.shape[0]}


_DEFAULTS = {**_grpo.DEFAULTS, "lp_alpha": 0.2, "dynamic_sampling": False}
_OVERRIDABLE = {k: v for k, v in METHODS.meta["grpo"]["overridable"].items() if k != "shape_rewards"}   # the shaping is the method itself


def _run(ctx, shaper):
    if (ctx.overrides or {}).get("shape_rewards"):
        raise SystemExit("this method already shapes the reward; use method='grpo' with overrides={'shape_rewards': fn} for a custom shaping")
    return _grpo.grpo(replace(ctx, overrides={**(ctx.overrides or {}), "shape_rewards": shaper}))


@register_method("grpo_lp", defaults=_DEFAULTS, smoke=_grpo.SMOKE, needs=["prompt", "reward"], overridable=_OVERRIDABLE,
                 description="GRPO+LP: length penalty on every group (param lp_alpha). The baseline GRPO-lambda is compared against.")
def grpo_lp(ctx):
    return _run(ctx, shape_lp)
