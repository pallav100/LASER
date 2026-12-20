"""GRPO+LP: GRPO with a length penalty on correct responses, in every group.

It is the `grpo` method with a built-in reward shaping, so every `grpo` parameter (rollout="hf"/"vllm", steps, group_size, ...) works unchanged.
A response counts as correct when its reward is above `correct_above`. A correct response is rewarded 1 - lp_alpha * sigmoid(z), where z is
its length standardised over the correct responses of its group; a wrong one gets 0. Shorter correct answers therefore score higher.

Params (on top of grpo's):
  lp_alpha         penalty strength, 0 = no penalty                                                 default 0.2
  correct_above    reward threshold for "correct"                                                   default 0.5 (a 0/1 reward)
  lp_min_correct   a group needs at least this many correct responses to be penalised (the
                   length spread is measured over them)                                             default 2
Needs dynamic_sampling=False: the shaping works on the whole batch.

The shaping functions are plain tensor functions, usable and testable without a GPU:
    shape(rewards[P, G], lengths[P, G], params) -> (rewards[P, G], info)
    lengths: completion tokens per response (the stop token counts)
"""
from dataclasses import replace

import torch

from ..registry import METHODS, register_method
from . import grpo as _grpo


def efficiency_reward(rewards, lengths, alpha, correct_above=0.5, min_correct=2):
    """Per group: correct -> 1 - alpha * sigmoid((L - mean_correct) / std_correct), wrong -> 0.
    mean and std are over the correct responses of the same group; a group with fewer than `min_correct` correct responses gets no penalty."""
    ok = rewards > correct_above
    n = ok.sum(dim=1, keepdim=True).float()
    mean = (lengths * ok).sum(dim=1, keepdim=True) / n.clamp(min=1)
    var = (((lengths - mean) ** 2) * ok).sum(dim=1, keepdim=True) / (n - 1).clamp(min=1)
    z = (lengths - mean) / (var.sqrt() + 1e-6)
    penalty = torch.where(n >= min_correct, alpha * torch.sigmoid(z), torch.zeros_like(z))
    return torch.where(ok, 1.0 - penalty, torch.zeros_like(rewards))


def _efficiency(rewards, lengths, params):
    return efficiency_reward(rewards, lengths, params["lp_alpha"], params.get("correct_above", 0.5), params.get("lp_min_correct", 2))


def shape_plain(rewards, lengths, params):
    """No shaping: the reward as it is."""
    return rewards, {}


def shape_lp(rewards, lengths, params):
    """The length-penalised reward for every group, from step 0."""
    return _efficiency(rewards, lengths, params), {"efficiency_groups": rewards.shape[0]}


_DEFAULTS = {**_grpo.DEFAULTS, "lp_alpha": 0.2, "correct_above": 0.5, "lp_min_correct": 2, "dynamic_sampling": False}
_OVERRIDABLE = METHODS.meta["grpo"]["overridable"]


def _run(ctx, shaper):
    if ctx.reward_shaping:
        raise SystemExit("this method already shapes the reward; use method='grpo' with reward_shaping=fn for a custom shaping")
    return _grpo.grpo(replace(ctx, reward_shaping=shaper))


@register_method("grpo_lp", defaults=_DEFAULTS, smoke=_grpo.SMOKE, needs=["prompt", "reward"], overridable=_OVERRIDABLE,
                 description="GRPO with a length penalty on the correct responses of every group (params lp_alpha, correct_above, lp_min_correct).")
def grpo_lp(ctx):
    return _run(ctx, shape_lp)
