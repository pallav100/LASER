"""Training methods. Each is `@register_method(name, defaults=..., smoke=...)` over `fn(ctx) -> dict`.
A method that applies a reward shaping passed in by the experiment registers with reward_shaping=True.

The runner hands a method a StageContext and expects a trained, merged checkpoint in ctx.out_dir
(use laser.models.save_merged) and a JSON-able dict back (e.g. {"train_seconds": .., "history": [..]}).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class StageContext:
    model_path: str                    # the checkpoint to start from (never modified)
    out_dir: str                       # where to write the new checkpoint
    records: list                      # training records (standard format, see spec.py)
    params: dict                       # method defaults + stage params + CLI overrides
    seed: int = 0
    reward: Optional[Callable] = None  # reward(record, response) -> float, with reward_params already bound
    overrides: dict = None             # Stage.overrides: functions replacing the parts the method lists as `overridable`
    reward_shaping: Optional[Callable] = None   # Stage.reward_shaping: fn(rewards[P, G], lengths[P, G], params) -> rewards or (rewards, info), for methods that accept it


from . import dpo, grpo, lora_sft  # noqa: E402,F401
from . import grpo_lambda, grpo_lp  # noqa: E402,F401  (register the built-in methods)
