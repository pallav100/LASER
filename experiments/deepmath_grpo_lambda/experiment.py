"""GRPO-lambda for efficient reasoning (Dai, Liu, Si: "Stable Reinforcement Learning for Efficient Reasoning", arXiv 2505.18086).

One base model (Qwen3-1.7B, thinking mode), two arms trained with identical settings, evaluated on MATH-500 and AIME 2024:
  lp           length-penalty reward on every group                  (shortens, then collapses)
  grpo_lambda  length penalty only on the top-lambda groups of each batch, accuracy reward on the rest
Design, choices and the engine changes it relies on: EXPERIMENT_README.md.
"""
import random

from laser import DatasetSpec, EvalSpec, Experiment, Stage
from experiments.deepmath_grpo_lambda.eval import math_verify  # noqa: F401  (registers the math_verify reward and the chat formatters)
from experiments.deepmath_grpo_lambda.data_sampling.pre_filter import make_prefilter


def keep_trainable(records):
    """Data cleanup: DeepMath difficulty 3-5 (4,741 problems in the two shards; easier than the paper's range so more groups carry signal under the shorter token cap), short checkable answers, fixed shuffle."""
    keep = [r for r in records if 3.0 <= r["meta"]["difficulty"] <= 5.0 and 0 < len(str(r["meta"]["answer"])) <= 40]
    random.Random(0).shuffle(keep)
    return keep


deepmath = DatasetSpec(repo_id="zwhe99/DeepMath-103K", name="deepmath", format="deepmath_chat", clean=keep_trainable,      # no limit: the whole difficulty 3-5 pool (4,741) is the candidate set for the pre-filter
                       files=["data/train-00000-of-00010.parquet", "data/train-00001-of-00010.parquet"])

benchmarks = [          # each benchmark has its own response cap: MATH-500 shows overthinking under a 4k cap, AIME 2024 runs with the model's full 32k context
    DatasetSpec(repo_id="HuggingFaceH4/MATH-500", files="test.jsonl", name="math500", format="math500_chat", max_new_tokens=4096, max_model_len=5120),
    DatasetSpec(repo_id="HuggingFaceH4/aime_2024", files="data/train-00000-of-00001.parquet", name="aime24", format="math500_chat", max_new_tokens=32000, max_model_len=32768),
]

screen = make_prefilter(samples=4)      # keep a prompt only if >= 1 of 4 base-model responses scores != 0, balanced across difficulty levels (see data_sampling/pre_filter.py)

# identical for both arms (the lp1 run's settings): only the reward shaping differs
COMMON = dict(steps=40, prompts_per_step=16, group_size=6, max_new_tokens=4096, max_prompt_tokens=400,
              temperature=0.85, top_p=1.0, beta=0.0, lr=2.5e-5, rank=32, alpha=64, warmup_steps=4,
              loss_type="grpo", dynamic_sampling=False, num_iterations=1, micro_batch_size=4,      # 4: at 4,096 tokens a micro-batch of 8 would not fit next to vLLM on 40 GB
              rollout="vllm", vllm_gpu_memory=0.45, vllm_max_model_len=4700,
              gradient_checkpointing=True, sort_by_length=True)

experiment = Experiment(
    name="deepmath_grpo_lambda",
    title="Efficient Reasoning: GRPO+LP vs GRPO-λ (Qwen3-1.7B)",
    description=("A length penalty on every prompt shortens reasoning but can collapse accuracy. Does applying it only to the top-λ groups of each batch (GRPO-λ) avoid that? "
                 "Evaluate the base model, train GRPO+LP and GRPO-λ (40 steps each, same settings), save each checkpoint and its MATH-500 / AIME 2024 evaluation to Hugging Face. Single A100."),
    hf_repo="pollis/Qwen3-1.7B-GRPO-DeepMath",
    tags=["rl", "reasoning", "length-penalty", "math", "grpo-lambda"],
    base_model="Qwen/Qwen3-1.7B",
    requirements=["math-verify[antlr4_13_2]"],
    stages=[
        Stage("lp", "grpo_lp", title="GRPO + length penalty", dataset=deepmath, reward="math_verify", start_from="base",
              description="GRPO with a length penalty on the correct answers of every group.",
              params={**COMMON, "lp_alpha": 0.2}, before=screen),
        Stage("grpo_lambda", "grpo_lambda", title="GRPO-λ", dataset=deepmath, reward="math_verify", start_from="base",
              description="GRPO with the length penalty only on the top-λ groups of each batch.",
              params={**COMMON, "lp_alpha": 0.2, "lam": 0.2}, before=screen),
    ],
    eval=EvalSpec(dataset=benchmarks, evaluator="reward_mean", params=dict(reward="math_verify"),
                  max_new_tokens=4096, max_model_len=5120, before_training=True,      # the base model is scored too
                  sampling=dict(temperature=0.6, top_p=0.95, top_k=20)),      # token usage (avg_tokens, truncation_rate, compression_ratio) is measured by laser in every evaluation
)
