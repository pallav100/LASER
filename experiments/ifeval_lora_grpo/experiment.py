"""Experiment 1 (the original Colab pipeline): Qwen2.5-1.5B -> LoRA SFT -> GRPO, benchmarked on IFEval.

An experiment declares Hugging Face links and names, and the training stages with their parameters.
Loading, inference and evaluation are the framework's fixed pipeline. You may add: a data cleanup
function (`clean=`), a new training algorithm (@register_method) or a reward (@register_reward).
To run it as a Colab cell:  from laser import runner; runner.run_experiment(runner.load_experiment("ifeval_lora_grpo"))
"""
from laser import DatasetSpec, EvalSpec, Experiment, Stage
from experiments.ifeval_lora_grpo.eval import ifeval, ifeval_evaluator  # noqa: F401  (registers the ifeval_strict reward, the row formats and the ifeval evaluator; Google's checkers are in eval/ifeval_scorer/)

like_data = DatasetSpec(
    repo_id="HuggingFaceH4/ifeval-like-data",
    files=["data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"],
    name="ifeval_like_data",
    format="ifeval_like",
)

experiment = Experiment(
    name="ifeval_lora_grpo",
    title="Instruction Following: LoRA SFT + GRPO",
    description="LoRA SFT then GRPO against the official IFEval checker, scored on the 541 IFEval prompts.",
    hf_repo="pollis/Qwen-2.5_1.5B_Lora",      # checkpoints and evaluations of every stage; a run restores what is already there
    tags=["sft", "rl", "verifiable-reward", "instruction-following"],
    base_model="Qwen/Qwen2.5-1.5B",
    requirements=["absl-py", "nltk", "langdetect", "immutabledict"],      # what Google's checker in eval/ifeval_scorer/ imports
    stages=[
        Stage("lora", "lora_sft", title="LoRA SFT (cold start)", dataset=like_data, params=dict(epochs=2, lr=1e-4, rank=16, max_len=2048),
              description="Fine-tune LoRA adapters on instruction-following examples.",
              push_to=None),                         # e.g. "your-hf-user/Qwen-2.5_1.5B_Lora" to upload the checkpoint
        Stage("grpo", "grpo", title="GRPO on the IFEval checker", dataset=like_data, reward="ifeval_strict",
              description="Sample answers and train on the IFEval checker's score.",
              reward_params=dict(mode="blend", all_weight=0.5),     # share of instructions followed + bonus for following all of them
              params=dict(steps=80, prompts_per_step=16, group_size=4, lr=1e-4, beta=0.01,
                          max_new_tokens=512, max_prompt_tokens=300, temperature=1.0, micro_batch_size=2,
                          rank=16, alpha=32, num_iterations=1, clip_eps=0.2,
                          dynamic_sampling=True, lookup_prompts=24, max_chunks=3, data_fraction=1.0)),
    ],
    eval=EvalSpec(
        dataset=DatasetSpec(repo_id="google/IFEval", files="ifeval_input_data.jsonl", name="ifeval", format="ifeval_benchmark"),
        evaluator="ifeval", max_new_tokens=2048,
    ),
)
