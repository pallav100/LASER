# Instruction following with LoRA SFT and GRPO on IFEval

> **Result in one line:** strict prompt-level accuracy on IFEval rose from **22.0% to 39.4%** (+17.4 points) and loose prompt-level from **24.0% to 45.7%** (+21.7 points), through LoRA SFT followed by GRPO.
> **Status:** complete. One seed, one 80-step GRPO run.

## 1. Objective

Align the pretrained **Qwen2.5-1.5B** base model to follow verifiable, instruction-based constraints more reliably.
The constraints cover length, formatting, keywords, casing, punctuation and language.
The post-training pipeline must be cheap enough to run on a 16 GB GPU.

**Pipeline:** pretrained checkpoint → LoRA SFT → GRPO → IFEval benchmark.

## 2. Setup

### Models and data

| Item | Choice |
|---|---|
| Base model | [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B), no instruction tuning |
| Train data | [HuggingFaceH4/ifeval-like-data](https://huggingface.co/datasets/HuggingFaceH4/ifeval-like-data), prompts with IFEval-style verifiable constraints |
| Benchmark | IFEval, 541 prompts, greedy decoding, up to 2048 new tokens |
| Metrics | prompt-level and instruction-level accuracy (strict and loose), compositional decay |

### Stages

| Stage | Method | Reward | Starts from |
|---|---|---|---|
| `lora_sft` | LoRA SFT, rank 16, alpha 32, 2 epochs, lr 1e-4, sequences up to 2048 tokens | none (token-level NLL) | base |
| `grpo` | GRPO on the same prompts | blend reward (section 4) | SFT adapter |

### Key hyperparameters (GRPO, final run)

| Setting | Value |
|---|---|
| Steps | 80 |
| Prompts per step × group size | 16 × 4 samples (64 rollouts per step) |
| Sampling | temperature 1.0, max 512 new tokens |
| Optimizer | AdamW on LoRA parameters, lr 1e-4, micro-batch 2 |
| KL coefficient β | 0.01 (reverse-KL penalty against the SFT reference policy) |
| Policy updates per rollout | 1 (PPO-style clipping with ε = 0.2 is implemented but inactive in the on-policy case) |
| Advantage | group-relative, std-normalized |
| Prompt filtering | prompts over 300 tokens dropped; zero-variance groups dropped and refilled (below) |
| Reward | blend reward (below) |

### Hardware and time

Everything runs on one Google Colab **NVIDIA T4 (16 GB VRAM)** in float16. Rollouts use Hugging Face `generate`, training updates only the LoRA parameters, and benchmark inference uses vLLM. Memory is kept within the 16 GB budget by the adapter-only training, the adapter-disable trick for the reference pass, a micro-batch of 2 and by dropping prompts longer than 300 tokens from RL training. The GRPO run peaked at about 11.5 GB.

## 3. Methodology

We follow a standard three-stage post-training recipe. A pretrained checkpoint is adapted with supervised fine-tuning, refined with reinforcement learning from a verifiable reward, and evaluated on a held-out benchmark with a deterministic scorer.

### Problem formulation

Let a prompt x consist of a task description and a set of k verifiable instructions {c₁, …, c_k} (for example "at least 300 words", "no commas", "wrap the answer in double quotes"). A policy π_θ(y | x) generates a response y. Each instruction cᵢ has a deterministic checker that returns 1 if y satisfies it and 0 otherwise. The goal is to maximize the probability that y satisfies **all** k instructions of a prompt, the prompt-level criterion used by IFEval.

### Stage 1: supervised fine-tuning with LoRA

The base model is adapted by minimizing the token-level negative log-likelihood of reference responses given the prompt, on [HuggingFaceH4/ifeval-like-data](https://huggingface.co/datasets/HuggingFaceH4/ifeval-like-data), a dataset of prompts with IFEval-style verifiable constraints and the metadata needed to check them. Only low-rank adapters are trained: rank r = 16, scaling α = 32, with the base weights frozen. Training runs for 2 epochs with learning rate 1e-4 on sequences of up to 2048 tokens. The resulting model is published as [pollis/Qwen-2.5_1.5B_Lora](https://huggingface.co/pollis/Qwen-2.5_1.5B_Lora) and is the initial policy π_init and reference policy π_ref for Stage 2.

### Stage 2: reinforcement learning with GRPO

Starting from π_init, the policy is optimized with Group Relative Policy Optimization on the prompts of the same dataset. At every step:

1. **Rollout.** For each of N sampled prompts, G responses {y₁, …, y_G} are drawn from the current policy at temperature 1.0 (up to 512 new tokens).
2. **Verifiable reward.** Each response is scored by Google's official IFEval strict checker, giving a reward rᵢ ∈ [0, 1] (see the blend reward under *Design decisions*).
3. **Group-relative advantage.** Rewards are standardized within each prompt's group, with no learned value function:

   `Âᵢ = (rᵢ − mean(r₁..r_G)) / std(r₁..r_G)`

4. **Policy update.** The policy minimizes a clipped policy-gradient surrogate with a KL penalty to the reference policy:

   `L(θ) = −E[ min( ρᵢ·Âᵢ , clip(ρᵢ, 1−ε, 1+ε)·Âᵢ ) ] + β · KL(π_θ ‖ π_ref)`,  with ρᵢ = π_θ(yᵢ|x) / π_old(yᵢ|x)

   Here ε = 0.2 and β = 0.01. The loss is averaged over the tokens of each sequence. With a single gradient update per rollout, π_θ = π_old at update time, so ρᵢ = 1 and the clipping term is inactive (the logged clipped fraction is 0%).
5. **Reference policy.** π_ref is the SFT model. It is obtained from the same weights by disabling the LoRA adapter during a forward pass, so no second copy of the model is held in memory.

The final model is published as [pollis/Qwen-2.5_1.5B_GRPO](https://huggingface.co/pollis/Qwen-2.5_1.5B_GRPO).

### Evaluation protocol

All checkpoints are evaluated on the 541 prompts of IFEval with greedy decoding and up to 2048 new tokens, using the same inference code, so differences come from the weights alone. Responses are scored with Google's official rule-based IFEval checker in two modes: **strict** (the raw response) and **loose** (the checker is retried after removing common artifacts such as a leading or trailing line and markdown markers). We report prompt-level accuracy, instruction-level accuracy and compositional decay (defined under *Design decisions*). Paired comparisons between checkpoints use the McNemar test on per-prompt outcomes.

## 4. Design decisions

**Novel decisions made**

- ✅ **No judge model.** Google's rule-based checker is both the reward and the benchmark.
- 🎚️ **Blend reward.** Half credit for the share of instructions followed, half for following all of them.
- 🗑️ **No wasted rollouts.** Prompts where every sample scores the same are dropped and refilled.
- 📉 **A new metric, compositional decay.** It shows how accuracy falls as constraints are stacked.
- 🧠 **No second model.** The reference policy is the same weights with the LoRA adapter switched off.
- 💾 **Fits a T4.** The GRPO run peaked at about 11.5 GB.

### Rule-based verifier instead of an LLM judge

Evaluation and the RL reward both use **Google's official IFEval checker**, a deterministic, regex- and rule-based scorer, instead of an LLM-as-a-judge.

- **Cost.** A judge model has to be run on every rollout. GRPO scores 64 samples per step, so a judge would add a second model's inference to every training step and would not fit alongside the policy in 16 GB.
- **Simplicity.** There is no judge model, prompt template or serving stack to build, calibrate or maintain.
- **Reliability.** A verifier gives an exact, reproducible score. An LLM judge adds noise, a bias towards length and style, and judge drift. With a noisy reward the policy can learn to exploit the judge's quirks instead of following the instruction.
- **Fit for the task.** The constraints are objectively checkable (word counts, required keywords, casing, bullet counts, language). That is the setting of reinforcement learning with verifiable rewards (RLVR), where a programmatic reward is both cheapest and most accurate.
- **Comparability.** The official scorer matches the published IFEval protocol, so the numbers are comparable to other reported results.

### A new metric added to evaluation and benchmarking: Compositional decay

**Compositional decay** reports how well a model handle dense and multi-constraint instructions. It's a strict prompt-level accuracy as a function of the number of *different instruction kinds* a prompt combines (1, 2 or 3). A prompt passes only if every kind is followed as well every occurrence is followed. Simple prompt-level accuracy hides how performance changes with prompt complexity.

### Why LoRA SFT first

- **Cold start.** The pretrained base model is a plain next-token predictor and follows only 22% of prompts. With a base policy this weak, many GRPO groups would have all-zero reward and no learning signal, and the policy would start far from a format where responses can be parsed and scored.
- **Memory.** Low-rank adapters (r = 16) train a small fraction of the parameters, so gradients and optimizer state fit in 16 GB at 2048-token sequences, with no full fine-tune.
- **Stable anchor.** The SFT adapter gives a strong reference policy for GRPO's KL penalty.

### Why GRPO

- **Critic-free.** GRPO estimates advantages from the reward statistics of a group of samples drawn for the same prompt, so it needs no value network. PPO would need a critic of comparable size, which does not fit on a T4.
- **Matches a verifiable reward.** The IFEval checker gives a scalar reward per response, and group-relative normalization turns it into a stable advantage signal.
- **Goes past imitation.** SFT only imitates reference responses. GRPO optimizes the checker's outcome directly, so the policy is pushed towards responses that satisfy the constraints, including ones the SFT data did not demonstrate.

### Introduced a different reward ranking scheme

- **Blend reward for prompt-level completion.** The default reward is the *fraction of instructions followed* in a prompt (instruction-level). That reward gives partial credit for satisfying some sub-tasks and does not separate a response that satisfies all instructions from one that satisfies most. The benchmark's headline metric is prompt-level, where every instruction must be followed. The reward therefore adds a second term:

   `reward = 0.5 · (fraction of instructions followed) + 0.5 · 1[all instructions followed]`

   The fraction term keeps a dense learning signal for partial progress, and the all-followed term pushes the policy towards full prompt-level completion. The reward stays in [0, 1].

### Saving compute by dropping flat data samples in GRPO
- **Dropping zero-variance (flat) groups with lookup refill.** In GRPO, a prompt whose samples all get the same reward has zero group-relative advantage and contributes no gradient. After sampling, these flat groups are dropped. This makes each step of training worth the compute. This ensures updates then trains only on prompts with reward spread.

## 5. Results

IFEval, 541 prompts, greedy decoding, max 2048 new tokens. All values in %.

| Metric | Pretrained | + LoRA SFT | + GRPO |
|---|---|---|---|
| **Prompt-level, strict** | 22.0 | 35.7 | **39.4** |
| **Prompt-level, loose** | 24.0 | 39.4 | **45.7** |
| **Instruction-level, strict** | 31.9 | 48.2 | **52.5** |
| **Instruction-level, loose** | 33.8 | 52.0 | **57.4** |
| **Compositional decay (strict), 1 kind** (312 prompts) | 32.7 | 50.0 | **51.9** |
| **Compositional decay (strict), 2 kinds** (182 prompts) | 9.3 | 18.7 | **23.6** |
| **Compositional decay (strict), 3 kinds** (47 prompts) | 0.0 | 6.4 | **17.0** |

**Reading the results**

- **Pretrained → final:** +17.4 points strict and +21.7 points loose at the prompt level.
- **LoRA SFT** gives most of the gain (+13.7 points strict prompt-level), by teaching the base model the instruction-following format.
- **GRPO** adds +3.7 points strict and +6.3 points loose over the SFT starting point. The loose gain is significant (paired McNemar test, p = 0.004). The strict gain is borderline (p = 0.085).
- **Compositional decay:** all models degrade as more instruction kinds are combined. GRPO's gain over SFT grows with prompt complexity (+1.9, +4.9 and +10.6 points for 1, 2 and 3 kinds), as expected from a reward that credits full prompt-level completion. The 3-kind bucket has only 47 prompts, so that gain is noisy.

## 6. Limitations and next steps

- The results are from a single seed and a single 80-step run on one small model.
- Rollouts are capped at 512 new tokens, while benchmarking allows 2048.
- Next: multiple seeds, longer GRPO runs, and a rollout cap that matches the 2048-token benchmark.

## 7. Reproduce

- **Reference run:** `results.json` holds the published metrics and `notebook.ipynb` the same setup as a laser notebook (generated from this experiment, like DeepMath's). `original_notebook.ipynb` is the notebook the run was first trained with, before laser. The UI shows the metrics and the laser notebook. Its repo holds the run's evals and checkpoints in the layout laser restores from (`base/eval`, `<stage>/eval`, `<stage>/checkpoint`). The notebooks use the author's Hugging Face repo, so they are not re-runnable. To reproduce, run on Colab with your own repo: `--set hf_repo=<your-user>/<name>`.
- **Colab, from the UI:** press **Run on Colab** for `ifeval_lora_grpo`, or `python run.py colab ifeval_lora_grpo`. A free T4 is enough.
- **Hand-run notebook:** `python run.py colab ifeval_lora_grpo --notebook-only --run_id run1`, then follow the steps in `laser/README.md`.
- **Own GPU:** `python run.py run ifeval_lora_grpo` (add `--smoke` for a quick check).
- **Experiment files** (this folder): `experiment.py` (stages and evaluation); `eval/` (the evaluation logic: `ifeval.py` with the `ifeval_strict` reward and row formats, `ifeval_evaluator.py` with the benchmark evaluator, `ifeval_scorer/` with Google's official checkers); `notebook.ipynb` (the laser notebook of the reference run), `original_notebook.ipynb` (the run's notebook before laser) and `results.json` (its published metrics).
- **Results:** `python run.py compare ifeval_lora_grpo` prints every run and stage with paired tests. Runs are stored in `training_runs/ifeval_lora_grpo/<run_id>/`.

## 8. References

- Zhou et al. *Instruction-Following Evaluation for Large Language Models* (IFEval), [arXiv 2311.07911](https://arxiv.org/abs/2311.07911).
- Shao et al. *DeepSeekMath* (GRPO), [arXiv 2402.03300](https://arxiv.org/abs/2402.03300).
- SFT adapter: [pollis/Qwen-2.5_1.5B_Lora](https://huggingface.co/pollis/Qwen-2.5_1.5B_Lora). GRPO model: [pollis/Qwen-2.5_1.5B_GRPO](https://huggingface.co/pollis/Qwen-2.5_1.5B_GRPO).
