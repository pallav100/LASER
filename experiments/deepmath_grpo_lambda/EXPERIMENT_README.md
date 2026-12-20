# Efficient reasoning with GRPO-λ: length penalty without accuracy collapse

> **Result in one line:** a length penalty on every group (`lp`, 40 steps) cut Qwen3-1.7B's MATH-500 output from 3,170 to 1,529 tokens (-52%) and raised accuracy from 0.562 to 0.808. The paper's collapse did not reproduce.
> **Status:** partial. The `lp` arm is trained and evaluated on MATH-500. The `grpo_lambda` arm is implemented, not yet evaluated. Plain `grpo` is not run.

## 1. Objective

Reasoning models overthink: they write very long chains of thought for simple questions.
The usual fix adds a length penalty (LP) to the RL reward.
*Stable Reinforcement Learning for Efficient Reasoning* (Dai, Liu, Si, [arXiv 2505.18086](https://arxiv.org/abs/2505.18086)) reports that LP applied to every sample from step 0 makes accuracy collapse abruptly (about 40 steps).
GRPO-λ avoids this by choosing, per batch, which prompt groups get the efficiency reward and which keep the plain accuracy reward.

| Paper (Qwen3-8B, DeepMath-103K) | Reported |
|---|---|
| Vanilla → GRPO+LP (stopped before collapse) | accuracy 81.90 → 81.94, tokens 100% → 55.3% |
| GRPO+LP trained as long as GRPO-λ | accuracy 81.90 → **68.48**, tokens → 10.1% (collapse) |
| GRPO-λ | accuracy 81.90 → **83.42**, tokens → 52.7% |

We test the qualitative claim at 1.7B scale, not the paper's numbers:

1. The base model overthinks: long, often truncated outputs, so accuracy under a token cap is poor.
2. Plain GRPO improves accuracy and barely changes length.
3. GRPO+LP shortens outputs, and accuracy falls (collapse).
4. GRPO-λ shortens outputs by a similar amount without the accuracy drop.

The paper reports one scale, calls its results preliminary, and gives no KL, maximum length, step count or hardware.

## 2. Setup

### Models and data

| Item | Choice |
|---|---|
| Base model | `Qwen/Qwen3-1.7B`, thinking mode, LoRA rank 32 (alpha 64, all linear layers, 34.9M trainable) |
| Train data | `zwhe99/DeepMath-103K`, difficulty 3.0–5.0, answer ≤ 40 characters, then the pre-filter in section 4 (640 prompts, each used once) |
| Benchmarks | MATH-500 (`HuggingFaceH4/MATH-500`), AIME 2024 |
| Eval decoding | temperature 0.6, top-p 0.95, top-k 20, 4,096 new tokens, 1 sample per problem |
| Metrics | accuracy, mean output tokens, truncation rate (hit the cap), compression ratio |

### Stages (all start from the same base checkpoint)

| Stage | Method | Reward for each group | Purpose |
|---|---|---|---|
| `lp` | `grpo_lp` | efficiency reward for **all** groups (paper's GRPO+LP) | reproduce the collapse |
| `grpo_lambda` | `grpo_lambda` | efficiency reward for the **top-λ** groups by correctness ratio, accuracy reward for the rest | the method |
| `grpo` | `grpo` | accuracy reward only | accuracy reference (not yet run) |

All arms share data, seed, learning rate, steps and every other hyperparameter. Only the reward shaping differs.

### Key hyperparameters (run `lp1`)

| | |
|---|---|
| Steps / prompts per step / group size | 40 / 16 / 6 (96 rollouts per step, one weight update per step) |
| Prompts | 640 from the pre-filter, each used exactly once |
| Max new tokens / temperature / top_p | 4096 / 0.85 / 1.0 |
| LR / warmup / clip / grad clip | 2.5e-5 / 4 steps then constant / 0.2 / 1.0 |
| LoRA | rank 32, alpha 64, all linear layers (34.9M trainable) |
| KL | none (`beta=0`, no reference model) |
| Reward | `math_verify` 0/1; correct: `1 - 0.2*sigmoid((L - mean_correct)/std_correct)` over every group; wrong: 0. Groups with <2 correct get no penalty |
| Checkpoints | adapter + optimizer every 5 steps (5 ... 40), merged model at the end |

### Hardware and time

One A100 40 GB, sequential: vLLM generates, rewards are computed on CPU, then LoRA training runs. Generation and training share the GPU but never run at the same time.
`lp1` training took 5,013 s (84 min) for 40 steps. Step time fell from 182 s to 70 s as responses got shorter.

## 3. Methodology

For each prompt group with G samples, sample i has length `L` and correctness `c ∈ {0, 1}`.

- **Efficiency reward** (paper Eq. 1): correct → `1 − α · σ((L − μ_c) / s_c)`, wrong → `0`. `μ_c`, `s_c` are the mean and standard deviation of lengths of the correct samples in that group. α = 0.2. A group with fewer than 2 correct samples gets no penalty.
- **Accuracy reward** (Eq. 2): `c`, checked with `math_verify` (symbolic equivalence).
- **Selection:** rank the groups of a batch by correctness ratio. The top λ (20%) get the efficiency reward, the rest the accuracy reward. `lp` applies the efficiency reward to every group.
- **Advantage:** group-normalised `(r − mean) / (std + 1e-4)`, unchanged. KL is off (`beta = 0`), so there is no reference model.

Where the paper is ambiguous, these are parameters:

1. σ is not defined. We use the logistic sigmoid, which keeps correct rewards in (0.8, 1).
2. Ties in correctness ratio are common (many groups are 8/8). We break them randomly with the experiment seed.
3. All-wrong groups get reward 0 under both schemes and carry no signal, as in GRPO.

Evaluation: each model answers the same prompts with the same decoder. Paired outcomes per problem give a bootstrap confidence interval on the accuracy difference.

## 4. Design decisions

- **Reward shaping as a general hook.** `grpo` takes an optional `reward_shaping(rewards, lengths, params)`, applied before advantages. `grpo_lp` and `grpo_lambda` are generic laser methods built on it; this experiment only sets their params (`lp_alpha`, `lam`). It requires `dynamic_sampling=False`, because shaping is batch-wise.
- **Pluggable rollouts.** `rollout="hf"` or `"vllm"`. The vLLM backend serves the base model with LoRA enabled and loads the current adapter after every optimizer step.
- **LoRA, no KL.** The adapter state fits next to vLLM on one GPU. The paper reports no KL term, and `beta = 0` removes the reference forward pass.
- **Length as a first-class metric.** laser's built-in `token_usage` reports mean tokens, truncation rate and compression ratio in every evaluation, per benchmark, each with its own cap.
- **Solvability pre-filter.** Prompts the base model never solves give no gradient. Each candidate gets 4 base samples at the 4,096 cap, and a prompt survives if at least one scores non-zero.

### Problems met during the runs and the fixes applied

These came up on Colab while running this experiment on one A100 40 GB.

**1. Out of memory in the backward pass.**
- *Problem:* with 4,096-token completions and a micro-batch of 4, training stopped with `CUDA out of memory. Tried to allocate 5.95 GiB` while 26 GB was already allocated. The cause was the full `[batch, tokens, 151,936-vocab]` logits tensor in fp32, about 10 GB at that size.
- *Stopgap:* micro-batch 1. It fit, but a step took about 330 s for 128 rollouts.
- *Fix: chunked log-probs.* The model body returns hidden states; the LM head and log-softmax then run over 512-position slices, and each slice is recomputed in the backward pass instead of being kept (`laser/methods/grpo.py`, `LOGP_CHUNK = 512`).
- *Measured:* values and gradients matched the old code on all 28 LoRA tensors. Peak memory at 2,560 tokens: micro-batch 2, 12.3 → 3.1 GiB; micro-batch 4, 24.5 → 6.1 GiB. Micro-batch 8 ran out of memory before and used 12.1 GiB after. Step time fell from about 330 s to about 140 s, though that run also changed the cap and micro-batch, so it is not a clean A/B. The final run uses micro-batch 4, so the update fits next to vLLM's share at 4,096 tokens.

**2. Almost no learning signal from truncated responses.**
- *Problem:* Qwen3's thinking mode writes long chains of thought. At a 2,560-token cap, 97–100% of responses were cut off, reward was 0.0–0.03 and 0–2 of 16 groups had any signal. At 4,096 with no filtering, reward was 0.08–0.21, only 3–7 of 16 groups had signal and the mean length was 3,950–4,060 tokens. The base model itself is truncated on 44% of MATH-500 at 4,096.
- *Fix:* the cap went back to 4,096 (vLLM `max_model_len` 4,700), and the solvability pre-filter (below) keeps only prompts the base model solves at least once in 4 samples.
- *Measured:* in `lp1`, 11–15 of 16 groups had signal from step 1.

**3. The cost of screening prompts.**
- *Problem:* screening 3,000 prompts × 4 samples at 4,096 tokens was estimated at about 2.5 h on the A100 (13–15 h on a T4).
- *Fix: fp8 KV cache for screening only.* The pre-filter runs the base model in a separate vLLM worker process, one per 600-prompt chunk, with `kv_cache_dtype="fp8"`. If vLLM fails with fp8, the chunk is retried at full precision. Each worker exits after its chunk, so the GPU is free for training (`data_sampling/pre_filter.py`, `laser/inference/vllm_worker.py`).
- *Measured:* the fp8 cache held 1.9× more tokens. Screening ran at about 6,300–7,000 tokens/s, 22–25 min per chunk and 113 min in all. The full-precision retry never fired. No screening was run without fp8, so the speedup itself is not measured.
- *Open:* in the in-process training sampler the fp8 setting did not reach the engine, and the cause was not found. fp8 is therefore used only in the pre-filter.

**4. A Colab VM recycled mid-run.**
- *Problem:* the first training run was lost at step 7 of 40: the reconnect gave a new VM with no GPU and an empty disk. A long blocking monitor cell was the suspected trigger.
- *Fix:* the LoRA adapter, optimizer state and a `latest.json` are saved every 5 steps; a resume restores them and replays the prompt order. A background thread pushes checkpoints, logs and the pre-filter cache to the Hugging Face repo every 2 minutes, and a write/read/delete check on the repo runs before any GPU time. Monitor cells poll for under 2 minutes. This logic lives in the notebook's cells, not in laser's methods.

**5. Every reward was 0 when training ran in a notebook thread.**
- *Problem:* in the GRPO-λ run, step 1 logged `reward 0.000 | signal 0/16`. Math-Verify's `parse` uses `signal.alarm()`, which raises off the main thread; the reward caught the error and scored every answer as wrong.
- *Fix:* off the main thread, `parse` and `verify` are called with their timeouts disabled (`eval/math_verify.py`). After a restart, step 1 was healthy.

**6. vLLM and LoRA training on one GPU.**
- *Choice, not a failure:* the vLLM rollout engine is created before the training model and takes 0.45 of the GPU (about 13 GiB of KV cache, roughly 38–40 concurrent sequences at 3,100 tokens). After each optimizer step the new adapter is saved and loaded into vLLM as a new LoRA request. vLLM's sleep mode was considered and not used. Between training and evaluation the GPU is handed over in the same process; after the handoff 37.9 of 39 GiB was free.

### Pre-filter

- Candidates: DeepMath difficulty 3.0-5.0, answer <= 40 chars: 4,741 problems. Screened with the base model, 4 samples each, 4096 cap, fp8 KV cache (no fallback needed). A prompt survives if at least one sample scores != 0.
- Screened 3,000 prompts in about 113 min (~27 prompts/min, 5 chunks of 600, ~22-25 min each). Survivors: 793 (26%).
- Non-zero samples per screened prompt (0..4): 2207, 292, 186, 153, 162.
- Per-chunk pass rate by difficulty ran 17-46%, with no clear gradient by level (3.0: 17-46%, 4.0: 22-31%, 5.0: 24-27%). Lower than my pre-run guess of 50-70% at the easy levels.
- Selected 640 with quotas proportional to the pool: 3.0: 31, 3.5: 41, 4.0: 97, 4.5: 129, 5.0: 342. Every quota was met exactly.
- Files in the repo: `progress/prefilter.json` (scores for the 3,000), `prefilter_selected.json` (the 640), `prefilter_selected_all_survivors.json` (all 793 with `correct_of_4` and `in_training_set`).

## 5. Results

### MATH-500, `lp1` against base

MATH-500 (500 problems), 4096-token cap, temperature 0.6, top_p 0.95, top_k 20, one sample per problem. Base and `lp1` were evaluated on the same VM (A100 40GB), the same vLLM engine path and the same prompts:

| | Accuracy | Avg tokens | Truncated (hit 4096) |
|---|---|---|---|
| Base Qwen3-1.7B | 0.562 | 3,170 | 0.436 |
| `lp1` after 40 steps | **0.808** | **1,529** | 0.076 |

(An earlier base measurement on a different VM gave 0.556 / 3,182 / 0.444, so the base number reproduces.)

- Length: 52% shorter on average. Accuracy: +24.6 points (paired bootstrap 95% CI +20.4 to +28.8). **The paper's accuracy collapse was not reproduced in 40 steps.**
- Paired outcome per problem: both right 270, only `lp1` right 134, only base right 11, neither 85.
- **The accuracy gain is mostly about finishing inside the cap.** The base runs out of tokens on 43.6% of problems, and when the base does finish (56% of problems) it is 98.9% correct. `lp1` finishes 92.4% of problems, but its accuracy on the ones it finishes is lower (87.4%).
- **On the 280 problems where both models finish** (the fairest like-for-like slice): base 98.9% correct at 2,451 tokens; `lp1` 95.7% at 917 tokens, i.e. **63% fewer tokens for about 3 points of accuracy** (about 9 more problems wrong out of 280; not tested for significance). This slice is biased toward easier problems, because the base finishing is itself a sign of an easier problem. It is the closest thing here to the paper's accuracy cost, and it is much smaller than the paper's.
- So "no collapse" needs care: the model learned to answer shorter and to finish within the cap, and it gave up some accuracy on problems the base already solved.

### Training trajectory

First 5 steps vs last 5 steps: reward 0.454 -> 0.858; mean tokens 3,711 -> 1,420 (-62%); tokens of correct responses 3,264 -> 1,332 (-59%); truncated 0.56 -> 0.02.

| Step | Reward | Shaped | Signal groups | All-wrong | All-correct | >=2 correct | Tokens mean | Tokens correct | Tokens wrong | Truncated | Grad norm | Sec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.583 | 0.525 | 14 | 2 | 1 | 13 | 3653 | 3357 | 4068 | 0.46 | 0.044 | 182 |
| 2 | 0.385 | 0.352 | 14 | 2 | 1 | 9 | 3858 | 3478 | 4096 | 0.64 | 0.042 | 214 |
| 3 | 0.479 | 0.432 | 13 | 3 | 1 | 12 | 3636 | 3137 | 4096 | 0.54 | 0.041 | 189 |
| 4 | 0.406 | 0.370 | 12 | 4 | 1 | 8 | 3748 | 3238 | 4096 | 0.59 | 0.042 | 202 |
| 5 | 0.417 | 0.380 | 13 | 3 | 1 | 8 | 3662 | 3108 | 4057 | 0.56 | 0.046 | 192 |
| 6 | 0.604 | 0.545 | 15 | 1 | 4 | 14 | 3501 | 3111 | 4096 | 0.43 | 0.046 | 181 |
| 7 | 0.427 | 0.388 | 11 | 5 | 3 | 8 | 3607 | 2950 | 4096 | 0.59 | 0.039 | 191 |
| 8 | 0.760 | 0.686 | 15 | 1 | 9 | 14 | 2997 | 2651 | 4096 | 0.26 | 0.054 | 157 |
| 9 | 0.688 | 0.621 | 15 | 1 | 7 | 13 | 3205 | 2800 | 4096 | 0.32 | 0.050 | 165 |
| 10 | 0.688 | 0.621 | 15 | 1 | 6 | 13 | 3406 | 3119 | 4036 | 0.30 | 0.047 | 175 |
| 11 | 0.719 | 0.648 | 15 | 1 | 6 | 14 | 3243 | 2910 | 4096 | 0.30 | 0.049 | 167 |
| 12 | 0.771 | 0.695 | 16 | 0 | 7 | 15 | 3285 | 3044 | 4096 | 0.23 | 0.047 | 169 |
| 13 | 0.729 | 0.657 | 15 | 1 | 7 | 15 | 3012 | 2610 | 4096 | 0.27 | 0.054 | 157 |
| 14 | 0.885 | 0.798 | 16 | 0 | 8 | 16 | 3085 | 2954 | 4096 | 0.14 | 0.048 | 153 |
| 15 | 0.740 | 0.666 | 16 | 0 | 6 | 16 | 3091 | 2750 | 4059 | 0.27 | 0.053 | 155 |
| 16 | 0.844 | 0.760 | 16 | 0 | 8 | 16 | 2580 | 2350 | 3824 | 0.14 | 0.057 | 126 |
| 17 | 0.854 | 0.769 | 16 | 0 | 8 | 16 | 2901 | 2701 | 4077 | 0.15 | 0.052 | 143 |
| 18 | 0.812 | 0.732 | 15 | 1 | 9 | 15 | 2654 | 2362 | 3923 | 0.16 | 0.057 | 130 |
| 19 | 0.938 | 0.844 | 16 | 0 | 11 | 16 | 2704 | 2632 | 3779 | 0.05 | 0.053 | 127 |
| 20 | 0.875 | 0.787 | 16 | 0 | 8 | 16 | 2528 | 2304 | 4096 | 0.14 | 0.063 | 122 |
| 21 | 0.823 | 0.741 | 16 | 0 | 9 | 16 | 2434 | 2161 | 3703 | 0.12 | 0.064 | 112 |
| 22 | 0.854 | 0.769 | 16 | 0 | 8 | 16 | 2402 | 2270 | 3175 | 0.09 | 0.062 | 114 |
| 23 | 0.844 | 0.761 | 16 | 0 | 10 | 15 | 2486 | 2252 | 3751 | 0.11 | 0.059 | 114 |
| 24 | 0.927 | 0.835 | 16 | 0 | 11 | 16 | 2292 | 2208 | 3358 | 0.05 | 0.065 | 105 |
| 25 | 0.896 | 0.807 | 15 | 1 | 12 | 15 | 1981 | 1901 | 2670 | 0.03 | 0.065 | 90 |
| 26 | 0.917 | 0.826 | 16 | 0 | 12 | 16 | 2162 | 2059 | 3295 | 0.05 | 0.063 | 97 |
| 27 | 0.885 | 0.798 | 16 | 0 | 12 | 15 | 2004 | 1842 | 3253 | 0.08 | 0.066 | 92 |
| 28 | 0.885 | 0.797 | 16 | 0 | 10 | 16 | 2036 | 1898 | 3104 | 0.06 | 0.064 | 96 |
| 29 | 0.969 | 0.873 | 16 | 0 | 13 | 16 | 1755 | 1689 | 3805 | 0.02 | 0.074 | 81 |
| 30 | 0.969 | 0.873 | 16 | 0 | 13 | 16 | 1732 | 1661 | 3924 | 0.01 | 0.070 | 79 |
| 31 | 0.885 | 0.797 | 16 | 0 | 9 | 16 | 1824 | 1662 | 3080 | 0.06 | 0.076 | 83 |
| 32 | 0.885 | 0.798 | 16 | 0 | 10 | 16 | 1596 | 1537 | 2046 | 0.03 | 0.073 | 74 |
| 33 | 0.854 | 0.769 | 16 | 0 | 9 | 16 | 1810 | 1634 | 2842 | 0.07 | 0.076 | 83 |
| 34 | 0.823 | 0.743 | 16 | 0 | 10 | 15 | 1653 | 1569 | 2043 | 0.04 | 0.075 | 76 |
| 35 | 0.896 | 0.807 | 16 | 0 | 12 | 16 | 1538 | 1405 | 2683 | 0.03 | 0.084 | 73 |
| 36 | 0.917 | 0.825 | 16 | 0 | 11 | 16 | 1508 | 1467 | 1954 | 0.00 | 0.094 | 71 |
| 37 | 0.823 | 0.742 | 16 | 0 | 10 | 15 | 1633 | 1449 | 2484 | 0.05 | 0.083 | 78 |
| 38 | 0.927 | 0.835 | 16 | 0 | 12 | 16 | 1280 | 1198 | 2327 | 0.01 | 0.095 | 64 |
| 39 | 0.771 | 0.695 | 16 | 0 | 9 | 15 | 1240 | 1235 | 1255 | 0.00 | 0.103 | 59 |
| 40 | 0.854 | 0.770 | 16 | 0 | 10 | 15 | 1441 | 1309 | 2212 | 0.04 | 0.089 | 69 |

Each step uses a different set of 16 prompts, so single steps are noisy; read the trend, not individual rows.
Reward is the raw 0/1 accuracy on the training batch; "Shaped" is after the length penalty.

### Observations

1. **Compression without an accuracy loss on MATH-500.** Length fell steadily (about 3.7k -> 1.4k tokens); accuracy on the training batches rose from ~0.45 to ~0.86 and the eval accuracy is 0.808.
2. **Truncation drove much of the early gain.** At step 1, 46% of responses hit the 4096 cap; by step 25 it was 3%. Wrong responses stayed long for a while (3-4k tokens, mostly cut off), so removing truncated answers helped accuracy as well as length.
3. **Correct responses got shorter too** (3.3k -> 1.3k tokens), which is the intended effect of the penalty.
4. **Late in training the signal is mostly the length penalty.** All-correct groups went from 1/16 to 10-13/16 after step 25; with plain accuracy reward these would have zero advantage. Here they still count as "signal" (15-16/16) because the penalty gives their rewards a spread, so the update is driven by "be shorter" rather than "be right". All-wrong groups vanished by step 12.
5. **Gradient norm rose** from ~0.045 to ~0.09-0.10 over the last 10 steps, the only visible sign of instability. Reward was still 0.77-0.93 and loss ~0. If the run continued, this is where the collapse would be expected to show first.
6. **Step time halved** (182 s -> 70 s) because responses got shorter. Total training time 5,013 s (84 min).

## 6. Limitations and next steps

- 40 steps may be too few; the paper reports the collapse after roughly 40 steps with an 8B model, a different data mix, 16 samples per query and lr 1e-6. Not directly comparable.
- Groups with 0 or 1 correct responses get no length penalty, which weakens the penalty relative to the paper (group size 6 instead of 16).
- The pre-filter made the training set easier than the pool on purpose (every prompt had at least one correct base sample).
- Single sample per problem: the standard error on each accuracy is about 1.8 points; only the paired difference above is tight. Multi-sample evaluation was not run.
- Not done: evaluation of intermediate checkpoints (the step 5-35 adapters are saved), the `grpo` and `grpo_lambda` arms, and benchmarks beyond MATH-500.
- Candidate follow-ups: evaluate the step 20/30/35 adapters to draw the length/accuracy curve; continue past step 40 from the saved step 40 state to see whether the collapse appears; run `grpo_lambda` (reuses the pre-filter cache).
- Open comparisons from the paper's claims: `grpo` (accuracy reference) and `grpo_lambda` (same steps as `lp`). Success means `grpo_lambda` matches the token reduction of `lp` with accuracy at or above base, and `lp` shows the collapse shape in the training curve. If only some of that holds, report which parts, with paired p-values, without adjusting the setup.

## 7. Reproduce

- **Reference run:** `results.json` holds the published metrics and `notebook.ipynb` the notebook of the reference run (generated from this experiment's setup). The UI shows both. They used the author's Hugging Face repo, so they are not re-runnable. To reproduce, run on Colab with your own repo: `--set hf_repo=<your-user>/<name>`.
- **Hand-run notebook:** `python run.py colab deepmath_grpo_lambda --notebook-only --run_id run1` writes `notebooks/deepmath_grpo_lambda_run1.ipynb` and `notebooks/deepmath_grpo_lambda_run1_upload/{laser_code.zip,experiment_code.zip}`. Upload the notebook to Colab, choose an A100, upload the two zips to `/content`, run the cells.
- **UI / Colab session:** `python run.py colab deepmath_grpo_lambda`, or press **Run on Colab** in the UI. The session builds both zips from your local files.
- **Experiment files** (this folder): `experiment.py` (definition); `eval/` (the evaluation logic: `math_verify.py` with the answer checker reward and prompt formats; length metrics come from laser's `token_usage`); `data_sampling/` (custom stage logic: `pre_filter.py`, the prompt screening run before training, and `length_rewards.py`, laser's length shapings re-exported for the tests); `notebook.ipynb` and `results.json` (the reference run).
- **Artifacts:** checkpoints, evaluations and the sampled pre-filter data are saved to your Hugging Face repo (`--set hf_repo=...`, or the field in the UI). The pre-filter restores the author's public screening when your repo has none.
- **Cost:** about 84 min of training per 40-step arm, plus about 10 min of evaluation per model, on one A100.

## 8. References

- Dai, Liu, Si. *Stable Reinforcement Learning for Efficient Reasoning.* [arXiv 2505.18086](https://arxiv.org/abs/2505.18086), 2025.
- Qwen3-1.7B: [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).
- DeepMath-103K: [zwhe99/DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K).
- `lp1` model, adapters, evaluations and logs: [pollis/Qwen3-1.7B-GRPO-DeepMath](https://huggingface.co/pollis/Qwen3-1.7B-GRPO-DeepMath).

## Appendix: raw per-step log

Columns: `step | reward | shaped_reward | groups_with_signal | groups_all_wrong | groups_all_correct | groups_ge2_correct | tokens_mean | tokens_correct | tokens_wrong | truncated | grad_norm | seconds`.
The last line is the total training time in seconds. Source: `history` in `training_runs/deepmath_grpo_lambda/lp1/stages/lp/result.json` (also in the repo under `progress/lp1/`).

```
1|0.583|0.525|14|2|1|13|3653|3357|4068|0.46|0.044|182
2|0.385|0.352|14|2|1|9|3858|3478|4096|0.64|0.042|214
3|0.479|0.432|13|3|1|12|3636|3137|4096|0.54|0.041|189
4|0.406|0.370|12|4|1|8|3748|3238|4096|0.59|0.042|202
5|0.417|0.380|13|3|1|8|3662|3108|4057|0.56|0.046|192
6|0.604|0.545|15|1|4|14|3501|3111|4096|0.43|0.046|181
7|0.427|0.388|11|5|3|8|3607|2950|4096|0.59|0.039|191
8|0.760|0.686|15|1|9|14|2997|2651|4096|0.26|0.054|157
9|0.688|0.621|15|1|7|13|3205|2800|4096|0.32|0.050|165
10|0.688|0.621|15|1|6|13|3406|3119|4036|0.30|0.047|175
11|0.719|0.648|15|1|6|14|3243|2910|4096|0.30|0.049|167
12|0.771|0.695|16|0|7|15|3285|3044|4096|0.23|0.047|169
13|0.729|0.657|15|1|7|15|3012|2610|4096|0.27|0.054|157
14|0.885|0.798|16|0|8|16|3085|2954|4096|0.14|0.048|153
15|0.740|0.666|16|0|6|16|3091|2750|4059|0.27|0.053|155
16|0.844|0.760|16|0|8|16|2580|2350|3824|0.14|0.057|126
17|0.854|0.769|16|0|8|16|2901|2701|4077|0.15|0.052|143
18|0.812|0.732|15|1|9|15|2654|2362|3923|0.16|0.057|130
19|0.938|0.844|16|0|11|16|2704|2632|3779|0.05|0.053|127
20|0.875|0.787|16|0|8|16|2528|2304|4096|0.14|0.063|122
21|0.823|0.741|16|0|9|16|2434|2161|3703|0.12|0.064|112
22|0.854|0.769|16|0|8|16|2402|2270|3175|0.09|0.062|114
23|0.844|0.761|16|0|10|15|2486|2252|3751|0.11|0.059|114
24|0.927|0.835|16|0|11|16|2292|2208|3358|0.05|0.065|105
25|0.896|0.807|15|1|12|15|1981|1901|2670|0.03|0.065|90
26|0.917|0.826|16|0|12|16|2162|2059|3295|0.05|0.063|97
27|0.885|0.798|16|0|12|15|2004|1842|3253|0.08|0.066|92
28|0.885|0.797|16|0|10|16|2036|1898|3104|0.06|0.064|96
29|0.969|0.873|16|0|13|16|1755|1689|3805|0.02|0.074|81
30|0.969|0.873|16|0|13|16|1732|1661|3924|0.01|0.070|79
31|0.885|0.797|16|0|9|16|1824|1662|3080|0.06|0.076|83
32|0.885|0.798|16|0|10|16|1596|1537|2046|0.03|0.073|74
33|0.854|0.769|16|0|9|16|1810|1634|2842|0.07|0.076|83
34|0.823|0.743|16|0|10|15|1653|1569|2043|0.04|0.075|76
35|0.896|0.807|16|0|12|16|1538|1405|2683|0.03|0.084|73
36|0.917|0.825|16|0|11|16|1508|1467|1954|0.00|0.094|71
37|0.823|0.742|16|0|10|15|1633|1449|2484|0.05|0.083|78
38|0.927|0.835|16|0|12|16|1280|1198|2327|0.01|0.095|64
39|0.771|0.695|16|0|9|15|1240|1235|1255|0.00|0.103|59
40|0.854|0.770|16|0|10|15|1441|1309|2212|0.04|0.089|69
5013.144588
```
