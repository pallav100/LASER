<div align="center">

# 🔬 LASER

**L**ab for **A**lignment & **S**pecialization via **E**xperimental **R**einforcement learning

![python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![llm](https://img.shields.io/badge/LLM-post--training-7C3AED)
![vLLM](https://img.shields.io/badge/vLLM-30A2FF)
![colab](https://img.shields.io/badge/runs%20on-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![type](https://img.shields.io/badge/type-research-E11D48)

</div>

LASER is a research study evolved into a framework on aligning open-weight models using state of the art reinforcement learning. It holds small, reproducible post training recipes that run on modest, low-budget hardware and make model perform better at targeted tasks.

## 🎯 Purpose

- 🔬 To identify training bottlenecks on single GPU and make verifiable tweaks to the RL loop including reward models, pre-filtering training samples, and custom evals to get most out of a training budget.
- 🧭 Can a 1.5B parameter model follow deep formatting instructions after performing LoRA with Supervised Fine-Tuning and GRPO?
- ✂️ Can a reasoning model shorten its chains of thought without losing accuracy on Math problems?
- 📉 How much does RL add, and when does reward shaping make training collapse?
- 📊 To ship every claim with its settings, statistics and limitations.

## 🏛️ Architecture

![LASER architecture](docs/architecture.svg)

## 🧪 Experiments performed

| | Experiment | Model | Hardware | Training cost | Benchmark | Question |
|---|---|---|---|---|---|---|
| 1️⃣ | [Instruction following in reponse](experiments/ifeval_lora_grpo/EXPERIMENT_README.md) | Qwen2.5-1.5B | T4 | $2.5 | [IFEval](https://huggingface.co/datasets/google/IFEval) | How far do LoRA SFT and GRPO go on IFEval? |
| 2️⃣ | [Efficient math reasoning](experiments/deepmath_grpo_lambda/EXPERIMENT_README.md) | Qwen3-1.7B | A100 | $8 | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), [AIME 2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024) | Does a length penalty shorten reasoning without accuracy collapse? |

---

### 1️⃣ Instruction following on IFEval

**Goal:** train a base model to satisfy verifiable constraints (length, format, keywords, casing) and benchmark on google's IfEval dataset.

`Qwen2.5-1.5B (base)` ➜ `LoRA SFT` ➜ `GRPO` ➜ `Benchmark on IFEval`

**Design decisions made**
- 🧠 **Warm-up using SFT before RL:** the SFT adapter gave a stable reference policy for the KL penalty during the GRPO run.
- ✅ **A rule-based checker instead of an LLM judge:** the regex checker gives exact, reproducible scores. A judge adds noise, length and style bias, drift, and quirks the policy can learn to exploit.
- 🗑️ **Dynamic sampling:** Prompts whose samples all score the same carry no gradient. They are dropped and refilled.

For benchmarking results and more findings, check out the [experiment details](experiments/ifeval_lora_grpo/EXPERIMENT_README.md#5-results).

---

### 2️⃣ Efficient reasoning on DeepMath

**Goal:** Make a reasoning model better at solving math problems but prevent overthinking to balance accuracy with token usage.

Reproduces [arXiv 2505.18086](https://arxiv.org/abs/2505.18086) at small scale.

`Qwen3-1.7B (base)` ➜ `GRPO with length penalty` vs `GRPO-λ` ➜ `MATH-500 + AIME 2024`

**Novel decisions made**

- 🎯 **Pre-filter training set:** 3,000 prompts screened, 793 usable identified that gives the best training signal for GRPO to prevent wasting rollouts that doesn't give any reward.
- 🧩 **Chunked log-probs:** Full-vocabulary logits at 4,096 tokens ran out of memory. Computing them in 512-token slices cut peak memory about 4× with identical gradients.
- ⚡  **fp8 KV cache for screening:** The pre-filter runs in its own vLLM worker with an fp8 KV cache (1.9× larger cache), screening 3,000 prompts in 113 min.

For benchmarking results and more findings, check out the [experiment details](experiments/deepmath_grpo_lambda/EXPERIMENT_README.md#5-results).

---

## 🧠 State-of-the-art RL algorithms supported

| Method | What it is | Reference |
|---|---|---|
| `lora_sft` | LoRA supervised fine-tuning. The cold start before RL. | [LoRA](https://arxiv.org/abs/2106.09685) |
| `dpo` | Direct preference optimisation on chosen and rejected pairs. | [arXiv 2305.18290](https://arxiv.org/abs/2305.18290) |
| `grpo` | Group-relative policy optimisation. No critic. Advantages come from sampled groups. | [DeepSeekMath](https://arxiv.org/abs/2402.03300) |
| `grpo_lp` | GRPO with a length penalty on every group. | [arXiv 2505.18086](https://arxiv.org/abs/2505.18086) |
| `grpo_lambda` | GRPO-λ. The length penalty applies only to the top-λ groups of each batch. | [arXiv 2505.18086](https://arxiv.org/abs/2505.18086) |

- ⚡ Rollouts run on Hugging Face `generate` or on vLLM.
- 🎚️ A reward-shaping hook adds new objectives without a new method.
- 🔌 Add your own with `@register_method`. See [`laser/README.md`](laser/README.md).

## 🚀 Quick start

**1. 🍴 Fork and clone**

Fork [`pallav100/LASER`](https://github.com/pallav100/LASER) on GitHub, then:

```bash
git clone https://github.com/<your-username>/LASER.git
cd LASER
```

**2. 📦 Install the requirements**

```bash
python -m venv env && source env/bin/activate
pip install -r requirements.txt
```

**3. 🔌 Set up the Colab connection (MCP)**

- The requirements already install `uv` and `mcp`.
- LASER starts the Colab MCP server for you. There is no Google setup.
- You only need a Google account signed in to your browser.

**4. 🖥️ Start the UI**

```bash
python run.py ui
```

- Open http://localhost:8000.
- In **Configure env**, check that `uv` and `mcp` show ok.
- Optional: save a Hugging Face token there, to upload checkpoints.
- Pick an experiment and press **Run on Colab**.
- A Colab tab opens. Approve the connection and choose a GPU runtime.

**5. 🧪 Add your own experiment**

Follow [`laser/README.md`](laser/README.md). It covers the experiment file, rewards, methods and metrics.

## 📖 Reference

```bibtex
@article{dai2025stable,
  title={Stable Reinforcement Learning for Efficient Reasoning},
  author={Muzhi Dai and Shixuan Liu and Qingyi Si},
  journal={arXiv preprint arXiv:2505.18086},
  year={2025}
}
```
