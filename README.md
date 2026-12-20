<div align="center">

# 🔬 LASER

**L**ab for **A**lignment & **S**pecialization via **E**xperimental **R**einforcement learning

![python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![llm](https://img.shields.io/badge/LLM-post--training-7C3AED)
![vLLM](https://img.shields.io/badge/vLLM-30A2FF)
![colab](https://img.shields.io/badge/runs%20on-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![type](https://img.shields.io/badge/type-research-E11D48)

</div>

LASER is a research study on efficient post-training of language models with reinforcement learning.

It holds small, reproducible experiments: fine-tuning, RL with verifiable rewards, benchmarking.

All of them run on modest, low-budget hardware.

## 🎯 Purpose

- 🧭 Can a 1.5B model follow compositional instructions after LoRA SFT and GRPO?
- ✂️ Can a reasoning model shorten its chains of thought without losing accuracy?
- 💸 How much of the RL gain survives a single commodity GPU?
- 📊 Every claim ships with its settings, statistics and limitations.

## 🏛️ Architecture

![LASER architecture](docs/architecture.svg)

## 🧪 Experiments performed

| | Experiment | Model | Hardware | Training cost | Question |
|---|---|---|---|---|---|
| 1️⃣ | [Instruction following](experiments/ifeval_lora_grpo/EXPERIMENT_README.md) | Qwen2.5-1.5B | T4 | $2.5 | How far do LoRA SFT and GRPO go on IFEval? |
| 2️⃣ | [Efficient math reasoning](experiments/deepmath_grpo_lambda/EXPERIMENT_README.md) | Qwen3-1.7B | A100 | $8 | Does a length penalty shorten reasoning without accuracy collapse? |

---

### 1️⃣ Instruction following on IFEval

**Goal:** train a base model to satisfy verifiable constraints (length, format, keywords, casing).

`Qwen2.5-1.5B` ➜ `LoRA SFT` ➜ `GRPO` ➜ `IFEval (541 prompts)`

| Strict / loose, % | Base | + LoRA SFT | + GRPO |
|---|---|---|---|
| Prompt-level | 22.0 / 24.0 | 35.7 / 39.4 | **39.4 / 45.7** |
| Instruction-level | 31.9 / 33.8 | 48.2 / 52.0 | **52.5 / 57.4** |
| 3 instruction kinds in one prompt | 0.0 | 6.4 | **17.0** |

**Novel decisions made**

- ✅ **Rule-based reward.** Google's IFEval checker is both the reward and the benchmark. No judge model.
- 🎚️ **Blend reward.** Half credit for the share of instructions followed, half for following all of them.
- 🗑️ **Dynamic sampling.** Prompts whose samples all score the same carry no gradient. They are dropped and refilled.
- 📉 **Compositional decay.** A new metric: accuracy as a function of the number of stacked constraints.
- 🧠 **Adapter-disabled reference.** The KL reference is the base weights with the LoRA adapter off. No second model.
- 💾 **Fits a T4.** Peak GPU memory of the GRPO run was about 11.5 GB.

**Findings and limitations**

- LoRA SFT gives most of the gain (+13.7 points strict).
- GRPO adds +3.7 strict (borderline, p = 0.085) and +6.3 loose (p = 0.004).
- The gain grows with prompt complexity. The 3-kind bucket has only 47 prompts.
- One seed and one 80-step run.

---

### 2️⃣ Efficient reasoning on DeepMath

**Goal:** reduce overthinking in reasoning models.

Reproduces [arXiv 2505.18086](https://arxiv.org/abs/2505.18086) at small scale.

`Qwen3-1.7B` ➜ `GRPO + length penalty` or `GRPO-λ` ➜ `MATH-500 + AIME 2024`

**First result: length penalty on every group (40 steps)**

| MATH-500 | Accuracy | Avg tokens | Hit the 4,096 cap |
|---|---|---|---|
| Base | 0.562 | 3,170 | 43.6% |
| After training | **0.808** | **1,529** | **7.6%** |

**Novel decisions made**

- 🔍 **Solvability pre-filter.** Keep prompts the base model solves at least once in four samples.
- 🎯 **Difficulty-balanced set.** 3,000 prompts screened, 793 usable, 640 used.
- 🧮 **Batch-level reward shaping.** GRPO-λ applies the length penalty only to the top-λ groups of each batch.
- 📏 **Length as a first-class metric.** Tokens and truncation rate are reported per benchmark, each with its own cap.
- 🤗 **Full provenance.** Every checkpoint and evaluation goes to one Hugging Face repo.

**Findings and limitations**

- The paper's accuracy collapse did **not** reproduce in 40 steps.
- Most of the gain comes from finishing inside the token cap, not from better reasoning.
- On the 280 problems both models finish: 63% fewer tokens for about 3 points of accuracy.
- The GRPO-λ arm is implemented but not yet evaluated. That comparison is the open test.

---

## 🧠 State-of-the-art RL algorithms

| Method | What it is | Reference |
|---|---|---|
| `grpo` | Group-relative policy optimisation. No critic. Advantages come from sampled groups. | [DeepSeekMath](https://arxiv.org/abs/2402.03300) |
| `grpo_lp` | GRPO with a length penalty on every group. | [arXiv 2505.18086](https://arxiv.org/abs/2505.18086) |
| `grpo_lambda` | GRPO-λ. The length penalty applies only to the top-λ groups of each batch. | [arXiv 2505.18086](https://arxiv.org/abs/2505.18086) |
| `dpo` | Direct preference optimisation on chosen and rejected pairs. | [arXiv 2305.18290](https://arxiv.org/abs/2305.18290) |
| `lora_sft` | LoRA supervised fine-tuning. The cold start before RL. | [LoRA](https://arxiv.org/abs/2106.09685) |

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
