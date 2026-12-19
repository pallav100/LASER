<div align="center">

# 🔬 LASER

**L**ab for **A**lignment & **S**pecialization via **E**xperimental **R**einforcement learning

![python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![llm](https://img.shields.io/badge/LLM-post--training-7C3AED)
![vLLM](https://img.shields.io/badge/vLLM-30A2FF)
![colab](https://img.shields.io/badge/runs%20on-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![type](https://img.shields.io/badge/type-research-F59E0B)

</div>

LASER is a research study on how to align language models efficiently with reinforcement learning. It holds small, reproducible post-training experiments (fine-tuning, RL with verifiable rewards, benchmarking) that run on modest low budget hardware.

## 🎯 Purpose

- 🧭 Can a 1.5B model follow hard instructions after a cheap LoRA + GRPO recipe?
- ✂️ Can a reasoning model stop overthinking without losing accuracy?
- 💸 How much of RL's gain survives one free GPU?
- 📊 Every claim ships with its settings, statistics and caveats.

## 🧪 Experiments

| | Experiment | Model | Hardware | Question |
|---|---|---|---|---|
| 1️⃣ | [Instruction following](experiments/ifeval_lora_grpo/EXPERIMENT_README.md) | Qwen2.5-1.5B | T4 | LoRA SFT, then GRPO: how far does it go on IFEval? |
| 2️⃣ | [Efficient math reasoning](experiments/deepmath_grpo_lambda/EXPERIMENT_README.md) | Qwen3-1.7B | A100 | Can a length penalty shorten reasoning without collapse? |

---

### 1️⃣ Instruction following on IFEval

**Goal:** make a base model follow verifiable constraints (length, format, keywords, casing).

`Qwen2.5-1.5B` ➜ `LoRA SFT` ➜ `GRPO` ➜ `IFEval (541 prompts)`

| Strict / loose, % | Base | + LoRA SFT | + GRPO |
|---|---|---|---|
| Prompt-level | 22.0 / 24.0 | 35.7 / 39.4 | **39.4 / 45.7** |
| Instruction-level | 31.9 / 33.8 | 48.2 / 52.0 | **52.5 / 57.4** |
| 3 instruction kinds in one prompt | 0.0 | 6.4 | **17.0** |

**Novel decisions made**

- ✅ **No judge model.** Google's rule-based checker is both the reward and the benchmark.
- 🎚️ **Blend reward.** Half credit for the share of instructions followed, half for following all of them.
- 🗑️ **No wasted rollouts.** Prompts where every sample scores the same are dropped and refilled.
- 📉 **A new metric, compositional decay.** It shows how accuracy falls as constraints are stacked.
- 🧠 **No second model.** The reference policy is the same weights with the LoRA adapter switched off.
- 💾 **Fits a T4.** The GRPO run peaked at about 11.5 GB.

**Honest reading**

- LoRA SFT gives most of the gain (+13.7 points strict).
- GRPO adds +3.7 strict (borderline, p = 0.085) and +6.3 loose (p = 0.004).
- The gain grows with prompt complexity, but the 3-kind bucket has only 47 prompts.
- One seed, one 80-step run.

---

### 2️⃣ Efficient reasoning on DeepMath

**Goal:** stop reasoning models from overthinking. Test the idea from [arXiv 2505.18086](https://arxiv.org/abs/2505.18086) at small scale.

`Qwen3-1.7B` ➜ `GRPO + length penalty` or `GRPO-λ` ➜ `MATH-500 + AIME 2024`

**First result: length penalty on every group (40 steps)**

| MATH-500 | Accuracy | Avg tokens | Hit the 4,096 cap |
|---|---|---|---|
| Base | 0.562 | 3,170 | 43.6% |
| After training | **0.808** | **1,529** | **7.6%** |

**Novel decisions made**

- 🔍 **A pre-filter.** Only prompts the base model solves at least once in four tries are kept.
- 🎯 **Balanced by difficulty.** 3,000 prompts screened, 793 usable, 640 used.
- 🧮 **Reward shaping per batch.** GRPO-λ penalises length only on the top-λ groups of each batch.
- 📏 **Length is a first-class metric.** Tokens and truncation are reported per benchmark, each with its own cap.
- 🤗 **Everything saved.** Each checkpoint and each evaluation goes to one Hugging Face repo.

**Honest reading**

- The paper's accuracy collapse did **not** reproduce in 40 steps.
- Most of the gain is finishing inside the token cap, not better reasoning.
- On the 280 problems both models finish: 63% fewer tokens for about 3 points of accuracy.
- The GRPO-λ arm is built and not yet evaluated. That comparison is the real test.

---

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
