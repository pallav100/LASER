<div align="center">

# ⚙️ LASER framework

**The code behind the experiments.**

</div>

The engine behind the experiments in the [main README](../README.md).

## 🏛️ Architecture

![LASER architecture](../docs/architecture.svg)

- 📄 An experiment is one file: models, data, stages, parameters.
- ⚙️ The runner executes it one phase at a time and skips finished phases.
- 🧩 Methods, rewards, evaluators and metrics are plug-ins.
- ☁️ Runs go to Colab or a downloaded notebook.
- 🧷 Both use your local code.

## 🚀 Quick start

**1. Install**

Follow the [root quick start](../README.md#-quick-start). Optional, for fast generation on CUDA GPUs:

```bash
pip install vllm
```

**2. Look around**

```bash
python run.py list      # experiments and plug-ins available
python run.py ui        # web UI at http://localhost:8000
```

**3. Check that everything works**

```bash
python run.py run ifeval_lora_grpo --smoke     # a few records, a few steps (downloads the model once)
```

**4. Run an experiment**

| You want to | Do this |
|---|---|
| ☁️ Run on Colab | Press **Run on Colab** in the UI, or `python run.py colab <experiment>` |
| 📓 Run in any notebook | Press **Download notebook** in the UI, upload the three files, run the cells |
| 💻 Run on your own GPU | `python run.py run <experiment>` |

**5. Look at the results**

```bash
python run.py compare <experiment>      # every run and stage, with paired tests
```

## 🧪 What it supports

| | Built in (experiments add their own through the interfaces below) |
|---|---|
| 🧠 **Training methods** | `lora_sft` · `grpo` · `grpo_lp` · `grpo_lambda` · `dpo` |
| 🎯 **Rewards** | none: each experiment writes its own against the reward interface, e.g. `ifeval_strict`, `math_verify` |
| 📏 **Evaluators** | `reward_mean`: the experiment's reward as a benchmark score, per-benchmark accuracy (experiments add theirs, e.g. `ifeval`) |
| 📈 **Metrics** | `token_usage`, in every evaluation: average tokens, truncation rate, tokens per benchmark, ratio to the base model. Experiments add theirs |
| ⚡ **Rollouts** | `hf` (any device) or `vllm` (CUDA, much faster) |
| 🗂️ **Data** | Hugging Face datasets, with your own cleanup and row formatters |
| 💾 **Saving** | one Hugging Face repo per experiment: checkpoints, evaluations, sampled data. Runs restore from it |

**Kinds of experiments**

- 🎓 Supervised fine-tuning with LoRA.
- 🏆 RL with verifiable rewards (GRPO).
- ✂️ Reward shaping, such as length penalties.
- 🥊 Base vs. trained models on the same benchmarks.
- 🔁 Several runs side by side, with paired statistics.

## 🧩 Build your own experiment

Document it with [`experiments/EXPERIMENT_README_TEMPLATE.md`](../experiments/EXPERIMENT_README_TEMPLATE.md). Every experiment README uses the same sections.

```bash
python run.py new my_exp --stages lora_sft,grpo --model Qwen/Qwen2.5-0.5B --dataset openai/gsm8k
```

This creates `experiments/my_exp/experiment.py` and `eval/scoring.py`. The row format and the reward are yours, in `eval/scoring.py`:

```python
from laser import DatasetSpec, EvalSpec, Experiment, Stage
from experiments.my_exp.eval.scoring import reward, to_record

train = DatasetSpec(repo_id="openai/gsm8k", files="main/train-00000-of-00001.parquet", format=to_record)

experiment = Experiment(
    name="my_exp",
    base_model="Qwen/Qwen2.5-0.5B",
    hf_repo="your-user/my_exp",
    stages=[Stage("grpo", "grpo", dataset=train, reward=reward, params=dict(steps=100))],
    eval=EvalSpec(dataset=train, evaluator="reward_mean", params=dict(reward=reward)),
)
```

**Pass your own logic as named arguments**

laser's methods and its eval runner are generic. What is specific to an experiment is a function the experiment passes in, or a method param.

```python
def short_answer(record, response) -> float:
    return 1.0 if len(response) < 200 else 0.0

Stage("grpo", "grpo", dataset=train, reward=short_answer)
```

- 🎯 `Stage(reward=fn, reward_params={...})`: how a response is scored. The method calls it once per sampled response.
- ✂️ `Stage(reward_shaping=fn)`: reshape a batch of rewards before advantages, e.g. by response length (`grpo`).
- 📏 `EvalSpec(evaluator=fn, params={...})`: how a benchmark is scored. `reward_mean` scores it with your reward.
- 📈 `EvalSpec(metrics=[fn])`, `Stage(metrics=[fn])`: extra numbers per evaluation.
- 🧹 `DatasetSpec(format=fn, clean=fn)`: your row format and data cleanup.
- 🪝 `Stage(before=fn, after=fn)`: an action inside a stage, such as screening prompts before training.
- 🧠 `@register_method`: a new training algorithm. Each name above can also be registered (`@register_reward`, `@register_evaluator`, `@register_metric`) and passed as a string.

**Experiment folder**

Every experiment uses the same layout. laser handles everything repetitive. The folder holds only what is unique to the experiment.

```
experiments/<name>/
  EXPERIMENT_README.md   the write-up (template above)
  experiment.py          models, data, stages, evaluation
  eval/                  scripts that compute its metrics: evaluators, rewards, metrics, row formats
  <purpose>/             custom stage logic, named for what it does, e.g. data_sampling/; run as an action inside a stage (optional)
  notebook.ipynb         the notebook of the author's run
  results.json           the metrics per stage of that run
```

**Evaluation interface**

laser runs the model once per evaluation and saves the responses. Your script only scores them.

| Hook | Signature | Gets |
|---|---|---|
| evaluator | `fn(records, responses, **params[, ctx]) -> EvalResult or dict` | every eval record and its response |
| metric | `fn(records, responses[, ctx]) -> dict` | the same, for one extra number |
| reward | `fn(record, response, **params) -> float` | one record and one response |

- `records`: rows after your formatter, `{"prompt", "meta"}`. `meta["benchmark"]` names the benchmark when there are several.
- `ctx`: `label` (base or a stage), `n_tokens` per response, `max_new_tokens` per record, and `summary` (metrics of earlier evaluations).
- `token_usage` is measured in every evaluation. Leave it out of a stage with `Stage(exclude_metrics=[...])`.
- laser writes `metrics.json` and the benchmark summary, saves them to your Hugging Face repo, and shows them in the UI.
- In a notebook each evaluation is its own `eval:<label>` phase, so your scoring runs there.

## ☁️ How a run executes

- 📦 Your `laser/` and experiment files are zipped when you start a run.
- 🔼 They are unpacked on the VM. Nothing is downloaded from GitHub.
- 📓 The notebook has text cells and short code cells that call `laser`.
- 💾 Results are copied back into `training_runs/<experiment>/<run_id>/`.
- 🤗 Every experiment names a Hugging Face repo (`hf_repo`). A run saves checkpoints, evaluations and sampled data there.
- 🔁 A run first restores what the repo already holds, so a clone reproduces the published results without recomputing them.
- 🔒 Without a write token, or with changed parameters (`--set`), nothing is restored or saved to the repo. Results stay local.
- 🍴 To save to your own repo, use `--set hf_repo=<user>/<name>`, the repo field in the UI, or `LASER_HF_REPO=<user>/<name>`.
- 📚 The author's run ships in `experiments/<name>/` (`results.json` and `notebook.ipynb`). `training_runs/` holds only your own runs and is not committed.
