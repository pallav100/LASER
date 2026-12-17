# LASER

**L**ab for **A**lignment & **S**pecialization via **E**xperimental **R**einforcement learning

LASER is a research repo for studying how to align language models efficiently with reinforcement learning. It holds small, reproducible post-training experiments (fine-tuning, RL with verifiable rewards, benchmarking) that run on modest hardware, such as a T4, A100 or an M2-powered laptop.

Each experiment is self-contained: its models, data, training scripts, results and benchmarks are tracked together, so runs are easy to compare and repeat.

## Repository layout

```
experiments/<experiment>/   design time: experiment.py (stages, metrics, customisation), plus its own eval/ scorer and legacy/ scripts
runs/<experiment>/<run_id>/ runtime: benchmarks/, benchmark_summary.json, stages/, config.json
laser/                      built-in logic of every stage: methods, rewards, evals, datasets, models, inference
experiment_engine/, ui/, tests/, run.py   Colab driver, web UI, smoke test, CLI
benchmarks/, training_logs/, jobs/, notebooks/   earlier results and local tooling, kept at the root
```
Datasets and models are not stored in the project. They are read from the Hugging Face cache (downloaded on first use).
The notebook-era scripts (`training_methods/`, `batch_inference*.py`, `load_model.py`, `test_model.py`, `paths.py`, `colab_*.ipynb`) live in `experiments/ifeval_lora_grpo/legacy/`.

## The framework

`laser/` is an installable package (`pip install git+https://github.com/<you>/<repo>`, see `pyproject.toml`). It reads `experiments/` and writes `runs/` in the folder you run from (or `$LASER_HOME`). `experiments/` is design time and is not pushed: a Colab run installs the package from the repo and copies the experiment's own files into notebook cells. The notebook shows one cell per phase (`python -m laser run <name> --stages eval:base | train:<stage> | eval:<stage>`).

Experiments are now run by a small framework instead of notebooks. The notebook cells became plugins in `laser/`, and each experiment is one folder in `experiments/`.

```
run.py                orchestrator CLI: list, new, run, compare, ui
laser/
  methods/            lora_sft, grpo, dpo        (@register_method)
  rewards/            ifeval_strict, math_exact  (@register_reward)
  evals/              ifeval, reward_mean        (@register_evaluator)
  datasets/           loaders (hf_file, jsonl, hf_datasets) and row formatters
  inference/          greedy generation, hf or vLLM
  models/             loading, LoRA, merged checkpoint saving
  runner.py, compare.py
experiments/<name>/experiment.py   one folder per experiment
runs/<name>/<run_id>/              config, checkpoints, responses, metrics for each run
ui/                   demo web UI (python run.py ui)
tests/smoke_test.py   CPU end-to-end check on a tiny random model
```

```bash
python run.py list
python run.py new my_exp --stages lora_sft,dpo        # scaffolds experiments/my_exp/experiment.py
python run.py run ifeval_lora_grpo --smoke            # tiny end-to-end check
python run.py run gsm8k_grpo --set grpo.steps=200 --run_id steps200
python run.py compare gsm8k_grpo                      # every run and stage, deltas, paired McNemar test
python run.py ui                                      # http://localhost:8000
```

To add an experiment, create `experiments/<name>/experiment.py` that defines `experiment = Experiment(...)`, following `experiments/ifeval_lora_grpo`. The framework fixes the pipeline so experiments stay comparable:

- **Fixed:** models and datasets are downloaded from Hugging Face; generation is greedy (vLLM on a GPU, else transformers); evaluation uses a built-in evaluator (`ifeval`, `reward_mean`).
- **You give:** the Hugging Face links and names (`base_model`, `DatasetSpec(repo_id, files, name)`, `push_to` for uploading a stage's checkpoint, `start_from="owner/name"` to continue from a published checkpoint, which needs `HF_TOKEN` to upload), and the stages with their parameters.
- **You may add:** a data cleanup (`DatasetSpec(clean=fn)`), a reward (`@register_reward`), a row formatter (`@register_formatter`), or a new training algorithm (`@register_method`, see `laser/methods/dpo.py`). `experiments/gsm8k_grpo` shows a reward and a cleanup.

**Colab is the run engine.** `experiment_engine/` runs an experiment on your own Colab session through the Colab MCP server, with no Google setup in this app. Press Run in the UI (or `python run.py colab <experiment> [--smoke]`): a Colab tab opens, you approve the connection and choose a GPU runtime, and LASER installs the code, starts the run, shows basic progress (step, stage) and any error (cell, stage, message), then copies the metrics and responses into `runs/<experiment>/<run_id>/` here. Weights stay on the Colab VM unless a stage uses `push_to`. Needs `pip install -r requirements.txt` (includes `uv` and `mcp`). Your Hugging Face token is saved in `credentials.json` in the project folder (git-ignored). If a step fails the run pauses and keeps watching the notebook: it waits while a cell is running, continues once you fix the cell, and re-runs it if it is still failing. After a failure that ended the run, press Resume (`--resume <run_id>`) to reconnect and continue; finished stages are skipped. `--notebook-only` writes a notebook to run by hand.

To run an experiment from a Colab cell: `from laser import runner; runner.run_experiment(runner.load_experiment("ifeval_lora_grpo"))`.

The legacy scripts (`experiments/ifeval_lora_grpo/legacy/`: `training_methods/`, `batch_inference*.py`, `experiments/ifeval_lora_grpo/regex_evaluator`) and the two Colab notebooks still work and are unchanged. `experiments/ifeval_lora_grpo/regex_evaluator` also holds the official IFEval scorer, which the framework reuses.

## Installation

```bash
pip install -r requirements.txt
pip install vllm   # optional, CUDA GPUs only, for batch_inference_vllm.py
python experiments/ifeval_lora_grpo/legacy/load_model.py   # downloads Qwen/Qwen2.5-1.5B to model_checkpoints/qwen_1.5b_pretrained (legacy scripts only)
```

## Experiments

### Experiment 1: LoRA and GRPO on a small open-source model with IFEval

A first end-to-end run on a small open-source model: [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) is fine-tuned with LoRA, then trained further with GRPO, and measured on [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval).

**Setup**

- **Pipeline:** pretrained model → LoRA supervised fine-tuning → GRPO → benchmark.
- **Training data:** [HuggingFaceH4/ifeval-like-data](https://huggingface.co/datasets/HuggingFaceH4/ifeval-like-data), for both LoRA and the GRPO prompts.
- **Reward:** Google's official IFEval checker, scoring the share of a prompt's instructions that a response follows.
- **Benchmark:** the 541 IFEval prompts, scored strict and loose, with three metrics: prompt-level accuracy, instruction-level accuracy and compositional decay.
- **Hardware:** a single free Colab T4 (float16).
- **Run settings:** LoRA 2 epochs (rank 16, lr 1e-4, examples up to 2048 tokens); GRPO 50 steps × 4 prompts × 8 samples, lr 1e-5, β = 0.04, up to 2048 new tokens.

**Results**

Qwen2.5-1.5B on IFEval (541 prompts, greedy decoding, max 2048 new tokens), strict / loose, in %.

| Model | Prompt-level | Instruction-level | Compositional decay (strict): 1 / 2 / 3 kinds |
|---|---|---|---|
| Pretrained | 22.0 / 24.0 | 31.9 / 33.8 | 32.7 / 9.3 / 0.0 |
| + LoRA SFT | 39.2 / 43.3 | 50.6 / 54.9 | 52.6 / 23.1 / 12.8 |
| + GRPO (50 steps) | 39.2 / 43.6 | 50.2 / 54.4 | 53.2 / 23.1 / 8.5 |

**Takeaway:** LoRA SFT gives a large gain over the pretrained model. GRPO after 50 steps shows no measurable gain over LoRA. A paired comparison finds 18 prompts won by each model (strict, McNemar p = 1.0), and the 95% CI on the prompt-level difference is ±2.2 points. The GRPO policy barely moved from the LoRA model (KL ≈ 0.001–0.003), so longer runs are the next thing to try. Reports are in `benchmarks/`.

**Metrics**

1. **Prompt-level accuracy:** prompts whose instructions are all followed, out of all prompts.
2. **Instruction-level accuracy:** instructions followed, out of all instructions (also reported per instruction id).
3. **Compositional decay:** strict prompt accuracy against the number of different instruction kinds in the prompt.

Each is reported strict and loose (loose retries after stripping common response artifacts).

**Reproduce**

1. **Inference** (output goes to `inference_results/<model>/`):

   ```bash
   python experiments/ifeval_lora_grpo/legacy/batch_inference.py \
     --model_path model_checkpoints/qwen_1.5b_pretrained \
     --dataset_path dataset/ifeval/ifeval_input_data.jsonl
   ```

2. **LoRA fine-tuning:**

   ```bash
   python experiments/ifeval_lora_grpo/legacy/training_methods/train_lora.py --max_len 2048
   ```

3. **GRPO** from the LoRA checkpoint:

   ```bash
   python experiments/ifeval_lora_grpo/legacy/training_methods/train_grpo.py \
     --model_path model_checkpoints/qwen_1.5b_ft_0001 \
     --steps 50 --max_new_tokens 2048
   ```

   Each step samples `--group_size` responses per prompt, scores them with the IFEval checker, and nudges the model toward responses that beat their group's average, with a KL penalty to the starting model. Use `--steps 2 --prompts_per_step 2 --group_size 4` for a smoke test.

4. **Evaluate** one folder per checkpoint:

   ```bash
   python experiments/ifeval_lora_grpo/eval/evaluation.py --results_dir inference_results/qwen_1.5b_grpo
   ```

   This writes `benchmarks/benchmark_<checkpoint>_<timestamp>.json` plus the per-prompt strict and loose results.

5. **Colab (T4):** open `experiments/ifeval_lora_grpo/legacy/colab_LoRA.ipynb`, select a T4 runtime and run the cells in order. Session storage is cleared when the session ends, so download the checkpoint zips and `inference_results.zip` right after the last cell.

## Citation

```bibtex
@article{dai2025stable,
  title={Stable Reinforcement Learning for Efficient Reasoning},
  author={Muzhi Dai and Shixuan Liu and Qingyi Si},
  journal={arXiv preprint arXiv:2505.18086},
  year={2025}
}
```
