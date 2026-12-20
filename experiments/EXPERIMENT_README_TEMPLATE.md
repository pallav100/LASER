# <Experiment title: the research question, in technical terms>

> **Result in one line:** <the headline number, with its baseline and benchmark>.
> **Status:** <complete / partial: say which arms or runs are missing>.

Every experiment README has these sections, in this order, with these names.
Delete the guidance lines. Keep a section even when short. Write in a research register: claims, settings, statistics, limitations.

## 1. Objective

The problem, the hypothesis and the paper or benchmark it relates to. Three to six lines.

## 2. Setup

One table each, no prose:

- **Models and data:** base model, train data, evaluation benchmarks.
- **Stages:** name, method, reward, what it starts from.
- **Key hyperparameters:** steps, batch, group size, learning rate, adapter, decoding.
- **Hardware and time:** device, memory peak, wall-clock per stage.

## 3. Methodology

How the pipeline works. Problem formulation, each stage's algorithm, reward definition, evaluation protocol and statistical tests.

## 4. Design decisions

What this experiment does differently from the obvious baseline, and why. One short subsection per decision.

## 5. Results

Tables first, then a short reading of each. Report per-benchmark numbers, paired statistics and training curves.

## 6. Limitations and next steps

Seeds, scale, caveats, arms not yet run, and the follow-up experiments.

## 7. Reproduce

The exact commands, the files that define the experiment, the Hugging Face repo (`hf_repo`, required for every experiment) and the cost of a full run.
Folder layout: `experiment.py`, `eval/` (scripts that compute the metrics), a folder for custom stage logic named for what it does (e.g. `data_sampling/`, if any), `notebook.ipynb`, `results.json`.
Ship the author's run in the experiment folder: `results.json` (metrics per stage) and `notebook.ipynb` (the notebook of that run). The UI shows them as the reference run.

## 8. References

Papers, datasets and released checkpoints.

## Appendix (optional)

Raw logs and long tables.
