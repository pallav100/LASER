#!/usr/bin/env python
"""LASER orchestrator.

    python run.py list                                   experiments and the plugins available
    python run.py new my_exp --stages lora_sft,grpo --model Qwen/Qwen2.5-0.5B --dataset openai/gsm8k
                                                         scaffold experiments/my_exp/experiment.py
    python run.py colab ifeval_lora_grpo                 run on Colab through the Colab MCP server (results land in training_runs/)
    python run.py run ifeval_lora_grpo                   what the notebook runs on the Colab VM (or locally, if you have the hardware)
    python run.py run ifeval_lora_grpo --smoke           tiny end-to-end check (a few records, a few steps)
    python run.py run my_exp --set grpo.steps=200 --set grpo.lr=5e-6 --run_id lr5e-6
    python run.py compare ifeval_lora_grpo               table of every run and stage, with deltas and paired tests
    python run.py ui                                     the demo web UI at http://localhost:8000
"""
import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("LASER_HOME", str(ROOT))      # the project folder laser reads experiments/ from and writes training_runs/ to
sys.path.insert(0, str(ROOT))

TEMPLATE = '''"""__NAME__: __DESCRIPTION__

Declare Hugging Face links and names, and tune the stages. This experiment's own logic goes in eval/ (row format, reward, evaluators,
metrics) and custom stage actions in a folder named for what they do (e.g. data_sampling/). See laser/README.md, "Experiment folder".
"""
from laser import DatasetSpec, EvalSpec, Experiment, Stage
from experiments.__NAME__.eval.scoring import reward, to_record      # this experiment's row format and reward: edit eval/scoring.py

train = DatasetSpec(repo_id="__DATASET__", files=__FILES__, format=to_record)

experiment = Experiment(
    name="__NAME__",
    description="__DESCRIPTION__",
    base_model="__MODEL__",
    hf_repo="your-user/__NAME__",    # every experiment has one Hugging Face repo: checkpoints, evaluations and sampled data are saved there (needs HF_TOKEN) and restored from it on a clean machine
    stages=[
__STAGES__
    ],
    eval=EvalSpec(dataset=train, evaluator="reward_mean", params=dict(reward=reward), max_new_tokens=256),      # token usage is always measured too
)
'''
SCORING = '''"""Scoring logic of __NAME__. laser ships no rewards: each experiment writes its own.
Interfaces: laser/rewards/__init__.py (reward) and laser/evals/__init__.py (evaluators, metrics). Edit everything below for your task.
"""
import re

PROMPT_COLUMN, ANSWER_COLUMN = "__PROMPT_COL__", "__ANSWER_COL__"
CHOSEN_COLUMN, REJECTED_COLUMN = "__CHOSEN_COL__", "__REJECTED_COL__"      # DPO stages: the preferred and the rejected response ("" = no DPO)


def final_answer(text):
    """The last number in a text, else its last line."""
    nums = re.findall(r"-?\\d[\\d,]*(?:\\.\\d+)?", text)
    lines = text.strip().splitlines()
    return nums[-1].replace(",", "").rstrip(".") if nums else (lines[-1].strip() if lines else "")


def to_record(row):
    """One dataset row -> a laser record: prompt (model input), response (the SFT target), meta (what the reward checks),
    and for DPO chosen / rejected."""
    answer = str(row[ANSWER_COLUMN])
    record = {"prompt": f"{row[PROMPT_COLUMN]}\\n", "response": answer, "meta": {"answer": final_answer(answer)}}
    if CHOSEN_COLUMN:
        record["chosen"], record["rejected"] = str(row[CHOSEN_COLUMN]), str(row[REJECTED_COLUMN])
    return record


def reward(record, response):
    """1.0 if the response's final answer matches the record's, else 0.0. GRPO stages train against it; the eval scores with it."""
    return float(final_answer(response) == record["meta"]["answer"])


# An extra metric, measured in every evaluation: add it with EvalSpec(metrics=[avg_chars]).
# def avg_chars(records, responses, ctx):          # ctx: label, n_tokens, max_new_tokens, summary
#     return {"avg_chars": sum(map(len, responses)) / len(responses)}
'''
STAGE = '        Stage("{name}", "{method}", dataset=train{extra}),'


def _fill(template, **values):
    for k, v in values.items():
        template = template.replace(f"__{k.upper()}__", v)
    return template


def scaffold(name, stages, model, description, dataset="openai/gsm8k", files="main/train-00000-of-00001.parquet", prompt_col="question", answer_col="answer",
             chosen_col=None, rejected_col=None):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise SystemExit("experiment name: lowercase letters, digits, underscores")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", model) or not re.fullmatch(r"[\w.-]+/[\w.-]+", dataset):
        raise SystemExit("model and dataset must be Hugging Face ids like owner/name")
    if not all(re.fullmatch(r"\w+", c or "") for c in (prompt_col, answer_col)):
        raise SystemExit("prompt and answer columns: the dataset's column names (letters, digits, underscores)")
    if "dpo" in stages and not (chosen_col and rejected_col):
        raise SystemExit("a dpo stage needs the dataset's chosen and rejected response columns (--chosen-column, --rejected-column)")
    if not all(re.fullmatch(r"\w+", c) for c in (chosen_col, rejected_col) if c):
        raise SystemExit("chosen and rejected columns: the dataset's column names (letters, digits, underscores)")
    folder = ROOT / "experiments" / name
    if folder.exists():
        raise SystemExit(f"{folder} already exists")
    lines = []
    for i, m in enumerate(stages):
        extra = ", reward=reward" if m.startswith("grpo") else ""      # every GRPO flavour is trained against the experiment's reward
        lines.append(STAGE.format(name=f"{m}{i + 1 if stages.count(m) > 1 else ''}", method=m, extra=extra))
    folder.mkdir(parents=True)
    (folder / "eval").mkdir()
    (folder / "eval" / "scoring.py").write_text(_fill(SCORING, name=name, prompt_col=prompt_col, answer_col=answer_col,
                                                                    chosen_col=chosen_col or "", rejected_col=rejected_col or ""))
    (folder / "experiment.py").write_text(_fill(TEMPLATE, name=name, description=description, model=model, dataset=dataset,
                                                files=repr(files), stages="\n".join(lines)))
    return folder


def main():
    from laser import cli
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new")
    n.add_argument("name")
    n.add_argument("--stages", default="lora_sft,grpo", help="comma-separated methods, in order")
    n.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="Hugging Face model id")
    n.add_argument("--dataset", default="openai/gsm8k", help="Hugging Face dataset repo id")
    n.add_argument("--files", default="main/train-00000-of-00001.parquet", help="file inside the dataset repo")
    n.add_argument("--prompt-column", default="question", help="dataset column with the model input (written into eval/scoring.py)")
    n.add_argument("--answer-column", default="answer", help="dataset column with the target answer (written into eval/scoring.py)")
    n.add_argument("--chosen-column", help="dataset column with the preferred response (needed by a dpo stage)")
    n.add_argument("--rejected-column", help="dataset column with the rejected response (needed by a dpo stage)")
    n.add_argument("--description", default="describe the experiment")
    cli.add_commands(sub)      # run, list, compare: they live in the laser package
    k = sub.add_parser("colab", help="run an experiment on Google Colab")
    k.add_argument("name")
    k.add_argument("--run_id")
    k.add_argument("--set", action="append", default=[], metavar="STAGE.PARAM=VALUE")
    k.add_argument("--stages", help="only these stages, comma-separated")
    k.add_argument("--smoke", action="store_true")
    k.add_argument("--resume", metavar="RUN_ID", help="continue a failed run: reconnect, keep what is valid, refresh the code, go on")
    k.add_argument("--notebook-only", action="store_true", help="just write notebooks/<exp>_<run>.ipynb (and the two code zips to upload with it) to run by hand")
    u = sub.add_parser("ui")
    u.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    if args.cmd == "ui":
        from ui.server import serve
        return serve(args.port)
    if args.cmd == "new":
        print("created", scaffold(args.name, args.stages.split(","), args.model, args.description, args.dataset, args.files, args.prompt_column, args.answer_column,
                                       args.chosen_column, args.rejected_column))
        return
    if args.cmd == "colab":
        from laser_engine import colab
        st = args.stages.split(",") if args.stages else None
        if args.notebook_only:
            return print("notebook:", colab.write_notebook(args.name, args.smoke, args.set, args.run_id, st))
        import time
        job = colab.resume(args.resume) if args.resume else colab.start(args.name, args.smoke, args.set, args.run_id, st)
        print("approve the connection in the Colab tab that opens, and pick a GPU runtime")
        last = None
        while job["state"] not in ("succeeded", "failed"):
            time.sleep(3)
            job = next(j for j in colab.jobs(args.name) if j["run_id"] == job["run_id"])
            line = f"[{job['step']['index']}/{job['step']['total']} {job['step']['name']} {job['progress']:.0%}] {job['state']}: {job['message']} " \
                   f"stage {job['stage']['index']}/{job['stage']['total']} {job['stage']['name']} {job['stage']['phase']}"
            if line != last:
                print(line)
                last = line
        if job["error"]:
            e = job["error"]
            print(f"ERROR in step {e['cell']} ({e['step']}), stage {e['stage']}: {e['message']}")
        return
    cli.dispatch(args)


if __name__ == "__main__":
    main()
