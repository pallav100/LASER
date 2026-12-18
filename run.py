#!/usr/bin/env python
"""LASER orchestrator.

    python run.py list                                   experiments and the plugins available
    python run.py new my_exp --stages lora_sft,grpo --model Qwen/Qwen2.5-0.5B --dataset openai/gsm8k
                                                         scaffold experiments/my_exp/experiment.py
    python run.py colab ifeval_lora_grpo                 run on Colab through the Colab MCP server (results land in runs/)
    python run.py run ifeval_lora_grpo                   what the notebook runs on the Colab VM (or locally, if you have the hardware)
    python run.py run ifeval_lora_grpo --smoke           tiny end-to-end check (a few records, a few steps)
    python run.py run gsm8k_grpo --set grpo.steps=200 --set grpo.lr=5e-6 --run_id lr5e-6
    python run.py compare ifeval_lora_grpo               table of every run and stage, with deltas and paired tests
    python run.py ui                                     the demo web UI at http://localhost:8000
"""
import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("LASER_HOME", str(ROOT))      # the project folder laser reads experiments/ from and writes runs/ to
sys.path.insert(0, str(ROOT))

TEMPLATE = '''"""{name}: {description}

Declare Hugging Face links and names, and tune the stages. You may also add a data cleanup (`clean=`),
a new training algorithm (@register_method) or a reward (@register_reward) in this file.
"""
from laser import DatasetSpec, EvalSpec, Experiment, Stage, register_reward  # noqa: F401

# @register_reward("my_reward")
# def my_reward(record, response, **params):      # record: {{"prompt", "response", "meta"}}
#     return 1.0 if "yes" in response.lower() else 0.0

train = DatasetSpec(repo_id="{dataset}", files={files!r}, format="{fmt}")

experiment = Experiment(
    name="{name}",
    description="{description}",
    base_model="{model}",
    hf_repo="",                    # "owner/name": every trained checkpoint and evaluation is saved there (needs HF_TOKEN); "" keeps results local
    stages=[
{stages}
    ],
    eval=EvalSpec(dataset=train, evaluator="reward_mean", params=dict(reward="{reward}"), max_new_tokens=256),
)
'''
STAGE = '        Stage("{name}", "{method}", dataset=train{extra}),'


def scaffold(name, stages, model, description, dataset="openai/gsm8k", files="main/train-00000-of-00001.parquet", fmt="gsm8k", reward="math_exact"):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise SystemExit("experiment name: lowercase letters, digits, underscores")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", model) or not re.fullmatch(r"[\w.-]+/[\w.-]+", dataset):
        raise SystemExit("model and dataset must be Hugging Face ids like owner/name")
    folder = ROOT / "experiments" / name
    if folder.exists():
        raise SystemExit(f"{folder} already exists")
    lines = []
    for i, m in enumerate(stages):
        extra = f', reward="{reward}"' if m == "grpo" else ""
        lines.append(STAGE.format(name=f"{m}{i + 1 if stages.count(m) > 1 else ''}", method=m, extra=extra))
    folder.mkdir(parents=True)
    (folder / "experiment.py").write_text(TEMPLATE.format(
        name=name, description=description, model=model, dataset=dataset, files=files, fmt=fmt,
        reward=reward, stages="\n".join(lines)))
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
    n.add_argument("--format", default="gsm8k", help="row formatter name (see `python run.py list`)")
    n.add_argument("--description", default="describe the experiment")
    cli.add_commands(sub)      # run, list, compare: they live in the laser package
    k = sub.add_parser("colab", help="run an experiment on Google Colab")
    k.add_argument("name")
    k.add_argument("--run_id")
    k.add_argument("--set", action="append", default=[], metavar="STAGE.PARAM=VALUE")
    k.add_argument("--stages", help="only these stages, comma-separated")
    k.add_argument("--smoke", action="store_true")
    k.add_argument("--resume", metavar="RUN_ID", help="continue a failed run: reconnect, keep what is valid, refresh the code, go on")
    k.add_argument("--notebook-only", action="store_true", help="just write notebooks/<exp>_<run>.ipynb to run by hand")
    k.add_argument("--local-code", action="store_true", help="run the code on this machine (laser/ + the experiment) instead of the pushed GitHub code: uploaded to the runtime as two zips. "
                                                             "With --notebook-only the zips are written next to the notebook, to upload by hand")
    sub.add_parser("import-benchmarks", help="show the original run (benchmarks/*.json) as a run of ifeval_lora_grpo")
    u = sub.add_parser("ui")
    u.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    if args.cmd == "ui":
        from ui.server import serve
        return serve(args.port)
    if args.cmd == "new":
        print("created", scaffold(args.name, args.stages.split(","), args.model, args.description, args.dataset, args.files, args.format))
        return
    if args.cmd == "colab":
        from experiment_engine import colab
        st = args.stages.split(",") if args.stages else None
        if args.notebook_only:
            return print("notebook:", colab.write_notebook(args.name, args.smoke, args.set, args.run_id, st, args.local_code))
        import time
        job = colab.resume(args.resume) if args.resume else colab.start(args.name, args.smoke, args.set, args.run_id, st, local_code=args.local_code)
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
    if args.cmd == "import-benchmarks":
        from laser.legacy import import_benchmarks
        print("imported", *import_benchmarks())
        return
    cli.dispatch(args)


if __name__ == "__main__":
    main()
