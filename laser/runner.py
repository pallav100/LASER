"""The orchestrator: runs the stages in order, evaluates after each, saves everything under
training_runs/<experiment>/<run_id>/

    config.json                      the resolved experiment (with overrides)
    stages/<stage>/checkpoint/       merged model       stages/<stage>/result.json  training summary + history
    benchmarks/<label>/responses.jsonl  model outputs   benchmarks/<label>/metrics.json  metrics (label = "base" or a stage name)
    benchmark_summary.json           {label: metrics}   -> what `compare` reads
Re-running with the same --run_id skips finished stages and evaluations (resume).
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from . import datasets, evals, methods, rewards  # noqa: F401  (register the built-ins)
from . import hub
from .inference import generate
from .models import free_gpu, log, resolve_model
from .paths import EXPERIMENTS_DIR, RUNS_DIR
from .registry import EVALUATORS, METHODS, METRICS, REWARDS
from .spec import HF_ID, EvalResult, Experiment, ref_name


def list_experiments() -> list[str]:
    return sorted(p.parent.name for p in EXPERIMENTS_DIR.glob("*/experiment.py") if not p.parent.name.startswith("_"))


def load_experiment(name: str) -> Experiment:
    """Import experiments/<name>/experiment.py (it may register rewards, metrics, ...) and return its `experiment`."""
    path = EXPERIMENTS_DIR / name / "experiment.py"
    if not path.exists():
        raise SystemExit(f"no experiment '{name}'. Found: {list_experiments()}")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path, submodule_search_locations=[str(path.parent)])   # a package, so it can import its own helpers
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.experiment


def _coerce(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text


def apply_overrides(exp: Experiment, overrides: list[str], smoke: bool):
    """--set grpo.steps=100 --set eval.max_new_tokens=512 ; smoke shrinks data and training."""
    for st in exp.stages:
        meta = METHODS.meta[ref_name(st.method)] if isinstance(st.method, str) else {}
        st.params = {**st.params, **meta.get("smoke", {})} if smoke else st.params
        if smoke:
            for ds in (st.dataset,):
                if ds:
                    ds.limit = min(ds.limit or 10**9, 16)
    if smoke:
        for spec in exp.eval.specs():
            spec.limit = min(spec.limit or 10**9, 4)
            spec.max_new_tokens = min(spec.max_new_tokens, 32) if spec.max_new_tokens else None
        exp.eval.max_new_tokens = min(exp.eval.max_new_tokens, 32)
    for item in overrides:
        key, value = item.split("=", 1)
        if key == "hf_repo":      # --set hf_repo=<user>/<name>: save to and restore from your own repo
            if not HF_ID.match(value):
                raise SystemExit(f"--set {item}: a Hugging Face repo is 'owner/name'")
            exp.hf_repo = value
            continue
        target, param = key.split(".", 1)
        if target == "eval":
            setattr(exp.eval, param, _coerce(value))
        else:
            stage = next((s for s in exp.stages if s.name == target), None)
            if stage is None:
                raise SystemExit(f"--set {item}: no stage '{target}' (stages: {[s.name for s in exp.stages]})")
            stage.params[param] = _coerce(value)


def _config_dict(exp, overrides, smoke):
    d = asdict(exp)
    d["overrides"], d["smoke"] = overrides, smoke
    return json.loads(json.dumps(d, default=ref_name))


def _metric(fn, records, responses, ctx):
    """A metric is fn(records, responses). With a `ctx` parameter it also gets (see laser/evals/__init__.py):
    label, n_tokens (per response), max_new_tokens (each response's benchmark cap) and summary (metrics of earlier evaluations)."""
    return fn(records, responses, ctx) if "ctx" in inspect.signature(fn).parameters else fn(records, responses)


def _evaluate(exp, label, model_path, run_dir, records, summary, extra=(), exclude=()):
    """extra: metrics for this evaluation only (on top of EvalSpec.metrics); exclude: metric names dropped."""
    out = run_dir / "benchmarks" / label
    mfile = out / "metrics.json"
    if mfile.exists():
        log(f"eval '{label}' already done, skipping")
        summary[label] = json.loads(mfile.read_text())["metrics"]
        return
    out.mkdir(parents=True, exist_ok=True)
    e = exp.eval
    specs = {s.name: s for s in e.specs()}      # benchmarks may have their own caps: generate per cap group
    owner = [specs.get((r.get("meta") or {}).get("benchmark")) for r in records]
    caps = [(getattr(sp, "max_new_tokens", None) or e.max_new_tokens, getattr(sp, "max_model_len", None) or e.max_model_len) for sp in owner]
    responses, ntokens = [None] * len(records), [0] * len(records)
    for cap in sorted(set(caps)):
        idx = [i for i, c in enumerate(caps) if c == cap]
        texts, counts = generate(model_path, [records[i]["prompt"] for i in idx], "auto", cap[0], cap[1], sampling=e.sampling, return_tokens=True)
        for i, t, n in zip(idx, texts, counts):
            responses[i], ntokens[i] = t, n
    with (out / "responses.jsonl").open("w", encoding="utf-8") as f:
        for r, resp, n in zip(records, responses, ntokens):
            f.write(json.dumps({**r, "response": resp, "n_tokens": n}, ensure_ascii=False, default=str) + "\n")
    ctx = {"label": label, "n_tokens": ntokens, "max_new_tokens": [c[0] for c in caps], "summary": summary}
    fn = EVALUATORS.get(e.evaluator)
    res = fn(records, responses, ctx=ctx, **e.params) if "ctx" in inspect.signature(fn).parameters else fn(records, responses, **e.params)
    res = res if isinstance(res, EvalResult) else EvalResult(metrics=dict(res))
    for metric in ["token_usage", *e.metrics, *extra]:          # token usage always, EvalSpec.metrics, plus this stage's own
        res.metrics.update(_metric(METRICS.get(metric), records, responses, ctx))
    res.metrics = {k: v for k, v in res.metrics.items() if k not in exclude}
    mfile.write_text(json.dumps({"label": label, "model": str(model_path), "metrics": res.metrics,
                                 "details": res.details, "per_record_pass": res.per_record_pass}, indent=2))
    summary[label] = res.metrics
    if e.after:
        e.after({"label": label, "metrics": res.metrics, "run_dir": run_dir})
    log(f"eval '{label}': " + ", ".join(f"{k}={v:.3f}" for k, v in list(res.metrics.items())[:4]))


def push_checkpoint(ckpt: Path, repo_id: str):
    """Upload a stage's checkpoint to the given Hugging Face model repo (token: HF_TOKEN env var or Colab secret)."""
    import os
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN")
        except Exception:
            raise SystemExit(f"push_to={repo_id}: set HF_TOKEN (a write token) to upload checkpoints")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(ckpt), repo_id=repo_id, repo_type="model")
    log(f"uploaded {ckpt.parent.name} to https://huggingface.co/{repo_id}")


def _check_needs(st, name, records):
    """Stop before training when the stage lacks what its method needs (METHODS meta `needs`): a reward, or record fields."""
    needs = METHODS.meta.get(name, {}).get("needs", [])
    if "reward" in needs and not st.reward:
        raise SystemExit(f"stage '{st.name}': {name} trains against a reward: set Stage(reward=...)")
    fields = [k for k in needs if k != "reward"]
    if fields and not records:
        raise SystemExit(f"stage '{st.name}': {name} needs training records with {fields}: set Stage(dataset=...)")
    missing = sorted({k for r in records for k in fields if k not in r})
    if missing:
        raise SystemExit(f"stage '{st.name}': {name} needs every record to have {fields}; missing {missing}. Add them in the dataset's format function")


def select_phases(exp: Experiment, stages):
    """stages: None (everything) or tokens: 'base' / 'eval:base' (score the base model), '<stage>' (train + score it),
    'train:<stage>' (train only), 'eval:<stage>' (score only). Returns (train(name), evaluate(label))."""
    sel, names = set(stages or []), {s.name for s in exp.stages}
    for t in sel:
        kind, _, name = t.rpartition(":")
        if (kind not in ("", "train", "eval")) or name not in names | {"base"} or (kind == "train" and name == "base"):
            raise SystemExit(f"--stages {t}: use base, <stage>, train:<stage> or eval:<stage> (stages: {sorted(names)})")
    return (lambda n: not sel or n in sel or f"train:{n}" in sel), (lambda n: not sel or n in sel or f"eval:{n}" in sel)


def _save_eval(exp, run_dir, label, path, smoke):
    """Save the evaluation of `label` (base or a stage) to the experiment's Hugging Face repo."""
    if not exp.hf_repo or smoke or not (run_dir / "benchmarks" / label / "metrics.json").exists():
        return
    hub.push(exp.hf_repo, run_dir / "benchmarks" / label, path or f"{label}/eval", marker=run_dir / "benchmarks" / label / ".saved_to_hf")
    hub.push(exp.hf_repo, run_dir / "benchmark_summary.json", "benchmark_summary.json")


def _restore_eval(exp, run_dir, label, path):
    """If the evaluation of `label` is in the experiment's Hugging Face repo, take it instead of regenerating."""
    out = run_dir / "benchmarks" / label
    src = path or f"{label}/eval"
    if (out / "metrics.json").exists() or not hub.has(exp.hf_repo, f"{src}/metrics.json"):
        return
    hub.pull(exp.hf_repo, src, out)
    (out / ".saved_to_hf").write_text(src)


def _restore_result(exp, run_dir, st):
    """If the stage's checkpoint is in the repo, take its training record so the stage counts as done (weights come later, only if needed)."""
    done = run_dir / "stages" / st.name / "result.json"
    src = f"{st.checkpoint_path or st.name + '/checkpoint'}/train_result.json"
    if done.exists() or not hub.has(exp.hf_repo, src):
        return False
    hub.pull(exp.hf_repo, src, done)
    (done.parent / ".saved_to_hf").write_text(src)
    return True


def _restore_checkpoint(exp, run_dir, st):
    ckpt = run_dir / "stages" / st.name / "checkpoint"
    if not ckpt.exists():
        hub.pull(exp.hf_repo, st.checkpoint_path or f"{st.name}/checkpoint", ckpt, skip=("train_result.json",))


def run_experiment(exp: Experiment, run_id=None, overrides=(), smoke=False, stages=None, skip_eval=False) -> Path:
    overrides = list(overrides)
    apply_overrides(exp, overrides, smoke)
    if os.environ.get("LASER_HF_REPO"):
        exp.hf_repo = os.environ["LASER_HF_REPO"]      # your own repo instead of the experiment's
    run_id = run_id or datetime.now().strftime("%Y%m%dT%H%M%S") + ("_smoke" if smoke else "")
    run_dir = RUNS_DIR / exp.name / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(_config_dict(exp, overrides, smoke), indent=2))
    sfile = run_dir / "benchmark_summary.json"
    summary = json.loads(sfile.read_text()) if sfile.exists() else {}
    log(f"run {exp.name}/{run_id}")
    train, evaluate = select_phases(exp, stages)
    restore = bool(exp.hf_repo) and not smoke and all(o.startswith("hf_repo=") for o in overrides)      # the repo holds the published run: changed parameters must not reuse its results
    save = bool(exp.hf_repo) and not smoke
    remote = {}                           # stages whose weights are in the repo, not yet downloaded
    if save:
        save = hub.prepare(exp.hf_repo)      # no write access: still restore from the repo, save only locally

    base = resolve_model(exp.base_model)
    eval_records = None if skip_eval else datasets.build_eval_records(exp.eval.dataset)
    if eval_records is not None and exp.eval.before_training and evaluate("base"):
        if restore:
            _restore_eval(exp, run_dir, "base", exp.eval.base_path)
        _evaluate(exp, "base", base, run_dir, eval_records, summary)
        sfile.write_text(json.dumps(summary, indent=2))
        _save_eval(exp, run_dir, "base", exp.eval.base_path, smoke)

    checkpoints, previous = {"base": base}, "base"
    for st in exp.stages:
        start = st.start_from or previous
        ckpt = run_dir / "stages" / st.name / "checkpoint"
        done = ckpt.parent / "result.json"
        if train(st.name):
            if restore and not done.exists() and not ckpt.exists() and _restore_result(exp, run_dir, st):
                remote[st.name] = st
            if not done.exists():       # it will train: its start model must be on disk
                if start in remote:
                    _restore_checkpoint(exp, run_dir, remote.pop(start))
                if "/" in start and start not in checkpoints:      # a Hugging Face checkpoint, e.g. an earlier LoRA model
                    checkpoints[start] = resolve_model(start)
                if start not in checkpoints:
                    raise SystemExit(f"stage '{st.name}' starts from '{start}', which has not run (order matters)")
        checkpoints[st.name], previous = str(ckpt), st.name
        if train(st.name):
            if done.exists():
                log(f"stage '{st.name}' already done, skipping")
            else:
                method = METHODS.get(st.method)
                name = ref_name(st.method)
                params = {**METHODS.meta.get(name, {}).get("defaults", {}), **st.params}
                reward = None
                if st.reward:
                    fn, rp = REWARDS.get(st.reward), st.reward_params
                    reward = lambda record, response, fn=fn, rp=rp: fn(record, response, **rp)
                records = datasets.build_records(st.dataset) if st.dataset else []
                allowed = METHODS.meta.get(name, {}).get("overridable", {})
                if set(st.overrides) - set(allowed):
                    raise SystemExit(f"stage '{st.name}': {name} cannot override {sorted(set(st.overrides) - set(allowed))}; it allows {sorted(allowed) or 'nothing'}")
                if st.reward_shaping and not METHODS.meta.get(name, {}).get("reward_shaping"):
                    raise SystemExit(f"stage '{st.name}': {name} does not take a reward_shaping")
                info = {"stage": st.name, "run_dir": run_dir, "start_model": checkpoints[start], "params": params, "records": records,
                        "hf_repo": exp.hf_repo, "save_to_hf": save}      # hooks save to the repo only when the run does
                if st.before:
                    st.before(info)
                _check_needs(st, name, records)
                log(f"stage '{st.name}' ({name}) from '{start}': {len(records)} records, params {params}")
                started = datetime.now()
                result = method(methods.StageContext(checkpoints[start], str(ckpt), records, params, exp.seed, reward, st.overrides, st.reward_shaping))
                free_gpu()                       # model and optimizer are out of scope: free the GPU before evaluation
                result.update(stage=st.name, method=name, started_from=start, params=params,
                              wall_seconds=(datetime.now() - started).total_seconds())
                done.write_text(json.dumps(result, indent=2, default=str))
                if st.after:
                    st.after({**info, "checkpoint": str(ckpt), "result": result})
            if save and ckpt.exists() and not (ckpt.parent / ".saved_to_hf").exists():
                path = st.checkpoint_path or f"{st.name}/checkpoint"
                hub.push(exp.hf_repo, ckpt, path, marker=ckpt.parent / ".saved_to_hf")
                hub.push(exp.hf_repo, ckpt.parent / "result.json", f"{path}/train_result.json")
            if st.push_to and not (ckpt.parent / "pushed.json").exists():
                push_checkpoint(ckpt, st.push_to)
                (ckpt.parent / "pushed.json").write_text(json.dumps({"repo": st.push_to}))
        if eval_records is not None and st.eval and evaluate(st.name):
            if restore:
                _restore_eval(exp, run_dir, st.name, st.eval_path)
            if restore and not ckpt.exists() and not (run_dir / "benchmarks" / st.name / "metrics.json").exists() \
                    and hub.has(exp.hf_repo, f"{st.checkpoint_path or st.name + '/checkpoint'}/config.json"):
                remote.pop(st.name, None)      # weights needed now: score the published checkpoint
                _restore_checkpoint(exp, run_dir, st)
            _evaluate(exp, st.name, ckpt, run_dir, eval_records, summary, st.metrics, st.exclude_metrics)
            sfile.write_text(json.dumps(summary, indent=2))
            _save_eval(exp, run_dir, st.name, st.eval_path, smoke)
    log(f"done: {run_dir}")
    return run_dir
