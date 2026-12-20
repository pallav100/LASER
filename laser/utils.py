"""The steps of a run on a remote GPU notebook (Colab), as plain functions, so a generated notebook reads like a script someone wrote by hand:

    from laser import utils
    utils.check_gpu()
    utils.install_dependencies()
    exp = utils.configure("my_experiment")
    utils.download_base_model(exp)
    ...
    from laser import runner
    runner.run_experiment(exp, run_id="r1", stages=["train:lp"])          # one phase: foreground in a hand-run notebook

The Colab session (laser_engine/) runs the same phase cell on a background thread, so the kernel stays free to report progress:
    utils.in_background("train:lp", runner.run_experiment, exp, run_id="r1", stages=["train:lp"])
    utils.status("train:lp")                                             # {"done", "exit_code", "alive", "tail"} as JSON

Importing this module needs nothing but the standard library: heavy packages load inside the functions that use them.
"""
import json
import os
import sys
import threading
import traceback
from pathlib import Path

ROOT_VM = "/content/laser"          # where the code of a run is unpacked and where training_runs/ is written
RESULTS_ZIP = "/content/laser_results.zip"
CHUNK = 120000                      # characters of the base64 results zip returned per call of next_chunk()


# ---- setup -----------------------------------------------------------------------------------------------------
def show_code_version():
    """Print which code this run uses and check laser was imported from the unpacked folder (not an older copy)."""
    from laser import runner
    where = Path(runner.__file__).resolve().parent
    assert str(where).startswith(ROOT_VM), f"laser was imported from {where}, not from {ROOT_VM}: restart the runtime and run again"
    manifest = Path(ROOT_VM) / "code_manifest.json"
    print("code:", json.loads(manifest.read_text()) if manifest.exists() else "no manifest")
    print("laser imported from", where)


def check_gpu(allow_cpu=False):
    import shutil
    import subprocess
    name = ""
    if shutil.which("nvidia-smi"):
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
        name = r.stdout.strip() if r.returncode == 0 else ""
    if not name and not allow_cpu:
        raise RuntimeError("no GPU runtime: choose Runtime > Change runtime type > a GPU, then run again")
    print("GPU:", name or "none (smoke test on CPU)")


def _pip(*args, check=True):
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", *args], check=check)


def install_dependencies():
    """vLLM, PEFT and the other packages laser needs. An experiment's own packages come next (Experiment.requirements)."""
    _pip("install", "-q", "vllm", "transformers", "peft", "accelerate", "huggingface_hub", "pyarrow")
    _pip("uninstall", "-y", "-q", "torchao", check=False)          # Colab's old torchao is rejected by some peft versions; nothing here uses it
    print("dependencies installed")


def install_requirements(packages):
    """The packages the experiment's own code needs (Experiment.requirements)."""
    _pip("install", "-q", *packages)
    print("installed", list(packages))


def configure(experiment, overrides=(), smoke=False):
    """Point laser at the unpacked code and load the experiment (with `--set` overrides and smoke applied). Returns the Experiment."""
    os.environ["LASER_HOME"] = ROOT_VM
    os.chdir(ROOT_VM)
    if ROOT_VM not in sys.path:
        sys.path.insert(0, ROOT_VM)
    from laser import runner
    exp = runner.load_experiment(experiment)
    runner.apply_overrides(exp, list(overrides), smoke)
    print(exp.name, "| base model:", exp.base_model, "| stages:", [s.name for s in exp.stages])
    return exp


def check_hf_repo(exp):
    """Write, read back and delete a file in the results repo, before any GPU time is spent."""
    import time
    from huggingface_hub import HfApi, hf_hub_download
    from laser import hub
    token = hub.token()          # $HF_TOKEN, or the Colab secret HF_TOKEN
    if not token:
        raise SystemExit("no Hugging Face token: add a write token as the Colab secret HF_TOKEN (key icon on the left), then run this cell again")
    api = HfApi(token=token)
    api.create_repo(exp.hf_repo, repo_type="model", exist_ok=True)
    name, text = "_check.txt", f"check {time.time()}"
    api.upload_file(path_or_fileobj=text.encode(), path_in_repo=name, repo_id=exp.hf_repo, commit_message="connection check")
    assert open(hf_hub_download(exp.hf_repo, name, token=token, force_download=True)).read() == text
    api.delete_file(name, repo_id=exp.hf_repo, commit_message="remove connection check")
    print("Hugging Face repo OK:", exp.hf_repo)


def download_base_model(exp):
    from laser.models import resolve_model
    print(exp.base_model, "->", resolve_model(exp.base_model))


def download_training_data(exp):
    from laser import datasets
    for spec in {s.dataset.name: s.dataset for s in exp.stages if s.dataset}.values():
        print(spec.repo_id, "->", len(datasets.build_records(spec)), "records after the experiment's cleanup")


def download_eval_data(exp):
    from collections import Counter
    from laser import datasets
    records = datasets.build_eval_records(exp.eval.dataset)
    print("evaluation records per benchmark:", dict(Counter(r["meta"]["benchmark"] for r in records)) if isinstance(exp.eval.dataset, (list, tuple)) else len(records))


# ---- running a phase in the background of the kernel ------------------------------------------------------------
_JOBS = {}          # phase -> {"thread", "log", "done", "exit_code"}
_LOGS = {}          # thread id -> open log file: what a background phase prints goes there, not into whatever cell is open


class _Tee:
    """sys.stdout / sys.stderr: a background phase's output goes to its log file only; every other thread prints as usual."""

    def __init__(self, stream):
        self._stream = stream

    def write(self, s):
        f = _LOGS.get(threading.get_ident())
        if f is None:
            return self._stream.write(s)
        f.write(s)
        f.flush()
        return len(s)

    def flush(self):
        f = _LOGS.get(threading.get_ident())
        return f.flush() if f else self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def log_path(phase):
    return Path(f"/content/laser_{phase.replace(':', '_')}.log")


def in_background(phase, fn, *args, **kwargs):
    """Run fn(*args, **kwargs) on a thread of this kernel and return at once (a cell has a time limit; a phase can take hours).
    Its output goes to a log file; status(phase) reports on it."""
    if phase in _JOBS and _JOBS[phase]["thread"].is_alive():
        raise RuntimeError(f"phase {phase} is already running")
    for stream in ("stdout", "stderr"):
        if not isinstance(getattr(sys, stream), _Tee):
            setattr(sys, stream, _Tee(getattr(sys, stream)))
    log = log_path(phase)
    log.write_text("")
    job = {"log": log, "done": False, "exit_code": None}

    def work():
        _LOGS[threading.get_ident()] = open(log, "a", encoding="utf-8")
        try:
            fn(*args, **kwargs)
            job["exit_code"] = 0
        except BaseException:  # noqa: BLE001 - the traceback goes to the log, where status() reads it
            traceback.print_exc()
            job["exit_code"] = 1
        finally:
            _LOGS.pop(threading.get_ident()).close()
            from .models import free_gpu
            free_gpu()          # phases share this kernel: hand the GPU back before the next one
            job["done"] = True

    job["thread"] = threading.Thread(target=work, name=f"laser:{phase}", daemon=True)
    _JOBS[phase] = job
    job["thread"].start()
    print("started", phase)


def status(phase):
    """Print one JSON line: is the phase done, its exit code (0 = fine), whether its thread is alive, and the end of its log."""
    job = _JOBS.get(phase)
    if job is None:          # the kernel was restarted: nothing of this phase is left
        print(json.dumps({"done": False, "exit_code": None, "alive": False, "tail": ""}))
        return
    tail = job["log"].read_text(errors="replace")[-3000:] if job["log"].exists() else ""
    print(json.dumps({"done": job["done"], "exit_code": job["exit_code"], "alive": job["thread"].is_alive(), "tail": tail}))


# ---- results ---------------------------------------------------------------------------------------------------
def show_curves(experiment, run_id, stages):
    """Training curves per stage: reward, mean response length (tokens) and the share cut off at the length cap, every 5 steps."""
    for stage in stages:
        f = Path(ROOT_VM) / "training_runs" / experiment / run_id / "stages" / stage / "result.json"
        if f.exists():
            history = json.loads(f.read_text())["history"]
            print(f"\n{stage}: step  reward  tokens  truncated")
            for h in history[::5] + history[-1:]:
                print(f"      {h['step']:>4}  {h.get('reward_mean', float('nan')):>6.3f}  {h.get('completion_tokens', float('nan')):>6.0f}  {h.get('truncated', float('nan')):>9.2f}")


def pack_results(experiment, run_id, quiet=False):
    """Zip the run (metrics, responses, histories, phase logs; not model weights). Prints {"files", "chunks", "sha256"} for next_chunk()."""
    import hashlib
    import zipfile
    runs = Path(ROOT_VM) / "training_runs"
    root = runs / experiment / run_id
    if not root.exists():
        print(json.dumps({"files": 0}))
        return
    with zipfile.ZipFile(RESULTS_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file() and "checkpoint" not in p.parts:
                z.write(p, p.relative_to(runs))
        for p in sorted(Path("/content").glob("laser_*.log")):
            z.write(p, f"{experiment}/{run_id}/logs/{p.name}")
    raw = Path(RESULTS_ZIP).read_bytes()
    _CHUNKS["i"] = 0
    n = (((len(raw) + 2) // 3) * 4 + CHUNK - 1) // CHUNK
    info = {"files": len(zipfile.ZipFile(RESULTS_ZIP).namelist()), "chunks": n, "sha256": hashlib.sha256(raw).hexdigest()}
    if not quiet:
        print(json.dumps(info))
    return info


_CHUNKS = {"i": 0}


def download_results(experiment, run_id):
    """Hand-run notebook: pack the run and download the zip through the browser."""
    from google.colab import files
    info = pack_results(experiment, run_id, quiet=True)
    print(info["files"], "files")
    files.download(RESULTS_ZIP)


def next_chunk():
    """The next piece of the results zip, base64 (call it `chunks` times after pack_results)."""
    import base64
    data = base64.b64encode(Path(RESULTS_ZIP).read_bytes()).decode()
    i = _CHUNKS["i"]
    print(data[i * CHUNK:(i + 1) * CHUNK])
    _CHUNKS["i"] = i + 1
