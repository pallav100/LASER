"""Saving results to the experiment's Hugging Face repo (Experiment.hf_repo). Common to every experiment; nothing here is experiment specific.

    <repo>/<Stage.checkpoint_path>/        the trained (merged) model of a stage, with its train_result.json     default: <stage>/checkpoint
    <repo>/<Stage.eval_path>/              responses.jsonl + metrics.json of that stage's evaluation               default: <stage>/eval
    <repo>/<EvalSpec.base_path>/           the same for the base model                                             default: base/eval
    <repo>/benchmark_summary.json          every evaluation side by side
Reading is the reverse: before training or evaluating, a run looks in the repo and downloads what is already there (pull below), so a clone
reproduces the published results instead of recomputing them. Public repos need no token to read.
Needs a write token to save: $HF_TOKEN or the Colab secret HF_TOKEN. A finished upload leaves a marker file, so a re-run uploads only what is missing.
"""
import os
import shutil
import tempfile
import time
from pathlib import Path

from .models import log


def token():
    t = os.environ.get("HF_TOKEN")
    if not t:
        try:
            from google.colab import userdata
            t = userdata.get("HF_TOKEN")
        except Exception:
            t = None
    return t


def api():
    from huggingface_hub import HfApi
    return HfApi(token=token())


def prepare(repo):
    """Before any GPU time is spent: can this run save to the repo? A token exists and the repo can be written (created if missing).
    False (with the reason in the log) means: results are restored from the repo where it has them, and everything else stays local.
    To save to your own repo, set LASER_HF_REPO=<owner/name> (it replaces Experiment.hf_repo for the run)."""
    if not token():
        log(f"hf_repo={repo}: no HF_TOKEN, so nothing is saved there; results stay in training_runs/. Set HF_TOKEN (a write token) to save")
        return False
    try:
        api().create_repo(repo, repo_type="model", exist_ok=True)
    except Exception as e:
        log(f"hf_repo={repo}: cannot create or write it ({type(e).__name__}: {str(e)[:150]}), so nothing is saved there. "
            f"Set LASER_HF_REPO=<your-user>/<name> to save to your own repo")
        return False
    return True


_FILES = {}


def files(repo):
    """Every file path in the repo ([] if it cannot be read). Listed once per process."""
    if repo not in _FILES:
        try:
            _FILES[repo] = list(api().list_repo_files(repo, repo_type="model"))
        except Exception as e:
            log(f"hugging face repo {repo} not readable ({type(e).__name__}); nothing is restored from it")
            _FILES[repo] = []
    return _FILES[repo]


def has(repo, path):
    """The repo holds the file `path`, or any file under the folder `path`."""
    return any(f == path or f.startswith(path.rstrip("/") + "/") for f in files(repo))


def pull(repo, src, local, skip=()):
    """Download the folder `src` of the repo (or the single file `src`) to `local`, without a second copy on disk."""
    from huggingface_hub import hf_hub_download
    local = Path(local)
    names = [f for f in files(repo) if f == src or f.startswith(src.rstrip("/") + "/")]
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=local.parent))
    try:
        for f in names:
            if Path(f).name not in skip:
                hf_hub_download(repo, f, repo_type="model", local_dir=tmp, token=token())
        if (tmp / src).is_dir():
            if local.exists():
                shutil.rmtree(local)
            shutil.move(str(tmp / src), str(local))
        else:
            shutil.move(str(tmp / src), str(local))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"restored {src} from https://huggingface.co/{repo}")


def push(repo, local, dest, marker=None):
    """Upload a folder or a file to <repo>/<dest> (3 attempts). With `marker`, skip if it exists and create it afterwards."""
    local = Path(local)
    if marker and Path(marker).exists():
        return
    for attempt in range(3):
        try:
            if local.is_dir():
                api().upload_folder(folder_path=str(local), repo_id=repo, path_in_repo=dest, commit_message=f"upload {dest}")
            else:
                api().upload_file(path_or_fileobj=str(local), path_in_repo=dest, repo_id=repo, commit_message=f"upload {dest}")
            log(f"saved to https://huggingface.co/{repo}/tree/main/{dest}")
            if marker:
                Path(marker).write_text(dest)
            return
        except Exception as e:
            log(f"upload of {dest} failed ({type(e).__name__}: {str(e)[:120]}), attempt {attempt + 1}/3")
            time.sleep(10 * (attempt + 1))
    raise SystemExit(f"could not upload {dest} to {repo}; re-run to retry (finished work is kept)")
