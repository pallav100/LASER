"""The code of a run as two zips, so the Colab VM runs exactly what is on this machine (no git push, no GitHub install):

    laser_code.zip        laser/ (the package) + pyproject.toml + code_manifest.json (git commit, locally modified files, time)
    experiment_code.zip   experiments/<name>/ (experiment.py, its helper modules, scorer files, README)

Both unzip into /content/laser on the VM (laser/ and experiments/<name>/ side by side), where every phase starts, so
`from laser import runner` and the experiment's own imports resolve with no pip install of laser.
They are uploaded to /content under the names below: by hand (the notebook asks for them) or by the Colab session (the same step, automated).
"""
import io
import json
import subprocess
import zipfile
from datetime import datetime

from laser.paths import ROOT

LASER_ZIP_PATH = "/content/laser_code.zip"
EXPERIMENT_ZIP_PATH = "/content/experiment_code.zip"
SKIP_DIRS = {"inference_results", "dataset", "__pycache__"}
SKIP_FILES = {"notebook.ipynb", "original_notebook.ipynb", "results.json"}      # the author's reference run: shown in the UI, not needed on the VM


def _git(*args):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.rstrip("\n") if r.returncode == 0 else ""      # no strip(): `git status` lines start with a space


def manifest() -> dict:
    """Which code this is. Local changes are not in git, so the run records what was modified."""
    changed = [line[3:] for line in _git("status", "--porcelain", "--", "laser", "pyproject.toml", "experiments").splitlines()]
    return {"git_commit": _git("rev-parse", "HEAD").strip() or None, "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD").strip() or None,
            "modified_files": changed, "created": datetime.now().isoformat(timespec="seconds")}


def _files(folder):
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and not SKIP_DIRS & set(p.relative_to(folder).parts) and p.suffix not in (".pyc", ".bak") and p.name != ".DS_Store" and p.name not in SKIP_FILES)


def laser_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT / "pyproject.toml", "pyproject.toml")
        for p in _files(ROOT / "laser"):
            z.write(p, p.relative_to(ROOT))
        z.writestr("code_manifest.json", json.dumps(manifest(), indent=2))
    return buf.getvalue()


def experiment_zip(experiment: str) -> bytes:
    folder = ROOT / "experiments" / experiment
    if not (folder / "experiment.py").exists():
        raise SystemExit(f"no experiment '{experiment}'")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in _files(folder):
            z.write(p, p.relative_to(ROOT))
    return buf.getvalue()


def write_zips(experiment: str, dest) -> list:
    """Write laser_code.zip and experiment_code.zip into `dest` (the names the notebook looks for) and return their paths."""
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for name, data in (("laser_code.zip", laser_zip()), ("experiment_code.zip", experiment_zip(experiment))):
        (dest / name).write_bytes(data)
        out.append(dest / name)
    return out
