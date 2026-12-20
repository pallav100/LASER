"""Tokens for the Colab backend, kept in one local file: credentials.json in the project folder (git-ignored, mode 600).
The UI reads and writes it; nothing is sent anywhere except the Hugging Face token to your own Colab session."""
import json
import os

from laser.paths import ROOT

PATH = ROOT / "credentials.json"
FIELDS = ("hf_token",)


def load() -> dict:
    try:
        return json.loads(PATH.read_text())
    except (OSError, ValueError):
        return {}


def save(**updates):
    """Set the given fields; empty values are ignored (use clear() to remove one)."""
    data = load()
    data.update({k: v.strip() for k, v in updates.items() if k in FIELDS and isinstance(v, str) and v.strip()})
    fd = os.open(PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)


def clear(*fields):
    data = {k: v for k, v in load().items() if k not in fields}
    fd = os.open(PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)


def repo(experiment: str) -> str:
    """The Hugging Face repo the user entered for an experiment (kept on this machine, in credentials.json), or ""."""
    return (load().get("hf_repos") or {}).get(experiment, "")


def save_repo(experiment: str, hf_repo: str):
    data = load()
    data["hf_repos"] = {**(data.get("hf_repos") or {}), experiment: hf_repo.strip()}
    fd = os.open(PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)


def get(field: str):
    return load().get(field) or (os.environ.get("HF_TOKEN") if field == "hf_token" else None)


def _mask(v):
    return None if not v else (v[:3] + "…" + v[-4:] if len(v) > 12 else "set")


def status() -> dict:
    """What the UI may see: a masked token, never the full secret."""
    import importlib.util
    import shutil
    return {"hf_token": _mask(get("hf_token")), "file": str(PATH.relative_to(ROOT)),
            "uvx": bool(shutil.which("uvx")), "mcp": importlib.util.find_spec("mcp") is not None}
