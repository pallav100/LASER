"""Look inside a Hugging Face dataset repo before an experiment is created: its data files and one file's columns.
Used by the UI's New experiment form, so a wrong file or column name is caught here instead of failing on the GPU."""
import csv
import io
import json

SUPPORTED = (".jsonl", ".csv", ".parquet")        # what laser's dataset loader reads (laser/datasets/hub.py)


def _token():
    from laser_engine import credentials
    return credentials.get("hf_token")


def data_files(repo_id, files=None):
    """The repo's files laser can read, train files first. `files`: the repo's file list (default: listed from Hugging Face)."""
    if files is None:
        from huggingface_hub import HfApi
        files = HfApi(token=_token()).list_repo_files(repo_id, repo_type="dataset")
    keep = [f for f in files if f.endswith(SUPPORTED)]
    rank = lambda f: 0 if "train" in f.lower() else 2 if any(w in f.lower() for w in ("test", "valid", "eval")) else 1
    return sorted(keep, key=lambda f: (rank(f), f))


def _short(v, n=60):
    s = v if isinstance(v, str) else json.dumps(v, default=str)
    return s if len(s) <= n else s[:n] + "…"


def columns(repo_id, filename, opener=None):
    """{"columns": [...], "sample": {column: short value}} of one file, reading only its start (parquet: the footer, no sample).
    `opener(path, mode)`: opens a repo path (default: Hugging Face's file system)."""
    if not filename.endswith(SUPPORTED):
        raise ValueError(f"{filename}: laser reads {', '.join(SUPPORTED)} files")
    if opener is None:
        from huggingface_hub import HfFileSystem
        opener = HfFileSystem(token=_token()).open
    path = f"datasets/{repo_id}/{filename}"
    if filename.endswith(".parquet"):
        import pyarrow.parquet as pq
        with opener(path, "rb") as f:
            return {"columns": pq.ParquetFile(f).schema_arrow.names, "sample": {}}
    with opener(path, "rb") as f:
        head = f.read(256 * 1024).decode("utf-8", errors="ignore")
    if filename.endswith(".jsonl"):
        row = json.loads(head.splitlines()[0])
        return {"columns": list(row), "sample": {k: _short(v) for k, v in row.items()}}
    rows = list(csv.reader(io.StringIO(head)))
    sample = dict(zip(rows[0], rows[1])) if len(rows) > 1 else {}
    return {"columns": rows[0], "sample": {k: _short(v) for k, v in sample.items()}}
