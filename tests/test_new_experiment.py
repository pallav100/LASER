"""Creating an experiment: `run.py new` (scaffold) and the dataset lookups behind the UI's New experiment form.

    python tests/test_new_experiment.py

No network: the dataset's file list is passed in and files are read from a temporary folder. Generic on purpose: synthetic
columns and stages, nothing from the shipped experiments.
"""
import ast
import csv
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

import _tiny  # noqa: F401  (paths)

import run
from laser_engine import hf_dataset


def refused(fn, words):
    try:
        fn()
    except (SystemExit, ValueError) as e:
        assert any(w in str(e) for w in words), (words, str(e))
        return
    raise AssertionError(f"accepted, expected a refusal mentioning {words}")


tmp = Path(tempfile.mkdtemp())
run.ROOT = tmp


def load_scoring(folder):
    spec = importlib.util.spec_from_file_location("scoring_" + folder.name, folder / "eval" / "scoring.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- scaffold without DPO: prompt / answer columns only ----------------------------------------------------------
f = run.scaffold("plain", ["lora_sft", "grpo", "grpo"], "o/model", "desc", "o/data", "data/train.parquet", "q", "a")
src = (f / "experiment.py").read_text()
ast.parse(src)
assert 'files=\'data/train.parquet\'' in src and 'repo_id="o/data"' in src and 'base_model="o/model"' in src
assert 'Stage("grpo2", "grpo", dataset=train, reward=reward)' in src and 'Stage("lora_sft", "lora_sft", dataset=train)' in src, "repeated methods get numbered names; GRPO gets the reward"
sc = load_scoring(f)
rec = sc.to_record({"q": "2+3?", "a": "so 5"})
assert rec == {"prompt": "2+3?\n", "response": "so 5", "meta": {"answer": "5"}} and "chosen" not in rec
assert sc.reward(rec, "it is 5") == 1.0 and sc.reward(rec, "it is 6") == 0.0
print("scaffold without DPO OK")

# ---- scaffold with DPO: chosen / rejected columns -----------------------------------------------------------------
f = run.scaffold("pref", ["lora_sft", "dpo"], "o/model", "desc", "o/data", "d.jsonl", "q", "a", "good", "bad")
rec = load_scoring(f).to_record({"q": "hi", "a": "1", "good": "hello", "bad": "go away"})
assert rec["chosen"] == "hello" and rec["rejected"] == "go away", "DPO records carry chosen and rejected"
refused(lambda: run.scaffold("nodpo", ["dpo"], "o/m", "d", "o/d", "d.jsonl", "q", "a"), ["chosen and rejected"])
refused(lambda: run.scaffold("halfdpo", ["dpo"], "o/m", "d", "o/d", "d.jsonl", "q", "a", "good", None), ["chosen and rejected"])
refused(lambda: run.scaffold("baddpo", ["dpo"], "o/m", "d", "o/d", "d.jsonl", "q", "a", "go od", "bad"), ["letters, digits"])
print("scaffold with DPO OK")

# ---- scaffold refusals ----------------------------------------------------------------------------------------------
refused(lambda: run.scaffold("Bad-Name", ["grpo"], "o/m", "d"), ["experiment name"])
refused(lambda: run.scaffold("x1", ["grpo"], "not-an-id", "d"), ["owner/name"])
refused(lambda: run.scaffold("x2", ["grpo"], "o/m", "d", "o/d", "f.jsonl", "my col", "a"), ["column names"])
refused(lambda: run.scaffold("plain", ["grpo"], "o/m", "d"), ["already exists"])
print("scaffold refusals OK")

# ---- the dataset's readable files, train first --------------------------------------------------------------------
listed = ["README.md", "data/test-0.parquet", "data/train-1.parquet", "data/train-0.parquet", "extra/notes.txt", "valid.jsonl", "raw.csv"]
assert hf_dataset.data_files("o/d", listed) == ["data/train-0.parquet", "data/train-1.parquet", "raw.csv", "data/test-0.parquet", "valid.jsonl"]
assert hf_dataset.data_files("o/d", ["README.md"]) == []
print("data files OK")

# ---- one file's columns (and a sample row where cheap) --------------------------------------------------------------
store = tmp / "store" / "datasets" / "o" / "d"
store.mkdir(parents=True)
(store / "t.jsonl").write_text(json.dumps({"q": "a long question " * 10, "a": 7}) + "\n" + json.dumps({"q": "x", "a": 1}) + "\n")
with open(store / "t.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([["q", "a"], ["what?", "3"]])
import pyarrow as pa
import pyarrow.parquet as pq
pq.write_table(pa.table({"q": ["x"], "a": ["y"], "extra": [1]}), store / "t.parquet")
opener = lambda path, mode: open(tmp / "store" / path, mode)

j = hf_dataset.columns("o/d", "t.jsonl", opener)
assert j["columns"] == ["q", "a"] and j["sample"]["a"] == "7" and j["sample"]["q"].endswith("…") and len(j["sample"]["q"]) <= 61, "sample values are shortened"
assert hf_dataset.columns("o/d", "t.csv", opener) == {"columns": ["q", "a"], "sample": {"q": "what?", "a": "3"}}
assert hf_dataset.columns("o/d", "t.parquet", opener) == {"columns": ["q", "a", "extra"], "sample": {}}, "parquet: schema only"
refused(lambda: hf_dataset.columns("o/d", "notes.txt", opener), [".jsonl"])
print("columns OK")

shutil.rmtree(tmp)
print("ALL OK")
