"""A run saves to the experiment's Hugging Face repo and a later run on a clean machine restores from it instead of recomputing (no network: the repo is a folder).

    python tests/test_hub_restore.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("LASER_HOME", str(ROOT))
sys.path.insert(0, str(ROOT))

from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from laser import DatasetSpec, EvalSpec, Experiment, Stage, datasets, hub, paths, runner

tmp = Path(tempfile.mkdtemp())
remote = tmp / "hf_repo"
remote.mkdir()


def fake_push(repo, local, dest, marker=None):
    local = Path(local)
    if marker and Path(marker).exists():
        return
    target = remote / dest
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(local, target, dirs_exist_ok=True) if local.is_dir() else shutil.copy(local, target)
    if marker:
        Path(marker).write_text(dest)


def fake_pull(repo, src, local, skip=()):
    local = Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    s = remote / src
    if s.is_dir():
        shutil.copytree(s, local, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*skip))
    else:
        shutil.copy(s, local)
    pulled.append(src)


hub.prepare = lambda repo: True
hub.push = fake_push
hub.pull = fake_pull
hub.files = lambda repo: [str(p.relative_to(remote)) for p in remote.rglob("*") if p.is_file()]
pulled = []

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                     num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512))
model.generation_config.eos_token_id = tok.eos_token_id
tiny = tmp / "tiny"
model.save_pretrained(tiny)
tok.save_pretrained(tiny)
runner.resolve_model = lambda repo, name=None: str(tiny)
rows = [{"prompt": f"Say yes {i}.", "response": "yes", "chosen": "yes", "rejected": "no", "meta": {}} for i in range(24)]
datasets.fetch_rows = lambda spec: rows
ds = DatasetSpec("test/tiny-data", "x.jsonl")


def make():
    return Experiment(name="restore", base_model="test/tiny", hf_repo="owner/name",
                      stages=[Stage("sft", "lora_sft", ds, params=dict(dtype="float32", epochs=1, max_steps=2, batch_size=2, grad_accum=1, max_len=128))],
                      eval=EvalSpec(ds, "reward_mean", dict(reward="exact"), max_new_tokens=8, before_training=True))


from laser import register_reward


@register_reward("exact")
def exact(record, response):
    return 1.0


def run(runs_dir, **kw):
    paths.RUNS_DIR = runner.RUNS_DIR = runs_dir
    return runner.run_experiment(make(), run_id="r", **kw)


first = run(tmp / "first")
assert (remote / "sft/checkpoint/config.json").exists() and (remote / "sft/checkpoint/train_result.json").exists(), "checkpoint saved"
assert (remote / "base/eval/metrics.json").exists() and (remote / "sft/eval/metrics.json").exists() and (remote / "benchmark_summary.json").exists(), "evaluations saved"

second = run(tmp / "second")      # a clean machine: nothing local, everything in the repo
summary = json.loads((second / "benchmark_summary.json").read_text())
assert set(summary) == {"base", "sft"}, summary
assert (second / "stages/sft/result.json").exists(), "the training record is restored"
assert not (second / "stages/sft/checkpoint").exists(), "weights are not downloaded when every evaluation is already there"
assert (second / "benchmarks/sft/metrics.json").exists() and (second / "benchmarks/base/metrics.json").exists(), "the evaluations are local too, for the UI"
assert not any("config.json" in p for p in pulled), pulled
print("restored from the repo:", pulled)

third = run(tmp / "third", overrides=["sft.lr=1e-3"])      # changed parameters: nothing is taken from the repo
assert (third / "stages/sft/checkpoint").exists(), "a run with overrides trains for itself"
pulled.clear()
fourth = run(tmp / "fourth", overrides=["hf_repo=someone/own-repo"])      # your own repo only changes where results are saved and restored from
assert pulled and not (fourth / "stages/sft/checkpoint").exists(), "a repo override still restores"
print("hub restore test OK")
