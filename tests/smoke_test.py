"""End-to-end CPU check of the framework with a tiny random-weight model (no downloads, takes ~1 minute).

    python tests/smoke_test.py
Runs lora_sft -> dpo -> grpo with a toy reward on synthetic data, evaluates after each, then `compare`.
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

import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from laser import DatasetSpec, EvalSpec, Experiment, Stage, register_metric, register_reward, runner, datasets
from laser import paths
from laser.compare import comparison_table

tmp = Path(tempfile.mkdtemp())
paths.RUNS_DIR = runner.RUNS_DIR = __import__("laser.compare", fromlist=["x"]).RUNS_DIR = tmp / "training_runs"

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")   # from the Hugging Face cache
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512)
model = Qwen2ForCausalLM(cfg)
model.generation_config.eos_token_id = tok.eos_token_id
tiny = tmp / "tiny"
model.save_pretrained(tiny)
tok.save_pretrained(tiny)

rows = [{"prompt": f"Say yes {i}.", "response": "yes", "chosen": "yes", "rejected": "no", "meta": {}} for i in range(24)]


_n = iter(range(10**9))


@register_reward("contains_yes")
def contains_yes(record, response):
    return float(next(_n) % 2)        # 0, 1, 0, 1 in call order: every group has reward spread, so GRPO always updates


calls = []


@register_metric("avg_chars")
def avg_chars(records, responses):
    return {"avg_chars": sum(len(r) for r in responses) / len(responses)}


def flipped_advantages(rewards, a):      # override of the built-in GRPO advantage (a custom flavour)
    calls.append("advantages")
    return -(rewards - rewards.mean(dim=1, keepdim=True))


ds = DatasetSpec("test/tiny-data", "x.jsonl", clean=lambda recs: recs[:20])
datasets.fetch_rows = lambda spec: rows          # no network: the Hub download is replaced by the synthetic rows
runner.resolve_model = lambda repo, name=None: str(tiny)   # ... and the model download by the tiny model
exp = Experiment(
    name="smoke", base_model="test/tiny",
    stages=[Stage("sft", "lora_sft", ds, params=dict(dtype="float32"), exclude_metrics=["accuracy"]),
            Stage("dpo", "dpo", ds, params=dict(dtype="float32"), eval=False),
            Stage("grpo", "grpo", ds, reward="contains_yes", params=dict(dtype="float32"),
                  metrics=[lambda recs, resps: {"short_share": sum(len(r) < 20 for r in resps) / len(resps)}],
                  overrides={"advantages": flipped_advantages},
                  before=lambda i: calls.append("before"), after=lambda i: calls.append(("after", Path(i["checkpoint"]).exists())))],
    eval=EvalSpec(ds, "reward_mean", dict(reward="contains_yes"), max_new_tokens=8, metrics=["avg_chars"],
                  after=lambda i: calls.append(("eval", i["label"]))),
)
run_dir = runner.run_experiment(exp, run_id="r1", smoke=True)
runner.run_experiment(exp, run_id="r1", smoke=True)          # resume: everything skipped
print(comparison_table("smoke"))
assert (run_dir / "stages/grpo/checkpoint/model.safetensors").exists()
assert any("loss" in h for h in json.loads((run_dir / "stages/grpo/result.json").read_text())["history"]), "GRPO never updated"
summary = json.loads((run_dir / "benchmark_summary.json").read_text())
assert set(summary) == {"base", "sft", "grpo"}, summary.keys()          # dpo: eval=False
assert "accuracy" not in summary["sft"] and "accuracy" in summary["base"]   # excluded only at sft
assert "short_share" in summary["grpo"] and "short_share" not in summary["base"]   # grpo-only metric
assert "avg_chars" in json.loads((run_dir / "benchmark_summary.json").read_text())["grpo"]
assert "advantages" in calls and "before" in calls and ("after", True) in calls and ("eval", "grpo") in calls, calls
try:
    Stage("x", "lora_sft", ds, overrides={"nope": len})
    exp.stages.append(Stage("bad", "lora_sft", ds, overrides={"nope": len}))
    runner.run_experiment(exp, run_id="r2", smoke=True)
    raise AssertionError("bad override accepted")
except SystemExit as e:
    print("rejected:", e)
shutil.rmtree(tmp)
print("SMOKE TEST OK")
