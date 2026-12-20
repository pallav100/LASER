"""Entry point for benchmarking IFEval inference shards with Google's official scorer.

    python experiments/ifeval_lora_grpo/eval/evaluation.py --results_dir inference_results [--output_dir benchmarks]

Metrics:
  1. Prompt-level accuracy (strict and loose): prompts whose instructions are ALL followed / total prompts.
  2. Instruction-level accuracy (strict and loose), per instruction id: followed / total prompts that have it.
  3. Compositional decay (strict): accuracy against the number of different instruction kinds in the prompt.

The metrics are written to <output_dir>/benchmark_<checkpoint>_<timestamp>.json, next to the per-prompt
results (eval_results_<strict|loose>_<checkpoint>_<timestamp>.jsonl).
"""
import argparse
import json
import sys
import types
from collections import defaultdict
from datetime import datetime
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
BENCHMARKS_DIR = EVAL_DIR.parents[2] / "benchmarks"

# The official modules import each other as `instruction_following_eval.<module>`. This folder is that
# package, so register it under that name instead of editing the official files.
_package = types.ModuleType("instruction_following_eval")
_package.__path__ = [str(EVAL_DIR)]
sys.modules["instruction_following_eval"] = _package

from instruction_following_eval import evaluation_lib  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def checkpoint_name(shard: Path) -> str:
    """<checkpoint>_<timestamp>_<shard>.jsonl -> <checkpoint> (the name itself may contain underscores)."""
    parts = shard.stem.rsplit("_", 2)
    return parts[0] if len(parts) == 3 else "unknown"


def instruction_accuracy(outputs):
    """instruction id -> [followed, total], plus the overall [followed, total]."""
    per_id = defaultdict(lambda: [0, 0])
    overall = [0, 0]
    for output in outputs:
        for instruction_id, followed in zip(output.instruction_id_list, output.follow_instruction_list):
            per_id[instruction_id][0] += followed
            per_id[instruction_id][1] += 1
            overall[0] += followed
            overall[1] += 1
    return per_id, overall


def compositional_decay(outputs):
    """Number of different instruction kinds in a prompt -> [prompts that followed all of them, prompts].

    Uses the strict results. An instruction kind that appears twice in a prompt counts once, and is
    followed only if every occurrence was followed.
    """
    by_kinds = defaultdict(lambda: [0, 0])
    for output in outputs:
        followed = {}  # instruction id -> followed every time it appears
        for instruction_id, ok in zip(output.instruction_id_list, output.follow_instruction_list):
            followed[instruction_id] = followed.get(instruction_id, True) and ok
        by_kinds[len(followed)][0] += all(followed.values())
        by_kinds[len(followed)][1] += 1
    return by_kinds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True, help="path to the folder containing the inference shards (.jsonl)")
    ap.add_argument("--output_dir", default=str(BENCHMARKS_DIR),
                    help="folder for the per-prompt strict/loose results (default: benchmarks/)")
    args = ap.parse_args()

    folder = Path(args.results_dir)
    shards = list(folder.glob("*.jsonl"))
    if not shards:
        raise SystemExit(f"No .jsonl files found in {folder}")
    checkpoints = {checkpoint_name(shard) for shard in shards}
    if len(checkpoints) > 1:
        raise SystemExit(f"Shards from several checkpoints in {folder}: {sorted(checkpoints)}. Use one folder per checkpoint.")
    checkpoint = checkpoints.pop()

    examples = {}            # prompt -> InputExample
    prompt_to_response = {}  # prompt -> response (the official scorer looks responses up by prompt text)
    for shard in shards:                      # every .jsonl file in the folder
        for row in _read_jsonl(shard):        # every prompt (row) in the file
            examples[row["prompt"]] = evaluation_lib.InputExample(
                key=row["key"],
                instruction_id_list=row["instruction_id_list"],
                prompt=row["prompt"],
                kwargs=row["kwargs"],
            )
            prompt_to_response[row["prompt"]] = row["response"]
    inputs = list(examples.values())

    outputs = {
        "strict": [evaluation_lib.test_instruction_following_strict(i, prompt_to_response) for i in inputs],
        "loose": [evaluation_lib.test_instruction_following_loose(i, prompt_to_response) for i in inputs],
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_time = datetime.now().strftime("%Y%m%dT%H%M%S")
    prompt_files = {}
    for mode, outs in outputs.items():
        path = out_dir / f"eval_results_{mode}_{checkpoint}_{run_time}.jsonl"
        evaluation_lib.write_outputs(str(path), outs)
        prompt_files[mode] = path.name

    def share(followed, total):
        return {"followed": followed, "total": total, "accuracy": followed / total}

    prompt_level = {}
    for mode, outs in outputs.items():
        prompt_level[mode] = share(sum(o.follow_all_instructions for o in outs), len(outs))

    stats = {mode: instruction_accuracy(outs) for mode, outs in outputs.items()}
    per_instruction = {
        instruction_id: {mode: share(stats[mode][0][instruction_id][0], stats[mode][0][instruction_id][1]) for mode in outputs}
        for instruction_id in sorted(stats["strict"][0])
    }
    overall = {mode: share(*stats[mode][1]) for mode in outputs}

    decay = {
        str(kinds): {"prompts": total, "all_followed": passed, "accuracy": passed / total}
        for kinds, (passed, total) in sorted(compositional_decay(outputs["strict"]).items())
    }

    report = {
        "checkpoint": checkpoint,
        "timestamp": run_time,
        "results_dir": str(folder),
        "num_shards": len(shards),
        "num_prompts": len(inputs),
        "per_prompt_results": prompt_files,
        "prompt_level_accuracy": prompt_level,                  # all instructions followed / prompts
        "instruction_level_accuracy": {"per_instruction": per_instruction, "overall": overall},
        "compositional_decay_strict": decay,                    # by number of different instruction kinds
    }
    report_path = out_dir / f"benchmark_{checkpoint}_{run_time}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
