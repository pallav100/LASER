"""The IFEval benchmark evaluator of this experiment, registered as `ifeval` with laser's evaluator interface:
fn(records, responses) -> EvalResult (metrics, per-instruction details, per-prompt pass for the paired McNemar test in `compare`)."""
from laser.registry import register_evaluator
from laser.spec import EvalResult

from experiments.ifeval_lora_grpo.eval.ifeval import input_example, load_lib, load_report_helpers


@register_evaluator("ifeval", docs={
    "prompt_acc_strict": "Share of prompts where every instruction is followed, checked on the answer as written.",
    "prompt_acc_loose": "Same, after forgiving formatting (markdown markers, an extra first or last line).",
    "instruction_acc_strict": "Share of all instructions followed, checked on the answer as written.",
    "instruction_acc_loose": "Same, after forgiving formatting (markdown markers, an extra first or last line).",
    "decay_*": "Prompts fully followed when they combine this many kinds of instruction (strict)."})
def ifeval(records, responses):
    """IFEval: prompt-level and instruction-level accuracy (strict and loose) plus strict compositional decay."""
    lib, helpers = load_lib(), load_report_helpers()
    by_prompt = {r["prompt"]: resp for r, resp in zip(records, responses)}
    inputs = [input_example(r) for r in records]
    outs = {"strict": [lib.test_instruction_following_strict(i, by_prompt) for i in inputs],
            "loose": [lib.test_instruction_following_loose(i, by_prompt) for i in inputs]}
    metrics, details = {}, {}
    for mode, o in outs.items():
        per_id, overall = helpers.instruction_accuracy(o)
        metrics[f"prompt_acc_{mode}"] = sum(x.follow_all_instructions for x in o) / len(o)
        metrics[f"instruction_acc_{mode}"] = overall[0] / overall[1]
        details[f"per_instruction_{mode}"] = {k: v[0] / v[1] for k, v in sorted(per_id.items())}
    for kinds, (passed, total) in sorted(helpers.compositional_decay(outs["strict"]).items()):
        metrics[f"decay_{kinds}_kinds_strict"] = passed / total
    return EvalResult(metrics, details, per_record_pass=[x.follow_all_instructions for x in outs["strict"]])
