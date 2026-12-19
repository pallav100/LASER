"""This experiment's answer checking and prompt formats, registered with laser when `experiment.py` imports this module.

laser supplies the generic parts (the `reward_mean` evaluator, the stage runner, per-benchmark caps); what is specific to math reasoning models lives here:
  math_verify   reward: 1.0 if the answer after the model's </think> block is mathematically equal to the gold answer (symbolic, via math-verify)
  deepmath_chat / math500_chat   dataset row -> Qwen3 chat prompt asking for a \\boxed{} answer (thinking mode: the model opens <think> itself)
The experiment joins them to laser's evaluation with `EvalSpec(evaluator="reward_mean", params=dict(reward="math_verify"))`.
"""
import logging
import threading

from laser.registry import register_formatter, register_reward


def _verify(gold: str, text: str) -> bool:
    """True if the final answer in `text` (last \\boxed{...} or last math expression) is mathematically equal to `gold`."""
    try:
        from math_verify import parse, verify
    except ImportError:
        raise ImportError("the math_verify reward needs the 'math-verify' package (Experiment(requirements=['math-verify']))")
    # math-verify enforces its timeouts with signal.alarm(), which only works in the main thread; in another thread (a notebook training in a
    # background thread) it raises, so every answer would score 0. There, run without its timeouts.
    kw = {} if threading.current_thread() is threading.main_thread() else {"parsing_timeout": None}
    if kw:
        logging.getLogger("math_verify").setLevel(logging.ERROR)      # it warns on every call that its timeout is off
    try:
        return bool(verify(parse(f"${gold}$", **kw), parse(text, **kw), **({"timeout_seconds": None} if kw else {})))
    except Exception:       # unparseable gold or response, or a checker timeout: not correct
        return False


@register_reward("math_verify")
def math_verify(record, response, require_think_close=True):
    """1.0 if the answer given AFTER the model's </think> block equals record['meta']['answer'] (symbolic, via math-verify), else 0.0.
    A response with no closing </think> (cut off at the length cap, still thinking) has no answer and scores 0 when require_think_close."""
    if "</think>" in response:
        response = response.split("</think>")[-1]
    elif require_think_close:
        return 0.0
    return float(_verify(str(record["meta"]["answer"]), response))


_CHAT = "<|im_start|>user\n{q}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.<|im_end|>\n<|im_start|>assistant\n"


def _chat_row(question, answer, **meta):
    return {"prompt": _CHAT.format(q=question.strip()), "meta": {"answer": answer, **meta}}


@register_formatter("deepmath_chat")
def deepmath_chat(row):
    """zwhe99/DeepMath-103K: question, final_answer (LaTeX), difficulty."""
    return _chat_row(row["question"], row["final_answer"], difficulty=float(row["difficulty"]))


@register_formatter("math500_chat")
def math500_chat(row):
    """HuggingFaceH4/MATH-500 and HuggingFaceH4/aime_2024: problem, answer."""
    return _chat_row(row["problem"], row["answer"])
