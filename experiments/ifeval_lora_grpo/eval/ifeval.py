"""IFEval for this experiment: Google's official instruction checkers as a verifiable reward, plus the row formats of its two datasets.

Plugs into laser's interfaces (laser/README.md, "Evaluation interface"):
  reward     ifeval_strict(record, response, mode, all_weight) -> float      the GRPO reward
  formatter  ifeval_like(row), ifeval_benchmark(row) -> record                 dataset rows to {"prompt", "response", "meta"}
The checkers are the files in ifeval_scorer/ (evaluation_lib.py, instructions*.py, evaluation.py), shipped with the experiment.
The benchmark evaluator is in ifeval_evaluator.py.
"""
import functools
import importlib.util
import sys
import types
from pathlib import Path

from laser.registry import register_formatter, register_reward

_SCORER_DIR = Path(__file__).resolve().parent / "ifeval_scorer"


def use_scorer(folder):
    """Use another folder with the official IFEval files (default: ifeval_scorer/ next to this file)."""
    global _SCORER_DIR
    _SCORER_DIR = Path(folder).resolve()
    sys.modules.pop("instruction_following_eval", None)
    load_report_helpers.cache_clear()


def _scorer_dir():
    if _SCORER_DIR is None:
        raise SystemExit("the IFEval reward/evaluator needs the scorer files in eval/ifeval_scorer/")
    return _SCORER_DIR


@functools.cache
def _nltk_data():
    """The sentence splitter the checker uses, downloaded once if missing."""
    import nltk
    for pkg in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:  # noqa: BLE001
                pass


def load_lib():
    """The official modules import each other as `instruction_following_eval.<module>`; the experiment's folder is that package."""
    if "instruction_following_eval" not in sys.modules:
        pkg = types.ModuleType("instruction_following_eval")
        pkg.__path__ = [str(_scorer_dir())]
        sys.modules["instruction_following_eval"] = pkg
    _nltk_data()
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0      # the language checker is random otherwise
    from instruction_following_eval import evaluation_lib
    return evaluation_lib


@functools.cache
def load_report_helpers():
    """instruction_accuracy / compositional_decay from the experiment's evaluation.py (the benchmark CLI), not duplicated."""
    spec = importlib.util.spec_from_file_location("ifeval_report", _scorer_dir() / "evaluation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def input_example(record):
    m = record["meta"]
    return load_lib().InputExample(key=m["key"], instruction_id_list=m["instruction_id_list"],
                                   prompt=record["prompt"], kwargs=m["kwargs"])


@register_formatter("ifeval_like")
def ifeval_like(row):
    """HuggingFaceH4/ifeval-like-data rows (chat-style prompt, a reference response, the checks)."""
    return {"prompt": row["prompt"][0]["content"], "response": row["response"],
            "meta": {"key": row["key"], "instruction_id_list": row["instruction_id_list"],
                     "kwargs": [{k: v for k, v in kw.items() if v is not None} for kw in row["kwargs"]]}}


@register_formatter("ifeval_benchmark")
def ifeval_benchmark(row):
    """google/IFEval ifeval_input_data.jsonl rows."""
    return {"prompt": row["prompt"],
            "meta": {"key": row["key"], "instruction_id_list": row["instruction_id_list"], "kwargs": row["kwargs"]}}


@register_reward("ifeval_strict")
def ifeval_strict(record, response, mode="fraction", all_weight=0.5):
    """Official strict check. mode: 'fraction' = share of instructions followed; 'all' = 1 only if every one is;
    'blend' = (1 - all_weight) * fraction + all_weight * all."""
    try:
        followed = load_lib().test_instruction_following_strict(
            input_example(record), {record["prompt"]: response}).follow_instruction_list
    except Exception:    # a checker that cannot handle an odd response counts as not followed
        return 0.0
    fraction, everything = sum(followed) / len(followed), float(all(followed))
    if mode == "all":
        return everything
    if mode == "blend":
        return (1 - all_weight) * fraction + all_weight * everything
    return fraction
