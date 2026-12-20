"""The declarative pieces an experiment.py is built from.

Standard record (what every dataset formatter produces, what methods and rewards consume):
    prompt    str   the model input
    response  str   target text            (lora_sft)
    chosen / rejected  str                 (dpo)
    meta      dict  anything the reward or metric needs (ground-truth answer, instruction ids, ...)
    image     any   optional, reserved for multimodal methods
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

Ref = Union[str, Callable]   # a registered name, or a function defined right in experiment.py


HF_ID = re.compile(r"^[\w.-]+/[\w.-]+$")


@dataclass
class DatasetSpec:
    """A file (or files) of a Hugging Face dataset repo; read through the Hugging Face cache."""
    repo_id: str                      # "owner/name" of a Hugging Face dataset repo
    files: Union[str, list]           # path(s) inside the repo: .jsonl, .csv or .parquet
    name: Optional[str] = None        # short label (default: derived from repo_id)
    format: Ref = "identity"          # raw row -> standard record; a built-in name or your own function (None drops the row)
    clean: Optional[Callable] = None  # your data cleanup: list[record] -> list[record] (filter, dedupe, fix, ...)
    limit: Optional[int] = None
    max_new_tokens: Optional[int] = None   # evaluation only: this benchmark's own response cap (default: EvalSpec.max_new_tokens)
    max_model_len: Optional[int] = None    # evaluation only: this benchmark's own context length (default: EvalSpec.max_model_len)

    def __post_init__(self):
        if not HF_ID.match(self.repo_id):
            raise ValueError(f"dataset repo_id must be a Hugging Face 'owner/name', got '{self.repo_id}'")
        self.name = self.name or self.repo_id.split("/")[-1].lower().replace("-", "_")


@dataclass
class Stage:
    name: str                         # also the checkpoint folder name; unique within the experiment
    method: Ref                       # "lora_sft" | "grpo" | "dpo" | your own algorithm
    dataset: Optional[DatasetSpec] = None
    reward: Optional[Ref] = None      # for RL methods: the experiment's reward, fn(record, response, **reward_params) -> float (a registered name or the function)
    reward_params: dict = field(default_factory=dict)
    reward_shaping: Optional[Callable] = None   # optional, for methods that accept it (grpo): fn(rewards[P, G], lengths[P, G], params) -> rewards or (rewards, info), before advantages
    params: dict = field(default_factory=dict)       # hyper-parameters, override the method defaults
    start_from: Optional[str] = None  # "base", an earlier stage name, or a Hugging Face checkpoint "owner/name"; default: previous stage
    push_to: Optional[str] = None     # Hugging Face model repo "owner/name" to upload this stage's checkpoint to (needs HF_TOKEN)
    before: Optional[Callable] = None   # before(info): runs before training. info: stage, run_dir, start_model, params, records, hf_repo, save_to_hf
    after: Optional[Callable] = None    # after(info): runs once the checkpoint is saved (log, copy, extra files). info adds checkpoint, result
    overrides: dict = field(default_factory=dict)    # advanced: replace parts of a built-in method, e.g. {"advantages": fn} for grpo
    checkpoint_path: Optional[str] = None   # folder in Experiment.hf_repo for the trained model (default "<stage>/checkpoint")
    eval_path: Optional[str] = None         # folder in Experiment.hf_repo for this stage's evaluation results (default "<stage>/eval")
    eval: bool = True                 # evaluate this stage's checkpoint? False skips it (e.g. an intermediate stage)
    metrics: list = field(default_factory=list)      # extra metrics measured only for THIS stage (names or functions)
    exclude_metrics: list = field(default_factory=list)   # metric names to leave out of this stage's results (they make no sense here)
    title: str = ""                   # what people read in the notebook and the UI, e.g. "GRPO + length penalty"; `name` stays the id (folders, Hugging Face paths, "train:<name>")

    def __post_init__(self):
        for label, v in (("start_from", self.start_from), ("push_to", self.push_to)):
            if v and label == "push_to" and not HF_ID.match(v):
                raise ValueError(f"stage '{self.name}': push_to must be a Hugging Face 'owner/name', got '{v}'")


@dataclass
class EvalSpec:
    """Evaluation is fixed framework code: the same generation (greedy, vLLM on GPU) and a built-in evaluator."""
    dataset: Union[DatasetSpec, list]    # one DatasetSpec, or a list: records are then tagged meta["benchmark"] = spec.name and scored per benchmark
    evaluator: Ref = "reward_mean"    # a registered evaluator (built in: "reward_mean"; experiments register their own in eval/) or a function; see laser/evals
    params: dict = field(default_factory=dict)       # the evaluator's params, e.g. reward=<the experiment's reward> for reward_mean
    max_new_tokens: int = 1024
    max_model_len: int = 4096
    metrics: list = field(default_factory=list)      # extra metrics for EVERY evaluation, base included: names or functions fn(records, responses[, ctx]) -> dict (token_usage is always measured)
    after: Optional[Callable] = None  # after(info): runs after each evaluation. info: label, metrics, run_dir
    before_training: bool = True      # also evaluate the base model, so results have a baseline
    sampling: Optional[dict] = None   # None = greedy (default). Else {"temperature":.., "top_p":.., "top_k":..} for sampled decoding
    base_path: Optional[str] = None   # folder in Experiment.hf_repo for the base model's evaluation (default "base/eval")

    def specs(self) -> list:
        return list(self.dataset) if isinstance(self.dataset, (list, tuple)) else [self.dataset]


@dataclass
class Experiment:
    name: str
    base_model: str                   # Hugging Face model id "owner/name"
    stages: list
    eval: EvalSpec
    title: str = ""                  # readable display name (the UI shows it; `name` stays the folder id)
    description: str = ""
    tags: list = field(default_factory=list)
    seed: int = 0
    requirements: list = field(default_factory=list)   # extra pip packages the experiment's own code needs; the notebook installs them
    hf_repo: str = ""                 # Hugging Face model repo "owner/name": every trained checkpoint and every evaluation is saved there (needs HF_TOKEN); "" = keep results local
                                      # (hooks get it as info["hf_repo"])

    def __post_init__(self):
        self.title = self.title or self.name.replace("_", " ").title()
        if not HF_ID.match(self.base_model):
            raise ValueError(f"base_model must be a Hugging Face 'owner/name', got '{self.base_model}'")
        if self.hf_repo and not HF_ID.match(self.hf_repo):
            raise ValueError(f"hf_repo must be a Hugging Face 'owner/name', got '{self.hf_repo}'")
        names = [s.name for s in self.stages]
        if len(set(names)) != len(names) or {"base"} & set(names):
            raise ValueError(f"stage names must be unique and not 'base': {names}")


@dataclass
class EvalResult:
    metrics: dict                     # flat {name: float}; these are what `compare` shows
    details: dict = field(default_factory=dict)
    per_record_pass: Optional[list] = None   # list[bool], enables paired significance tests in `compare`


def ref_name(x: Any) -> Any:
    return x if isinstance(x, str) or x is None else getattr(x, "__name__", repr(x))
