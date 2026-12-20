"""The cells of a Colab run, generated from the experiment definition. ONE layout (layout() below) feeds both the .ipynb you run by hand
and the cells the Colab session adds through the MCP server, so the two always look the same.

Layout rules (every generated notebook follows them):
  1. TEXT cells carry all prose: the title and plan, section headings, what each step does, what each phase is. Code cells never print or comment prose.
  2. Every CODE cell has a text cell directly above it saying what it does.
  3. Sections, in order, each opened by a "## n. ..." text cell: set up, (quick check, hand-run only), the experiment, results.
  4. A CODE cell is a few lines of plain Python calling laser (laser/remote.py for setup, runner.run_experiment for a phase). No embedded code, no comments.
  5. Cells that only move bytes or poll the kernel (code upload, tokens, progress checks, results transfer) are added by the session just before they are
     needed and removed right after, so the finished notebook holds only the layout above.
"""
import base64
import json

from . import bundle

ROOT_VM = "/content/laser"

STATE = '''import json, os, pathlib, shutil, importlib.util
has = lambda m: importlib.util.find_spec(m) is not None
print(json.dumps({"gpu": shutil.which("nvidia-smi") is not None, "deps": all(has(m) for m in ("transformers", "peft", "absl", "langdetect", "vllm")),
                  "unpacked": pathlib.Path("/content/laser/experiments").exists(), "token": bool(os.environ.get("HF_TOKEN"))}))'''

IDLE = 'print("ok")'

TOKEN = '''import os
for k, v in __TOKENS__.items():
    os.environ[k] = v
print("tokens set for this session:", ", ".join(__TOKENS__))'''

UPLOAD_ZIPS = '''import base64, pathlib
for path, data in __ZIPS__.items():
    pathlib.Path(path).write_bytes(base64.b64decode(data))
    print("wrote", path, pathlib.Path(path).stat().st_size // 1024, "KB")'''

UNPACK = '''import os, sys, zipfile
os.environ["LASER_HOME"] = "__ROOT__"
for archive in ["__LASER_ZIP__", "__EXPERIMENT_ZIP__"]:
    zipfile.ZipFile(archive).extractall("__ROOT__")
sys.path.insert(0, "__ROOT__")
for name in [m for m in sys.modules if m.split(".")[0] in ("laser", "experiments")]:
    del sys.modules[name]
from laser import remote
remote.show_code_version()'''

DESCRIPTIONS = {      # the text cell above each setup cell
    "unpack code": "Unpack the code of this run: the laser package and the experiment folder, built from the files on the machine that made this notebook. "
                   "The last line prints where `laser` was imported from; it must be `/content/laser`.",
    "check GPU": "Check that a GPU runtime is selected (Runtime > Change runtime type).",
    "install dependencies": "Install vLLM, PEFT and the other packages every experiment needs.",
    "install requirements": "Install the extra packages this experiment asks for.",
    "configure laser": "Point laser at the experiment folder and load the experiment definition.",
    "check Hugging Face repo": "Check the results repo can be written and read before spending GPU time.",
    "download base model": "Download the base model from Hugging Face.",
    "download training data": "Download the training data and apply the experiment's cleanup.",
    "download evaluation data": "Download the evaluation benchmarks.",
}

SET_UP_SESSION = "The app is connected to this notebook and puts the code of this run on the VM. The cells below are filled in and run for you, one after another."
SET_UP_HAND = ("1. **Runtime > Change runtime type > a GPU.** The experiment README says which GPU it needs.\n"
               "2. Add your Hugging Face **write** token as a Colab secret named `HF_TOKEN` (key icon on the left) and allow this notebook to read it. "
               "Results go to the repo named in the configure cell below.\n"
               "3. Upload the two code zips into `/content` (Files panel on the left, upload button): `laser_code.zip` (the laser package) and `experiment_code.zip` "
               "(the experiment folder). They hold the code on the machine that built this notebook.\n"
               "4. Run the cells in order. If you upload newer zips later, restart the runtime (Runtime > Restart session) first.")


def _fill(code: str, **kw) -> str:
    for k, v in kw.items():
        code = code.replace(f"__{k}__", v)
    return code


def _cap(name):
    return name[0].upper() + name[1:]


def prepare_steps(experiment, exp, smoke, overrides) -> list:
    """[(name, code)] after the code is on the VM: configure laser, then fetch what the phases need so a missing token or dataset fails early."""
    args = f"{experiment!r}" + (f", overrides={list(overrides)!r}" if overrides else "") + (", smoke=True" if smoke else "")
    steps = [("configure laser", f"from laser import remote\nexp = remote.configure({args})")]
    if exp.hf_repo and not smoke:
        steps.append(("check Hugging Face repo", "from laser import remote\nremote.check_hf_repo(exp)"))
    steps.append(("download base model", "from laser import remote\nremote.download_base_model(exp)"))
    if any(st.dataset for st in exp.stages):
        steps.append(("download training data", "from laser import remote\nremote.download_training_data(exp)"))
    steps.append(("download evaluation data", "from laser import remote\nremote.download_eval_data(exp)"))
    return steps


def run_code(experiment, run_id, smoke, overrides, token, background=False) -> str:
    """What a phase executes: a few lines of plain Python. background=True (the Colab session) runs the same call on a thread of the kernel, so the kernel stays free to report progress."""
    kw = f"run_id={run_id!r}" + (f", overrides={list(overrides)!r}" if overrides else "") + (", smoke=True" if smoke else "") + f", stages=[{token!r}]"
    if background:
        return (f"from laser import remote, runner\nexp = runner.load_experiment({experiment!r})\n"
                f"remote.in_background({token!r}, runner.run_experiment, exp, {kw})\n")
    return f"from laser import runner\nexp = runner.load_experiment({experiment!r})\nrunner.run_experiment(exp, {kw})\n"


def _describe(experiment, smoke, overrides, stages):
    """The experiment as the run will see it (smoke and --set applied): (experiment, [phase dict])."""
    from laser import runner
    from laser.registry import METHODS
    from laser.spec import ref_name
    exp = runner.load_experiment(experiment)
    runner.apply_overrides(exp, list(overrides), smoke)
    ev, phases = exp.eval, []

    def add(token, title, lines):
        phases.append({"name": title, "token": token, "slug": token.replace(":", "_"), "lines": lines})

    decoding = "greedy" if not ev.sampling else "sampled " + ", ".join(f"{k}={v}" for k, v in ev.sampling.items())
    scored = f"{ev.evaluator} on {' + '.join(d.repo_id for d in ev.specs())} ({ev.max_new_tokens} new tokens, {decoding})"
    if ev.before_training and not stages:
        add("eval:base", "evaluate base model", [f"score {exp.base_model} before any training: {scored}"] +
            ([f"results saved to {exp.hf_repo}/{ev.base_path or 'base/eval'}"] if exp.hf_repo and not smoke else []))
    for st in exp.stages:
        if stages and st.name not in stages:
            continue
        name = ref_name(st.method)
        params = {**METHODS.meta.get(name, {}).get("defaults", {}), **st.params}
        lines = [f"{name} from {st.start_from or 'the previous stage'}" + (f" on {st.dataset.repo_id}" if st.dataset else "")]
        if st.reward:
            lines.append(f"reward: {ref_name(st.reward)} {st.reward_params or ''}".rstrip())
        lines.append("parameters: " + ", ".join(f"{k}={v}" for k, v in params.items()))
        if exp.hf_repo and not smoke:
            lines.append(f"checkpoint saved to {exp.hf_repo}/{st.checkpoint_path or st.name + '/checkpoint'}")
        add(f"train:{st.name}", f"train {st.title or st.name}", lines)
        if st.eval:
            add(f"eval:{st.name}", f"evaluate {st.title or st.name}", [f"score the {st.title or st.name} checkpoint: {scored}"] +
                ([f"results saved to {exp.hf_repo}/{st.eval_path or st.name + '/eval'}"] if exp.hf_repo and not smoke else []))
    return exp, phases


def plan_markdown(exp, phases, run_id, smoke):
    """The title and plan, the first text cell."""
    rows = "\n".join(f"{i}. **{_cap(p['name'])}**: " + "; ".join(l for l in p["lines"] if not l.startswith("parameters:")) for i, p in enumerate(phases, 1))
    return (f"# {exp.title or exp.name}" + (" (smoke test)" if smoke else "") + f"\n\n{exp.description}\n\n**Base model:** `{exp.base_model}`  \n**Run:** `{run_id}`\n\n"
            f"## Plan\n\n{rows}\n\nA phase that already finished is skipped when its cell is run again.")


def setup_steps(experiment, run_id, smoke=False, overrides=(), stages=None, token=None) -> list:
    """[(name, code)] run in order before the first phase. The code of the run is always the code on THIS machine (bundle.py: laser/ and
    experiments/<name>/ as two zips, built now), put on the VM and unpacked: no GitHub install, so local changes to laser or the experiment are what runs."""
    exp, _ = _describe(experiment, smoke, overrides, stages)
    zips = {bundle.LASER_ZIP_PATH: base64.b64encode(bundle.laser_zip()).decode(),
            bundle.EXPERIMENT_ZIP_PATH: base64.b64encode(bundle.experiment_zip(experiment)).decode()}
    steps = [("upload code", _fill(UPLOAD_ZIPS, ZIPS=json.dumps(zips))),
             ("unpack code", _fill(UNPACK, ROOT=ROOT_VM, LASER_ZIP=bundle.LASER_ZIP_PATH, EXPERIMENT_ZIP=bundle.EXPERIMENT_ZIP_PATH)),
             ("check GPU", "from laser import remote\nremote.check_gpu(" + ("allow_cpu=True" if smoke else "") + ")"),
             ("install dependencies", "from laser import remote\nremote.install_dependencies()")]
    if exp.requirements:      # extra packages this experiment needs (e.g. an answer checker)
        steps.append(("install requirements", f"from laser import remote\nremote.install_requirements({list(exp.requirements)!r})"))
    if token:
        steps.append(("set tokens", _fill(TOKEN, TOKENS=json.dumps({"HF_TOKEN": token}))))
    return steps + prepare_steps(experiment, exp, smoke, overrides)


def layout(experiment, run_id, smoke=False, overrides=(), stages=None, token=None, session=False) -> list:
    """The notebook, in order. Blocks: {"kind": "text", "text"} | {"kind": "cell", "name", "code"[, "transient"]} | {"kind": "phase", "name", "code", "poll"}.
    session=True: what the Colab session adds (phases run on a background thread with a poll cell; the code upload and tokens are transient cells).
    session=False: the notebook you run by hand (phases run in the foreground, you upload the zips yourself, a quick check and a results download are added)."""
    exp, phases = _describe(experiment, smoke, overrides, stages)
    out, count = [], [0]

    def text(t):
        out.append({"kind": "text", "text": t})

    def section(title, body=""):
        count[0] += 1
        text(f"## {count[0]}. {title}" + (f"\n\n{body}" if body else ""))

    text(plan_markdown(exp, phases, run_id, smoke))
    section("Set up", SET_UP_SESSION if session else SET_UP_HAND)
    for name, code in setup_steps(experiment, run_id, smoke, overrides, stages, token if session else None):
        if name in ("upload code", "set tokens"):
            if session:      # no text cell: the cell is added just before it runs and removed right after
                out.append({"kind": "cell", "name": name, "code": code, "transient": True})
            continue
        text(f"**{_cap(name)}.** {DESCRIPTIONS[name]}")
        out.append({"kind": "cell", "name": name, "code": code})
    if not session and exp.stages:
        last = exp.stages[-1].name
        section("Quick check (run this first)", "Two tiny training steps and four evaluation prompts, to see that every part runs before the long phases. "
                                                f"It uses its own run id `{run_id}_smoke`, so it does not mix with the real run.")
        for tok in ("eval:base", f"train:{last}", f"eval:{last}"):
            text(f"Quick check: `{tok}`")
            out.append({"kind": "cell", "name": f"quick check {tok}", "code": run_code(experiment, run_id + "_smoke", True, overrides, tok)})
    section("The experiment")
    for p in phases:
        text(f"**{_cap(p['name'])}.** " + "; ".join(l for l in p["lines"] if not l.startswith("parameters:")))
        if session:
            out.append({"kind": "phase", "name": p["name"], "code": run_code(experiment, run_id, smoke, overrides, p["token"], background=True),
                        "poll": f"from laser import remote\nremote.status({p['token']!r})"})
        else:
            out.append({"kind": "cell", "name": p["name"], "code": run_code(experiment, run_id, smoke, overrides, p["token"])})
    section("Results")
    text("**Metrics and training curves.** The metrics of every model side by side, then reward, response length and truncation during training.")
    out.append({"kind": "cell", "name": "show results",
                "code": f"from laser import remote\nfrom laser.compare import comparison_table\nprint(comparison_table({experiment!r}, [{run_id!r}]))\n"
                        f"remote.show_curves({experiment!r}, {run_id!r}, {[s.name for s in exp.stages]!r})"})
    if not session:
        text("**Download.** A zip of the metrics, responses and histories (not the model weights).")
        out.append({"kind": "cell", "name": "download results", "code": f"from laser import remote\nremote.download_results({experiment!r}, {run_id!r})"})
    return out


def state_code() -> str:
    return STATE


def pack_code(experiment, run_id) -> str:
    return f"from laser import remote\nremote.pack_results({experiment!r}, {run_id!r})"


def chunk_code() -> str:
    return "from laser import remote\nremote.next_chunk()"


def _cell(kind, text):
    src = text.splitlines(keepends=True)
    return ({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
            if kind == "code" else {"cell_type": "markdown", "metadata": {}, "source": src})


def build(experiment, run_id, smoke=False, overrides=(), stages=None) -> dict:
    """The notebook for running by hand: the layout with session=False. You upload laser_code.zip and experiment_code.zip (bundle.py) to /content."""
    cells = [_cell("md" if b["kind"] == "text" else "code", b["text"] if b["kind"] == "text" else b["code"].rstrip("\n"))
             for b in layout(experiment, run_id, smoke, overrides, stages)]
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 0,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}}}


def plan_blocks(experiment, run_id, smoke=False, overrides=(), stages=None, token=None) -> list:
    """What the Colab session puts in the notebook, in order (see layout); the non-text blocks are what it then runs."""
    return layout(experiment, run_id, smoke, overrides, stages, token, session=True)
