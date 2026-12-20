"""Run an experiment on Colab by driving a notebook through the Colab MCP server, with no AI in the loop.

Fixed sequence, each one a numbered step shown in the UI. Once the connection is up, every cell of the run (setup, poll,
result download) is added to the notebook first, so the whole plan is visible, and only then are they executed in order:
  connect -> setup cells (plan, GPU check, install, tokens, laser, experiment) -> one step per phase (start it, poll every
  POLL_SECONDS until it exits) -> download results
A failed step does not end the run. The run is "paused" and keeps watching the notebook:
  - while a cell is running (the notebook is busy) it does nothing;
  - when the notebook is idle it looks at the failed cell: if you fixed it and it now ran clean, the run continues from the next
    step; if it is still failing, the app re-runs that cell (a few times), then waits for you.
resume(run_id) does the same after a failure that ended the session: it reconnects, checks what already exists on the Colab VM,
skips what is valid, refreshes the experiment code and continues (finished stages are skipped by the framework itself).
The only human steps: approve the connection in the browser tab the server opens, and choose a GPU runtime.
"""
import asyncio
import base64
import hashlib
import io
import json
import os
import re
import shlex
import threading
import time
import zipfile
from datetime import datetime, timedelta

from laser.paths import ROOT, RUNS_DIR

from . import credentials, notebook

JOBS = ROOT / "jobs"
SERVER = shlex.split(os.environ.get("LASER_COLAB_MCP", "uvx git+https://github.com/googlecolab/colab-mcp"))
POLL_SECONDS = 30
CONNECT_WAIT = 600          # seconds you have to approve the connection in the browser
IDLE_CHECK = 20             # a trivial cell that does not answer within this long means the notebook is busy
RETRIES = 3                 # quick automatic re-runs of a failed cell; after that it retries every 4th check
PAUSE_LIMIT = 6 * 3600      # give up on a paused run after this long
ACTIVE = {"job": None}
TRANSIENT = ("set tokens", "upload code")      # cells removed from the notebook once they have run


class StepError(Exception):
    pass


class Job:
    def __init__(self, experiment, run_id, stages, args):
        self.s = {"experiment": experiment, "run_id": run_id, "state": "queued", "message": "", "args": args,
                  "step": {"index": 0, "total": 0, "name": ""}, "steps": [], "progress": 0.0,
                  "stage": {"name": "", "index": 0, "total": len(stages), "phase": ""}, "error": None, "tail": "",
                  "created": time.time(), "updated": time.time()}
        self.stages = stages
        JOBS.mkdir(exist_ok=True)
        self.path = JOBS / f"{run_id}.json"

    def _progress(self):
        steps = self.s["steps"]
        if not steps:
            return 0.0
        return round(min(1.0, sum(x["status"] == "done" for x in steps) / len(steps)), 3)

    def update(self, **kw):
        self.s.update(kw, updated=time.time())
        self.s["progress"] = self._progress()
        self.path.write_text(json.dumps(self.s, indent=1))

    def set_steps(self, names):
        self.update(steps=[{"name": n, "status": "pending"} for n in names], step={"index": 0, "total": len(names), "name": ""})

    def mark(self, i, status):
        self.s["steps"][i]["status"] = status
        if status == "running":
            self.s["step"] = {"index": i + 1, "total": len(self.s["steps"]), "name": self.s["steps"][i]["name"]}
        self.update()

    def fail(self, step_name, message):
        for x in self.s["steps"]:
            if x["status"] == "running":
                x["status"] = "failed"
        self.update(state="failed", message="failed", error={"cell": self.s["step"]["index"], "step": step_name,
                                                              "stage": self.s["stage"]["name"] or None, "message": message})


def list_jobs(experiment=None):
    jobs = [json.loads(p.read_text()) for p in JOBS.glob("*.json")] if JOBS.exists() else []
    jobs = [j for j in jobs if experiment in (None, j["experiment"])]
    for j in jobs:      # a job file that stopped updating while unfinished belongs to a stopped app
        if j["state"] not in ("succeeded", "failed") and not (ACTIVE["job"] and ACTIVE["job"].s["run_id"] == j["run_id"]):
            j["state"], j["message"] = "failed", "the app stopped while this run was in progress: start the run again"
    return sorted(jobs, key=lambda j: -j["created"])


# ---- MCP plumbing ----------------------------------------------------------------------------------------------
class Colab:
    def __init__(self, session, run_id):
        self.s, self.run_id, self.probe = session, run_id, None

    async def call(self, tool, args=None, minutes=30):
        try:      # mcp 2.x takes seconds, 1.x takes a timedelta
            r = await self.s.call_tool(tool, args or {}, read_timeout_seconds=minutes * 60)
        except TypeError:
            r = await self.s.call_tool(tool, args or {}, read_timeout_seconds=timedelta(minutes=minutes))
        text = "".join(getattr(c, "text", "") for c in r.content)
        if getattr(r, "isError", False) or getattr(r, "is_error", False):
            raise StepError(text[:300] or f"{tool} failed")
        try:
            return json.loads(text)
        except ValueError:
            return text

    async def run_cell(self, cell_id):
        """Run a cell; returns its printed text, or raises StepError with the cell's own exception message."""
        out = (await self.call("run_code_cell", {"cellId": cell_id})).get("outputs", [])
        err = _error_of(out)
        if err:
            raise StepError(err)
        return "".join("".join(o["text"]) for o in out if o.get("output_type") == "stream").strip()

    async def add_cell(self, code, label=""):
        n = len((await self.call("get_cells")).get("cells", []))
        return (await self.call("add_code_cell", {"cellIndex": n, "language": "python", "code": code}))["newCellId"]

    async def add_text(self, text):
        """A text (markdown) cell at the end of the notebook. The argument names come from the server's own tool description, since the
        notebook side defines them. Returns the cell id, or None if this notebook offers no text cells (then the notebook has code cells only)."""
        tool = {t.name: t for t in (await self.s.list_tools()).tools}.get("add_text_cell")
        if tool is None:
            return None
        props = (getattr(tool, "inputSchema", None) or {}).get("properties", {})
        key = next((k for k in ("content", "text", "markdown", "source", "code") if k in props), None)
        n = len((await self.call("get_cells")).get("cells", []))
        out = await self.call("add_text_cell", {"cellIndex": n, **({key: text} if key else {"content": text})})
        return out.get("newCellId") if isinstance(out, dict) else None

    async def drop(self, *cell_ids):
        for c in cell_ids:
            if c:
                try:
                    await self.call("delete_cell", {"cellId": c})
                except Exception:  # noqa: BLE001 - a cell that is already gone is fine
                    pass

    async def cell_status(self, cell_id):
        """'clean' (ran without error), 'error', or 'empty' (never ran) for one cell, from the notebook itself."""
        for c in (await self.call("get_cells", {"includeOutputs": True})).get("cells", []):
            if c.get("id") == cell_id:
                out = c.get("outputs") or []
                return "error" if _error_of(out) else ("clean" if out else "empty")
        return "empty"

    async def idle(self):
        """False while a cell is running: a trivial cell queues behind it and does not answer in time."""
        if self.probe is None:
            self.probe = await self.add_cell(notebook.IDLE, "idle-check")
        try:
            await asyncio.wait_for(self.run_cell(self.probe), IDLE_CHECK)
            return True
        except asyncio.TimeoutError:
            return False


def _error_of(outputs):
    for o in outputs:
        if o.get("output_type") == "error":
            return f"{o.get('ename')}: {o.get('evalue')}"
    return None


async def connect(colab, job):
    job.update(state="connecting", message="Approve the connection in the Colab tab that opened, and choose a GPU runtime (Runtime > Change runtime type)")
    await colab.call("open_colab_browser_connection", minutes=CONNECT_WAIT // 60 + 1)
    deadline = time.time() + CONNECT_WAIT
    while time.time() < deadline:
        if "run_code_cell" in {t.name for t in (await colab.s.list_tools()).tools}:
            return
        await asyncio.sleep(2)
    raise StepError("the Colab notebook did not connect within 10 minutes")


async def run_step(colab, job, i, name, code, cell=None, holder=None):
    """Run one setup cell (already in the notebook as `cell`). On failure: pause, stay quiet while the notebook is busy,
    continue if you fixed the cell, otherwise re-run it. Returns the cell id."""
    job.mark(i, "running")
    attempts, cycle, started = 0, 0, time.time()
    while True:
        while not await colab.idle():
            job.update(state="paused", message=f"notebook busy: a cell is running, waiting (step {i + 1}, {name})")
            await asyncio.sleep(POLL_SECONDS)
        try:
            job.update(state="preparing", message=f"step {i + 1}: {name}", error=None)
            cell = cell or await colab.add_cell(code, f"{i + 1}-{name}")
            if holder is not None:
                holder["cell"] = cell      # so the caller can remove it even if the step fails
            await colab.run_cell(cell)
            job.mark(i, "done")
            return cell
        except StepError as e:
            job.update(state="paused", message=f"step {i + 1} ({name}) failed: waiting for the notebook to be fixed",
                       error={"cell": i + 1, "step": name, "stage": None, "message": str(e)})
        while True:      # paused: watch the notebook, act only when it is idle
            if time.time() - started > PAUSE_LIMIT:
                raise StepError(f"step {name} was not fixed in time: {job.s['error']['message']}")
            await asyncio.sleep(POLL_SECONDS)
            if not await colab.idle():
                job.update(message=f"notebook busy: a cell is running, waiting (step {i + 1}, {name})")
                continue
            if await colab.cell_status(cell) == "clean":      # you fixed it and re-ran the cell
                job.mark(i, "done")
                job.update(error=None)
                return cell
            cycle += 1
            if attempts < RETRIES or cycle % 4 == 0:
                attempts += 1
                break      # re-run the failed cell ourselves (you may have fixed the runtime)
            job.update(message=f"step {i + 1} ({name}) still failing: waiting for you to fix it in the notebook")


async def watch(colab, job, poll_cell):
    """Poll one phase's background process until it exits; returns the last poll result."""
    missing = 0
    while True:
        await asyncio.sleep(POLL_SECONDS)
        try:      # the poll cell doubles as the busy check: it does not answer while another cell runs
            p = json.loads(await asyncio.wait_for(colab.run_cell(poll_cell), IDLE_CHECK))
        except asyncio.TimeoutError:
            job.update(message="notebook busy: a cell is running, waiting")
            continue
        except StepError as e:
            job.update(state="paused", message=f"lost contact with the notebook ({e}); retrying")
            continue
        job.update(state="running", message="running on Colab", stage=_progress(job, p["tail"], job.s["stage"]),
                   tail="\n".join(p["tail"].strip().splitlines()[-3:]))
        if p["done"]:
            return p
        missing = 0 if p["alive"] else missing + 1
        if missing >= 2:
            raise StepError("the run process is not running on Colab (runtime reset or disconnected?): start the run again")


def _progress(job, tail, previous):
    """Basic progress from the framework's own log lines: which stage, and whether it is training or evaluated."""
    events = [(m.start(), "train", m.group(1)) for m in re.finditer(r"stage '([^']+)' \(", tail)]
    events += [(m.start(), "skip", m.group(1)) for m in re.finditer(r"stage '([^']+)' already done", tail)]
    events += [(m.start(), "eval", m.group(1)) for m in re.finditer(r"eval '([^']+)':", tail)]
    if not events:
        return previous
    _, kind, name = max(events)
    st = dict(previous)
    if kind in ("train", "skip"):
        st.update(name=name, phase="training" if kind == "train" else "already done",
                  index=job.stages.index(name) + 1 if name in job.stages else previous["index"])
    else:
        st["phase"] = f"evaluated {name}"
        if name in job.stages:
            st.update(name=name, index=job.stages.index(name) + 1)
    return st


def _error_message(tail):
    lines = [l for l in tail.splitlines() if l.strip()]
    hit = [l for l in lines if re.match(r"^[\w.]*(Error|Exception|Interrupt)\b", l.strip())]
    return (hit or lines or ["the run exited with an error"])[-1].strip()[:300]


async def fetch_results(colab, experiment, run_id, pack_cell, chunk_cell):
    info = json.loads(await colab.run_cell(pack_cell))
    if not info.get("files"):
        return 0
    data = "".join([await colab.run_cell(chunk_cell) for _ in range(info["chunks"])])
    raw = base64.b64decode(data)
    if hashlib.sha256(raw).hexdigest() != info["sha256"]:
        raise StepError("results arrived corrupted (checksum mismatch)")
    prefix = f"{experiment}/{run_id}/"
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for m in z.namelist():
            if m.startswith(prefix) and ".." not in m.split("/"):      # only this run's folder, no path tricks
                dest = RUNS_DIR / m
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(m))
    return info["files"]


async def _run(job, experiment, run_id, smoke, overrides, stages_arg, resume=False):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    try:
        blocks = notebook.plan_blocks(experiment, run_id, smoke, overrides, stages_arg, credentials.get("hf_token"))      # the code zips are built here, from this machine, right now
        items = [b for b in blocks if b["kind"] != "text"]
    except SystemExit as e:      # e.g. a missing experiment: say so in the UI instead of dying in this thread
        job.fail("prepare", str(e))
        ACTIVE["job"] = None
        return
    names = ["connect"] + [it["name"] for it in items] + ["download results"]
    job.set_steps(names)
    job.update(state="queued", error=None, message="starting the Colab connection")
    current = "connect"
    try:
        async with stdio_client(StdioServerParameters(command=SERVER[0], args=SERVER[1:])) as (r, w):
            async with ClientSession(r, w) as session:
                await session.initialize()
                colab = Colab(session, run_id)
                job.mark(0, "running")
                await connect(colab, job)
                job.mark(0, "done")
                have = {}
                if resume:      # what is still valid on the Colab VM (it is gone if the runtime was reset)
                    probe = await colab.add_cell(notebook.state_code())
                    have = json.loads(await colab.run_cell(probe))
                    await colab.drop(probe)
                skip = {"install dependencies": have.get("deps"), "set tokens": have.get("token")}   # the code is always pulled again
                # 1. the notebook is laid out first, exactly as notebook.layout() describes it: text cells and code cells in reading order
                current = "prepare notebook"
                job.update(state="preparing", message="laying out the notebook")
                extra = []      # cells that only exist while they are needed: removed in the end, whatever happens
                ok = True
                try:
                    for b in blocks:
                        if b["kind"] == "text":
                            await colab.add_text(b["text"])
                        elif b.get("transient"):      # added just before it runs and removed right after: the upload cell holds the code as text
                            b["cell"] = None
                        else:
                            b["cell"] = await colab.add_cell(b["code"])
                    # 2. then the code cells run in order; a phase is a background thread of the kernel: start it, then watch it until it ends
                    last = None
                    for i, it in enumerate(items, start=1):
                        current = it["name"]
                        if it["kind"] == "cell" and skip.get(it["name"]):
                            job.mark(i, "done")
                        else:
                            await run_step(colab, job, i, it["name"], it["code"], it["cell"], holder=it)
                        if it.get("transient") and it.get("cell"):      # do not leave the tokens, or the uploaded code, in the notebook
                            await colab.drop(it["cell"])
                            it["cell"] = None
                        if it["kind"] == "phase":
                            job.mark(i, "running")
                            job.update(state="running", message=f"running on Colab: {it['name']}")
                            poll_cell = await colab.add_cell(it["poll"])
                            extra.append(poll_cell)
                            last = await watch(colab, job, poll_cell)
                            await colab.drop(poll_cell)
                            ok = last["exit_code"] == 0
                            job.mark(i, "done" if ok else "failed")
                            if not ok:
                                job.update(error={"cell": i + 1, "step": it["name"], "stage": job.s["stage"]["name"] or None,
                                                  "message": _error_message(last["tail"])})
                                break
                    current = "download results"
                    download = len(items) + 1
                    job.mark(download, "running")
                    job.update(state="fetching", message="copying results to this project")
                    pack = await colab.add_cell(notebook.pack_code(experiment, run_id))
                    chunk = await colab.add_cell(notebook.chunk_code())
                    extra += [pack, chunk]
                    n = await fetch_results(colab, experiment, run_id, pack, chunk)
                    job.mark(download, "done")
                finally:      # the finished notebook holds only its layout: no tokens, no uploaded code, no progress or transfer cells
                    await colab.drop(colab.probe, *extra, *[b.get("cell") for b in items if b.get("transient")])
                if ok:
                    job.update(state="succeeded", message=f"done: {n} result files in training_runs/{experiment}/{run_id}")
                else:
                    job.update(state="failed", message=f"failed (partial results, {n} files, in training_runs/{experiment}/{run_id}); fix it and start the run again")
    except BaseException as e:      # noqa: BLE001 - report anything, including a missing uvx or mcp package
        while getattr(e, "exceptions", None):      # unwrap ExceptionGroup from the MCP client's task group
            e = e.exceptions[0]
        msg = str(e) or type(e).__name__
        if isinstance(e, FileNotFoundError):
            msg = f"could not start the Colab MCP server ({SERVER[0]} not found). Install it: pip install -r requirements.txt"
        elif isinstance(e, ModuleNotFoundError):
            msg = "the 'mcp' Python package is missing: pip install -r requirements.txt"
        job.fail(current, msg)
    finally:
        ACTIVE["job"] = None


def _launch(job, experiment, run_id, smoke, overrides, stages, resume, wait):
    ACTIVE["job"] = job
    t = threading.Thread(target=lambda: asyncio.run(_run(job, experiment, run_id, smoke, list(overrides), stages, resume)), daemon=True)
    t.start()
    if wait:
        t.join()
    return job.s


def _stage_names(experiment):
    try:
        from laser import runner
        return [s.name for s in runner.load_experiment(experiment).stages]
    except Exception:
        return []


def start(experiment, smoke=False, overrides=(), run_id=None, stages=None, wait=False) -> dict:
    """Start a Colab run in the background (or block until it ends with wait=True). One run at a time."""
    if ACTIVE["job"]:
        raise RuntimeError(f"run {ACTIVE['job'].s['run_id']} is still in progress; one Colab session at a time")
    if not (ROOT / "experiments" / experiment / "experiment.py").exists():
        raise SystemExit(f"no experiment '{experiment}'")
    run_id = run_id or datetime.now().strftime("%Y%m%dT%H%M%S") + ("_smoke" if smoke else "") + "_colab"
    job = Job(experiment, run_id, _stage_names(experiment), {"smoke": smoke, "overrides": list(overrides), "stages": stages})
    job.update()
    return _launch(job, experiment, run_id, smoke, overrides, stages, False, wait)


def resume(run_id, wait=False) -> dict:
    """Continue a run that failed or whose session ended: reconnect, keep what is valid on the VM, refresh the code, go on."""
    if ACTIVE["job"]:
        raise RuntimeError(f"run {ACTIVE['job'].s['run_id']} is still in progress; one Colab session at a time")
    old = next((j for j in list_jobs() if j["run_id"] == run_id), None)
    if not old or old["state"] != "failed":
        raise SystemExit(f"no failed run '{run_id}' to resume")
    a = old["args"]
    job = Job(old["experiment"], run_id, _stage_names(old["experiment"]), a)
    job.s["created"] = old["created"]
    job.update()
    return _launch(job, old["experiment"], run_id, a["smoke"], a["overrides"], a["stages"], True, wait)
