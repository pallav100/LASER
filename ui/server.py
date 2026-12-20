"""Stdlib web server for the UI: serves ui/index.html and a JSON API over experiments/ and training_runs/.
Without it the page falls back to built-in demo data.

    python run.py ui            # http://localhost:8000
"""
import io
import json
import sys
import zipfile
from datetime import datetime
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

ROOT = Path(__file__).resolve().parent.parent
PORT = 8000


def _name(o):
    return getattr(o, "__name__", str(o))


def overview():
    from laser import compare, runner
    from laser.registry import EVALUATORS, FORMATTERS, METHODS, METRICS, REWARDS
    from laser_engine import credentials
    experiments = []
    for name in runner.list_experiments():
        try:
            exp = json.loads(json.dumps(asdict(runner.load_experiment(name)), default=_name))
        except Exception as e:  # one broken experiment must not hide the others
            exp = {"name": name, "description": f"failed to load: {e}", "stages": [], "tags": [], "base_model": "?"}
        exp["reference"] = _reference(name)
        exp["user_hf_repo"] = _saved_repo(name)
        exp["runs"] = [{"id": rid, "label": lab, "metrics": ms} for rid, lab, ms in compare.load_rows(name)]
        exp["run_configs"] = {}
        for rid in compare.list_runs(name):      # each run's --set overrides and stage params
            cfg = json.loads((ROOT / "training_runs" / name / rid / "config.json").read_text())
            exp["run_configs"][rid] = {"overrides": cfg.get("overrides", []), "smoke": cfg.get("smoke", False),
                                       "stages": [{"name": s["name"], "method": s["method"], "params": s["params"]} for s in cfg["stages"]]}
        experiments.append(exp)
    methods = {n: {"description": METHODS.meta[n].get("description", ""), "defaults": METHODS.meta[n].get("defaults", {})}
               for n in METHODS.names()}
    return {"experiments": experiments,
            "metric_docs": {k: v for reg in (EVALUATORS, METRICS) for meta in reg.meta.values() for k, v in meta.get("docs", {}).items()},
            "registry": {"methods": methods, "rewards": REWARDS.names(), "evaluators": EVALUATORS.names(), "formatters": FORMATTERS.names()},
            "hf_token_set": bool(credentials.get("hf_token"))}


def _repo_override(hf_repo):
    """The user's Hugging Face repo for a run, as the override `hf_repo=<owner/name>` ("" = the experiment's repo)."""
    return [f"hf_repo={hf_repo.strip()}"] if hf_repo and hf_repo.strip() else []


def _saved_repo(name):
    from laser_engine import credentials
    return credentials.repo(name)


def _reference(name):
    """The author's run, shipped in experiments/<name>/: results.json (metrics per stage) and notebook.ipynb."""
    d = ROOT / "experiments" / name
    f = d / "results.json"
    if not f.exists():
        return None
    return {"results": json.loads(f.read_text()), "notebook": (d / "notebook.ipynb").exists()}


def _validate(source, name):
    """An error message, or None if the source compiles, loads and defines `experiment` with this name."""
    import importlib.util
    import tempfile
    try:
        compile(source, "experiment.py", "exec")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "experiment.py"
            p.write_text(source)
            spec = importlib.util.spec_from_file_location("experiment_check", p)
            mod = importlib.util.module_from_spec(spec)
            sys.path.insert(0, str(ROOT))
            spec.loader.exec_module(mod)
        if getattr(mod.experiment, "name", None) != name:
            return f"experiment.name must stay '{name}' (it is the folder id)"
    except Exception as e:
        return f"{type(e).__name__}: {e}"


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json", headers=None):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/overview":
            return self._send(200, overview())
        if self.path.startswith("/api/hf/"):      # New experiment form: a dataset's data files, or one file's columns
            from laser_engine import hf_dataset
            q = {k: v[0] for k, v in parse_qs(self.path.split("?", 1)[-1]).items()}
            try:
                if self.path.startswith("/api/hf/files"):
                    return self._send(200, {"files": hf_dataset.data_files(q["repo"])})
                return self._send(200, hf_dataset.columns(q["repo"], q["file"]))
            except Exception as e:  # noqa: BLE001 (unknown repo, gated without a token, unreadable file)
                kind = type(e).__name__
                msg = ("this dataset is gated: accept its terms on Hugging Face, then save a token under Configure env" if "Gated" in kind
                       else "no such dataset on Hugging Face (check the id, or save a token if it is private)" if "NotFound" in kind
                       else f"{kind}: {str(e).splitlines()[0][:200]}")
                return self._send(400, {"error": msg})
        if self.path.startswith("/api/source/"):
            f = ROOT / "experiments" / self.path[len("/api/source/"):] / "experiment.py"
            ok = f.parent.parent == ROOT / "experiments" and f.exists()
            return self._send(200 if ok else 404, {"source": f.read_text()} if ok else {"error": "not found"})
        if self.path.startswith("/api/notebook/"):      # the experiment as a notebook to run anywhere, plus the two code zips it asks for
            name, _, query = self.path[len("/api/notebook/"):].partition("?")
            hf_repo = parse_qs(query).get("hf_repo", [""])[0]
            if name not in {p.parent.name for p in (ROOT / "experiments").glob("*/experiment.py")}:
                return self._send(404, {"error": f"unknown experiment {name}"})
            try:
                from laser_engine import bundle, notebook
                run_id = datetime.now().strftime("%Y%m%dT%H%M%S") + "_notebook"
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                    z.writestr(f"{name}/{name}_{run_id}.ipynb", json.dumps(notebook.build(name, run_id, overrides=_repo_override(hf_repo)), indent=1))
                    z.writestr(f"{name}/laser_code.zip", bundle.laser_zip(), zipfile.ZIP_STORED)
                    z.writestr(f"{name}/experiment_code.zip", bundle.experiment_zip(name), zipfile.ZIP_STORED)
            except Exception as e:  # noqa: BLE001
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            return self._send(200, buf.getvalue(), "application/zip", {"Content-Disposition": f'attachment; filename="{name}_notebook.zip"'})
        if self.path.startswith("/api/reference/"):      # the author's run notebook, from the experiment folder
            name = self.path[len("/api/reference/"):].split("?")[0]
            f = ROOT / "experiments" / name / "notebook.ipynb"
            if f.parent.parent != ROOT / "experiments" or not f.exists():
                return self._send(404, {"error": f"no reference notebook for {name}"})
            return self._send(200, f.read_bytes(), "application/x-ipynb+json", {"Content-Disposition": f'attachment; filename="{name}_reference.ipynb"'})
        if self.path == "/api/env":
            from laser_engine import credentials
            return self._send(200, credentials.status())
        if self.path.startswith("/api/colab/runs/"):      # an experiment's Colab runs and their latest progress
            from laser_engine import colab
            return self._send(200, {"runs": colab.jobs(self.path.rsplit("/", 1)[1])[:5]})
        self._send(200, (ROOT / "ui" / "index.html").read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        try:
            if self.path == "/api/new":      # create experiments/<name>/ from the UI form
                sys.path.insert(0, str(ROOT))
                from run import scaffold
                folder = scaffold(body["name"], body["stages"], body["model"], body.get("description", "describe the experiment"),
                                  body.get("dataset", "openai/gsm8k"), body.get("files", "main/train-00000-of-00001.parquet"), body.get("prompt_col", "question"), body.get("answer_col", "answer"),
                                  body.get("chosen_col") or None, body.get("rejected_col") or None)
                return self._send(200, {"created": str(folder.relative_to(ROOT))})
            if self.path == "/api/save":     # edit experiments/<name>/experiment.py; old file kept as experiment.py.bak
                name = body["name"]
                f = ROOT / "experiments" / name / "experiment.py"
                if name not in {p.parent.name for p in (ROOT / "experiments").glob("*/experiment.py")}:
                    return self._send(400, {"error": f"unknown experiment {name}"})
                check = _validate(body["source"], name)
                if check:
                    return self._send(400, {"error": check})
                f.with_suffix(".py.bak").write_text(f.read_text())
                f.write_text(body["source"])
                return self._send(200, {"saved": str(f.relative_to(ROOT))})
            if self.path == "/api/run":      # same as `python run.py colab <name> [--smoke]`
                name = body["name"]
                if name not in {p.parent.name for p in (ROOT / "experiments").glob("*/experiment.py")}:
                    return self._send(400, {"error": f"unknown experiment {name}"})
                from laser_engine import colab, credentials
                if not body.get("smoke") and not credentials.get("hf_token"):
                    return self._send(400, {"error": "save a Hugging Face write token under Configure env first: the run saves its checkpoints and results to your repo"})
                if not body.get("smoke") and not (body.get("hf_repo") or _saved_repo(name)):
                    return self._send(400, {"error": "enter your Hugging Face repo (owner/name) first"})
                return self._send(200, colab.start(name, bool(body.get("smoke")), _repo_override(body.get("hf_repo") or _saved_repo(name))))
            if self.path == "/api/hf-repo":      # remember the user's repo for an experiment, on this machine
                import re
                if not re.match(r"^[\w.-]+/[\w.-]+$", body.get("hf_repo", "")):
                    return self._send(400, {"error": "a Hugging Face repo is owner/name"})
                from laser_engine import credentials
                credentials.save_repo(body["name"], body["hf_repo"])
                return self._send(200, {"saved": body["hf_repo"]})
            if self.path == "/api/env":      # save tokens; empty fields keep the stored value
                from laser_engine import credentials
                fields = {"hf_token": body.get("hf_token", "")}
                credentials.save(**fields)
                return self._send(200, credentials.status())
            if self.path == "/api/env/test":   # check the stored Hugging Face token
                import urllib.request
                from laser_engine import credentials
                tok = credentials.get("hf_token")
                if not tok:
                    return self._send(400, {"error": "no Hugging Face token saved"})
                try:
                    req = urllib.request.Request("https://huggingface.co/api/whoami-v2", headers={"Authorization": "Bearer " + tok})
                    who = json.loads(urllib.request.urlopen(req, timeout=20).read())
                    return self._send(200, {"ok": True, "user": who.get("name")})
                except Exception as e:
                    return self._send(400, {"error": f"Hugging Face rejected the token: {e}"})
        except (SystemExit, RuntimeError) as e:
            return self._send(400, {"error": str(e)})
        self._send(404, {"error": "unknown endpoint"})

    def log_message(self, *a):
        pass


def serve(port=8000):
    global PORT
    PORT = port
    print(f"LASER UI on http://localhost:{port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
