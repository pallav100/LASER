"""Tiny stdlib web server for the demo UI: serves ui/index.html and a small JSON API over the real
experiments/ and runs/ folders. The page also works without it (it falls back to built-in demo data).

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

ROOT = Path(__file__).resolve().parent.parent
PORT = 8000


def _name(o):
    return getattr(o, "__name__", str(o))


def overview():
    from laser import compare, runner
    from laser.registry import EVALUATORS, METHODS, REWARDS
    experiments = []
    for name in runner.list_experiments():
        try:
            exp = json.loads(json.dumps(asdict(runner.load_experiment(name)), default=_name))
        except Exception as e:  # one broken experiment file should not hide the others
            exp = {"name": name, "description": f"failed to load: {e}", "stages": [], "tags": [], "base_model": "?"}
        exp["runs"] = [{"id": rid, "label": lab, "metrics": ms} for rid, lab, ms in compare.load_rows(name)]
        exp["run_configs"] = {}
        for rid in compare.list_runs(name):      # what each run changed: --set overrides and the stage parameters it used
            cfg = json.loads((ROOT / "runs" / name / rid / "config.json").read_text())
            exp["run_configs"][rid] = {"overrides": cfg.get("overrides", []), "smoke": cfg.get("smoke", False),
                                       "stages": [{"name": s["name"], "method": s["method"], "params": s["params"]} for s in cfg["stages"]]}
        experiments.append(exp)
    methods = {n: {"description": METHODS.meta[n].get("description", ""), "defaults": METHODS.meta[n].get("defaults", {})}
               for n in METHODS.names()}
    return {"experiments": experiments,
            "registry": {"methods": methods, "rewards": REWARDS.names(), "evaluators": EVALUATORS.names()}}


def _validate(source, name):
    """Return an error message, or None if the source compiles, loads and defines `experiment` with the same name."""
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
        if self.path.startswith("/api/source/"):
            f = ROOT / "experiments" / self.path[len("/api/source/"):] / "experiment.py"
            ok = f.parent.parent == ROOT / "experiments" and f.exists()
            return self._send(200 if ok else 404, {"source": f.read_text()} if ok else {"error": "not found"})
        if self.path.startswith("/api/notebook/"):      # the experiment as a notebook to run anywhere: the notebook plus the two code zips it asks you to upload
            name = self.path[len("/api/notebook/"):].split("?")[0]
            if name not in {p.parent.name for p in (ROOT / "experiments").glob("*/experiment.py")}:
                return self._send(404, {"error": f"unknown experiment {name}"})
            try:
                from experiment_engine import bundle, notebook
                run_id = datetime.now().strftime("%Y%m%dT%H%M%S") + "_notebook"
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                    z.writestr(f"{name}/{name}_{run_id}.ipynb", json.dumps(notebook.build(name, run_id), indent=1))
                    z.writestr(f"{name}/laser_code.zip", bundle.laser_zip(), zipfile.ZIP_STORED)
                    z.writestr(f"{name}/experiment_code.zip", bundle.experiment_zip(name), zipfile.ZIP_STORED)
            except Exception as e:  # noqa: BLE001
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            return self._send(200, buf.getvalue(), "application/zip", {"Content-Disposition": f'attachment; filename="{name}_notebook.zip"'})
        if self.path == "/api/env":
            from experiment_engine import credentials
            return self._send(200, credentials.status())
        if self.path.startswith("/api/colab/runs/"):      # Colab runs of one experiment with their latest progress
            from experiment_engine import colab
            return self._send(200, {"runs": colab.jobs(self.path.rsplit("/", 1)[1])[:5]})
        self._send(200, (ROOT / "ui" / "index.html").read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        try:
            if self.path == "/api/new":      # create experiments/<name>/ from the UI form
                sys.path.insert(0, str(ROOT))
                from run import scaffold
                folder = scaffold(body["name"], body["stages"], body["model"], body.get("description", "describe the experiment"),
                                  body.get("dataset", "openai/gsm8k"), body.get("files", "main/train-00000-of-00001.parquet"), body.get("format", "gsm8k"))
                return self._send(200, {"created": str(folder.relative_to(ROOT))})
            if self.path == "/api/save":     # edit experiments/<name>/experiment.py; the old file is kept as experiment.py.bak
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
                from experiment_engine import colab
                return self._send(200, colab.start(name, bool(body.get("smoke"))))
            if self.path == "/api/env":      # save tokens; empty fields keep their stored value
                from experiment_engine import credentials
                fields = {"hf_token": body.get("hf_token", "")}
                credentials.save(**fields)
                return self._send(200, credentials.status())
            if self.path == "/api/env/test":   # check the stored Hugging Face token
                import urllib.request
                from experiment_engine import credentials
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
