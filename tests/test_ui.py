"""UI server checks (no GPU, no Colab): start the server on a free port and call its endpoints.

    python tests/test_ui.py
"""
import io
import json
import os
import sys
import threading
import urllib.error
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("LASER_HOME", str(ROOT))
sys.path.insert(0, str(ROOT))

from ui import server
from laser_engine import credentials

import tempfile
credentials.PATH = Path(tempfile.mkdtemp()) / "credentials.json"      # the test must not touch your own saved repos

httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
base = f"http://127.0.0.1:{httpd.server_address[1]}"
threading.Thread(target=httpd.serve_forever, daemon=True).start()


def call(path, data=None):
    req = urllib.request.Request(base + path, data=json.dumps(data).encode() if data is not None else None)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read(), r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), ""


experiments = sorted(p.parent.name for p in (ROOT / "experiments").glob("*/experiment.py") if not p.parent.name.startswith("_"))
assert experiments, "no experiments found"

code, body, ctype = call("/")
assert code == 200 and "text/html" in ctype and b"LASER" in body, "index page"

code, body, _ = call("/api/overview")
assert code == 200 and {e["name"] for e in json.loads(body)["experiments"]} >= set(experiments), "overview lists the experiments"

code, body, _ = call(f"/api/source/{experiments[0]}")
assert code == 200 and "Experiment(" in json.loads(body)["source"], "source endpoint"

for name in experiments:
    code, body, ctype = call(f"/api/notebook/{name}")
    assert code == 200 and "zip" in ctype, f"notebook download for {name}: {code}"
    z = zipfile.ZipFile(io.BytesIO(body))
    names = z.namelist()
    assert any(n.endswith(".ipynb") for n in names) and f"{name}/laser_code.zip" in names and f"{name}/experiment_code.zip" in names, names
    nb = json.loads(z.read(next(n for n in names if n.endswith(".ipynb"))))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert nb["cells"] and any(c["cell_type"] == "markdown" for c in nb["cells"]), "the notebook has text cells"
    assert not any("b64decode" in c or "subprocess" in c for c in code_cells), "no base64 or subprocess in the notebook"
    assert "dataset/" not in "".join(zipfile.ZipFile(io.BytesIO(z.read(f"{name}/experiment_code.zip"))).namelist()), "dataset folders stay out of the zip"
    print("ok  notebook", name, f"({len(code_cells)} code cells)")

ov = {e["name"]: e for e in json.loads(call("/api/overview")[1])["experiments"]}
SHIPPED = {"ifeval_lora_grpo", "deepmath_grpo_lambda"}      # the author's experiments ship their run; one you create has none (no Author's run panel)
for name in experiments:
    ref = ov[name]["reference"]
    if name not in SHIPPED:
        assert ref is None, f"{name}: a new experiment has no reference run"
        continue
    assert ref and ref["results"] and ref["notebook"], f"{name}: the reference run is shipped"
    code, body, _ = call(f"/api/reference/{name}")
    assert code == 200 and json.loads(body)["cells"], f"{name}: reference notebook download"
    assert ov[name]["runs"] == [] or Path(ROOT / "training_runs").exists(), "runs come from training_runs only"
code, body, _ = call(f"/api/notebook/{experiments[0]}?hf_repo=someone/own-repo")
nb = json.loads(zipfile.ZipFile(io.BytesIO(body)).read(next(n for n in zipfile.ZipFile(io.BytesIO(body)).namelist() if n.endswith(".ipynb"))))
assert "hf_repo=someone/own-repo" in json.dumps(nb), "the user's own repo is in the notebook"
assert call("/api/reference/no_such_experiment")[0] == 404
assert call("/api/notebook/no_such_experiment")[0] == 404, "unknown experiment"
assert call("/api/resume", {})[0] == 404, "the resume endpoint is gone"
assert call("/api/hf-repo", {"name": experiments[0], "hf_repo": "not a repo"})[0] == 400, "a bad repo is refused"
assert call("/api/hf-repo", {"name": experiments[0], "hf_repo": "someone/own-repo"})[0] == 200
saved = {e["name"]: e["user_hf_repo"] for e in json.loads(call("/api/overview")[1])["experiments"]}
assert saved[experiments[0]] == "someone/own-repo" and all(v == "" for k, v in saved.items() if k != experiments[0]), "the repo is remembered per experiment"
ovr = json.loads(call("/api/overview")[1])
assert "formatters" in ovr["registry"] and "hf_token_set" in ovr, "the new-experiment form and the run buttons get what they need"
if not ovr["hf_token_set"]:
    code, body, _ = call("/api/run", {"name": experiments[0], "smoke": False, "hf_repo": "someone/own-repo"})
    assert code == 400 and "token" in json.loads(body)["error"], "a full run without a token is refused before Colab starts"
print("ui tests passed")
httpd.shutdown()
