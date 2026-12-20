"""Entry points: start a Colab run through MCP, or write a notebook to run by hand."""
import json
from datetime import datetime

from laser.paths import ROOT

from . import bundle, notebook, session

start = session.start
resume = session.resume
jobs = session.list_jobs


def write_notebook(name, smoke=False, overrides=(), run_id=None, stages=None) -> str:
    """A notebook for the code on this machine, plus the two zips it expects (laser_code.zip, experiment_code.zip) in a folder next to it.
    Both are built now, so they hold the current laser/ and experiment files."""
    run_id = run_id or datetime.now().strftime("%Y%m%dT%H%M%S") + ("_smoke" if smoke else "") + "_colab"
    d = ROOT / "notebooks"
    d.mkdir(exist_ok=True)
    path = d / f"{name}_{run_id}.ipynb"
    path.write_text(json.dumps(notebook.build(name, run_id, smoke, overrides, stages), indent=1))
    zips = bundle.write_zips(name, d / f"{name}_{run_id}_upload")
    return "\n".join(str(p.relative_to(ROOT)) for p in [path, *zips])
