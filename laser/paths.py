"""Where things live. Everything the framework writes goes under training_runs/<experiment>/<run_id>/.

laser is an installable package, so the project folder (experiments/, training_runs/) is not next to this file: it is $LASER_HOME,
or the current directory when that is not set (run.py sets it to its own folder).
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("LASER_HOME") or Path.cwd()).resolve()
EXPERIMENTS_DIR = ROOT / "experiments"
RUNS_DIR = ROOT / "training_runs"
