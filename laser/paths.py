"""Where things live. All framework output goes under training_runs/<experiment>/<run_id>/.

laser is installable, so the project folder (experiments/, training_runs/) is not next to this file: it is $LASER_HOME,
else the current directory (run.py sets it to its own folder).
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("LASER_HOME") or Path.cwd()).resolve()
EXPERIMENTS_DIR = ROOT / "experiments"
RUNS_DIR = ROOT / "training_runs"
