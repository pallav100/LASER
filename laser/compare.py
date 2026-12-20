"""Compare runs: one table of every metric per (run, stage), with deltas to a baseline and, where both
evaluations saved per-record results, a paired exact McNemar test on prompt-level pass/fail."""
from __future__ import annotations

import json
from math import comb
from pathlib import Path

from .paths import RUNS_DIR


def list_runs(experiment: str) -> list[str]:
    d = RUNS_DIR / experiment
    return sorted(p.name for p in d.iterdir() if (p / "benchmark_summary.json").exists()) if d.exists() else []


def load_rows(experiment: str, run_ids=None):
    """[(run_id, label, metrics)] in run then stage order."""
    rows = []
    for rid in run_ids or list_runs(experiment):
        run = RUNS_DIR / experiment / rid
        order = [s["name"] for s in json.loads((run / "config.json").read_text())["stages"]]
        summary = json.loads((run / "benchmark_summary.json").read_text())
        for label in ["base"] + order:
            if label in summary:
                rows.append((rid, label, summary[label]))
    return rows


def mcnemar_exact(a: list, b: list):
    """Two-sided exact p-value on the prompts where exactly one evaluation passed."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    p = 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n
    return only_a, only_b, min(1.0, p)


def _passes(experiment, rid, label):
    f = RUNS_DIR / experiment / rid / "benchmarks" / label / "metrics.json"
    return json.loads(f.read_text()).get("per_record_pass") if f.exists() else None


def comparison_table(experiment: str, run_ids=None, baseline: str | None = None) -> str:
    rows = load_rows(experiment, run_ids)
    if not rows:
        return f"no finished runs for '{experiment}'"
    metrics = sorted({m for _, _, ms in rows for m in ms})
    base = next((ms for rid, lab, ms in rows if lab == (baseline or "base")), rows[0][2])
    head = ["run", "stage"] + metrics
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for rid, lab, ms in rows:
        cells = []
        for m in metrics:
            v = ms.get(m)
            cells.append("-" if v is None else f"{v:.3f}" + ("" if m not in base or ms is base else f" ({v - base[m]:+.3f})"))
        lines.append("| " + " | ".join([rid, lab] + cells) + " |")
    out = "\n".join(lines)
    ref = next(((rid, lab) for rid, lab, ms in rows if ms is base), None)
    ref_pass = _passes(experiment, *ref) if ref else None
    if ref_pass:
        out += f"\n\nPaired test vs {ref[0]}/{ref[1]} (prompt-level pass/fail, exact McNemar):\n"
        for rid, lab, ms in rows:
            p = _passes(experiment, rid, lab)
            if p and (rid, lab) != ref and len(p) == len(ref_pass):
                w, l, pv = mcnemar_exact(p, ref_pass)
                out += f"  {rid}/{lab}: wins {w}, losses {l}, p = {pv:.3f}\n"
    return out
