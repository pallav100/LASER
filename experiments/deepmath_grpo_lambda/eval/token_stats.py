"""Length metrics for this experiment, joined to laser's evaluation as `EvalSpec(metrics=[token_stats])`.

laser hands a metric that names a `ctx` parameter what generation knew: the token count of every response, the cap of each response's benchmark,
and the metrics of earlier evaluations. From that: average tokens, truncation rate (the response hit its cap), tokens per benchmark, and the
compression ratio (average tokens divided by the base model's, the paper's CR).
"""


def token_stats(records, responses, ctx):
    n, caps = ctx["n_tokens"], ctx["max_new_tokens"]
    avg = sum(n) / len(n)
    out = {"avg_tokens": avg, "truncation_rate": sum(t >= c for t, c in zip(n, caps)) / len(n)}
    for b in sorted({(r.get("meta") or {}).get("benchmark") for r in records} - {None}):
        sel = [t for r, t in zip(records, n) if (r.get("meta") or {}).get("benchmark") == b]
        out[f"tokens_{b}"] = sum(sel) / len(sel)
    base = ctx["summary"].get("base", {}).get("avg_tokens")
    if ctx["label"] != "base" and base:
        out["compression_ratio"] = avg / base
    return out
