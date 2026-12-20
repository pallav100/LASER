"""Token usage on the eval set: measured in every evaluation, for any model and dataset (laser knows the token counts)."""
from ..registry import register_metric


@register_metric("token_usage", docs={
    "avg_tokens": "Average answer length, in tokens.",
    "truncation_rate": "Share of answers cut off at the length limit.",
    "tokens_*": "Average answer length on this benchmark, in tokens.",
    "compression_ratio": "Answer length relative to the base model (below 1 means shorter)."})
def token_usage(records, responses, ctx):
    """avg_tokens: mean generated tokens per response. truncation_rate: share of responses that hit their cap.
    tokens_<benchmark>: mean per benchmark, when the eval set is a list of benchmarks.
    compression_ratio: avg_tokens divided by the base model's (stages only, when the base model was evaluated)."""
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
