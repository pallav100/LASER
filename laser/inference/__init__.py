"""Greedy batch generation. `hf` runs anywhere; `vllm` (CUDA only) is much faster and runs in a subprocess
so all GPU memory is released when it exits."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ..models import free_gpu, get_device, get_dtype, load_model, load_tokenizer, log, vllm_dtype


def generate(model_path, prompts, backend="auto", max_new_tokens=1024, max_model_len=4096, batch_size=8, sampling=None, return_tokens=False):
    """Responses for every prompt (greedy unless `sampling` = {"temperature", "top_p", "top_k"}). return_tokens=True returns (responses, token_counts)."""
    if backend == "auto":
        backend = "vllm" if _vllm_usable() else "hf"
    log(f"generating {len(prompts)} responses with {backend}")
    free_gpu()                                   # vLLM needs the GPU free; training may have left cached memory
    try:
        texts, tokens = (_vllm if backend == "vllm" else _hf)(model_path, prompts, max_new_tokens, max_model_len, batch_size, sampling)
        return (texts, tokens) if return_tokens else texts
    finally:
        free_gpu()


def _vllm_usable():
    import importlib.util
    import torch
    return torch.cuda.is_available() and importlib.util.find_spec("vllm") is not None


def _worker_env():
    """vLLM runs single-process; nvidia-cutlass-dsl exposes `cutlass` through a .pth file that only a fresh interpreter reads."""
    env = {**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    try:
        import nvidia_cutlass_dsl
        extra = os.path.join(nvidia_cutlass_dsl.__path__[0], "dsl_packages")
        env["PYTHONPATH"] = extra + os.pathsep + env.get("PYTHONPATH", "")
    except ImportError:
        pass
    return env


def _vllm(model_path, prompts, max_new_tokens, max_model_len, batch_size, sampling=None):
    with tempfile.TemporaryDirectory() as tmp:
        pf, of, cf = Path(tmp) / "prompts.json", Path(tmp) / "out.json", Path(tmp) / "config.json"
        pf.write_text(json.dumps(prompts), encoding="utf-8")
        cf.write_text(json.dumps({"dtype": vllm_dtype(), "gpu_memory_utilization": 0.85 if vllm_dtype() == "bfloat16" else 0.6, **(sampling or {})}))
        subprocess.run([sys.executable, str(Path(__file__).with_name("vllm_worker.py")),
                        str(model_path), str(pf), str(of), str(max_new_tokens), str(max_model_len), str(cf)], check=True, env=_worker_env())
        return json.loads(of.read_text(encoding="utf-8")), json.loads(Path(str(of) + ".tokens").read_text())


def _hf(model_path, prompts, max_new_tokens, max_model_len, batch_size, sampling=None):
    import torch
    device = get_device()
    tok = load_tokenizer(model_path, padding_side="left")
    model = load_model(model_path, get_dtype("auto", device), device).eval()
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))   # similar lengths per batch = less padding
    out, counts = [""] * len(prompts), [0] * len(prompts)
    sample = dict(do_sample=True, temperature=sampling.get("temperature", 1.0), top_p=sampling.get("top_p", 1.0),
                  top_k=max(sampling.get("top_k", 0), 0)) if sampling else dict(do_sample=False)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, **sample, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        for i, text, row in zip(idx, tok.batch_decode(new, skip_special_tokens=True), new):
            out[i], counts[i] = text, int((row != tok.pad_token_id).sum())
    del model
    return out, counts
