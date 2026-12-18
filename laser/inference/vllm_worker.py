"""Run by laser.inference as a subprocess: python vllm_worker.py model prompts.json out.json max_new max_len [config.json]
config.json (optional): dtype, gpu_memory_utilization, kv_cache_dtype, temperature, top_p, top_k. Without it: greedy, half precision, 60% of the GPU (the T4 defaults).
Writes the texts to out.json and the generated token counts to out.json.tokens."""
import json
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
from vllm import LLM, SamplingParams  # noqa: E402

model, prompts_file, out_file, max_new, max_len = sys.argv[1:6]
cfg = json.load(open(sys.argv[6], encoding="utf-8")) if len(sys.argv) > 6 else {}
prompts = json.load(open(prompts_file, encoding="utf-8"))
extra = {"kv_cache_dtype": cfg["kv_cache_dtype"]} if cfg.get("kv_cache_dtype") else {}   # e.g. "fp8": about 2x more concurrent sequences; only when asked
llm = LLM(model=model, dtype=cfg.get("dtype", "half"), max_model_len=int(max_len),
          gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.6), **extra)   # leave room for the CUDA context
params = SamplingParams(temperature=cfg.get("temperature", 0.0), top_p=cfg.get("top_p", 1.0), top_k=cfg.get("top_k", -1), max_tokens=int(max_new))
outputs = llm.generate(prompts, params)
json.dump([o.outputs[0].text for o in outputs], open(out_file, "w", encoding="utf-8"), ensure_ascii=False)
json.dump([len(o.outputs[0].token_ids) for o in outputs], open(out_file + ".tokens", "w"))
