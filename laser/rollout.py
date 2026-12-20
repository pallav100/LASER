"""Rollout backends: how a training method samples responses from the policy it is training. Reusable by any method (GRPO, rejection sampling, ...).

    rollout = make_rollout(params["rollout"], model_path, tok, params, seed)     # "hf" or "vllm"; create it BEFORE loading the training model
    ...
    rollout.sync(model)                                   # after optimizer steps: make the next rollouts come from the current adapter
    pids, pmask, comp, cmask, finished = rollout.generate(model, prompts, device)
    rollout.close()

Both backends return the same thing: group_size responses per prompt, rows ordered prompt 0 x G, prompt 1 x G, ...
    prompt_ids, prompt_mask (left padded) | completion ids, completion mask (right padded, the stop token counts) | finished-by-EOS flags.
Params read by make_rollout: group_size, max_new_tokens, temperature, top_p (both); rank, vllm_gpu_memory, vllm_max_model_len, vllm_enforce_eager (vllm only).
"""
import os
import shutil
import tempfile

import torch

from .models import free_gpu, vllm_dtype

BACKENDS = ("hf", "vllm")


class HfRollout:
    """Samples with transformers `generate` on the training model itself, so it is always on-policy (sync does nothing). Works on any device; slower."""

    def __init__(self, tok, *, group_size, max_new_tokens, temperature=1.0, top_p=1.0):
        self.tok, self.group_size, self.max_new_tokens, self.temperature, self.top_p = tok, group_size, max_new_tokens, temperature, top_p

    def sync(self, model):
        pass

    @torch.no_grad()
    def generate(self, model, prompts, device):
        tok, G = self.tok, self.group_size
        enc = tok(prompts, return_tensors="pt", padding=True).to(device)   # left padded
        model.eval()
        out = model.generate(**enc, do_sample=True, temperature=self.temperature, top_p=self.top_p, top_k=0,
                             max_new_tokens=self.max_new_tokens, num_return_sequences=G,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True)
        plen = enc["input_ids"].shape[1]
        prompt_ids = enc["input_ids"].repeat_interleave(G, dim=0)
        prompt_mask = enc["attention_mask"].repeat_interleave(G, dim=0)
        comp = out[:, plen:]
        n, length = comp.shape
        is_eos = comp == tok.eos_token_id
        first_eos = torch.where(is_eos.any(dim=1), is_eos.int().argmax(dim=1), torch.full((n,), length, device=device))
        mask = (torch.arange(length, device=device)[None, :] <= first_eos[:, None]).long()
        return prompt_ids, prompt_mask, comp, mask, is_eos.any(dim=1)

    def close(self):
        pass


class VllmRollout:
    """Colocated vLLM sampler (CUDA only, much faster): the base model served with LoRA enabled. After every optimizer step `sync(model)` writes the
    current adapter to a temp folder and hands it to vLLM as a LoRARequest, so rollouts come from the current policy (before the first sync: the base model).
    Create it BEFORE loading the training model (it claims its share of GPU memory at start). Generation and training never run at the same time."""

    def __init__(self, model_path, tok, *, lora_rank, group_size, max_new_tokens, temperature=1.0, top_p=1.0,
                 gpu_memory=0.3, max_model_len=None, enforce_eager=False, seed=0):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM
        if lora_rank not in (1, 8, 16, 32, 64, 128, 256, 320, 512):
            raise SystemExit(f"rollout='vllm' supports LoRA ranks 8/16/32/64/128/256, got {lora_rank}")
        self.tok, self.group_size, self.max_new_tokens, self.temperature, self.top_p = tok, group_size, max_new_tokens, temperature, top_p
        self.tmp = tempfile.mkdtemp(prefix="laser_lora_")
        self.request, self.version = None, 0
        self.llm = LLM(model=str(model_path), dtype=vllm_dtype(), enable_lora=True, max_lora_rank=lora_rank, seed=seed,
                       gpu_memory_utilization=gpu_memory, enforce_eager=enforce_eager,
                       max_model_len=max_model_len or max_new_tokens + 1024)

    def sync(self, model):
        """Make the next rollouts use the current adapter weights."""
        from vllm.lora.request import LoRARequest
        self.version += 1
        path = os.path.join(self.tmp, f"v{self.version}")
        model.save_pretrained(path)
        old, self.request = self.request, LoRARequest(f"policy_v{self.version}", self.version, path)
        if old is not None:
            shutil.rmtree(old.lora_path, ignore_errors=True)

    def generate(self, model, prompts, device):          # `model` is unused: vLLM holds its own copy, updated by sync
        from vllm import SamplingParams
        tok, G = self.tok, self.group_size
        enc = tok(prompts, return_tensors="pt", padding=True)
        sp = SamplingParams(n=G, temperature=self.temperature, top_p=self.top_p, top_k=-1, max_tokens=self.max_new_tokens)
        outs = self.llm.generate(prompts, sp, lora_request=self.request, use_tqdm=False)
        seqs, finished = [], []
        for o in outs:
            for c in o.outputs:
                ids = list(c.token_ids)
                stopped = c.finish_reason == "stop"
                if stopped and (not ids or ids[-1] not in (tok.eos_token_id, tok.pad_token_id)):
                    ids.append(tok.eos_token_id)       # keep the stop token in the sequence, like the transformers path does
                seqs.append(ids)
                finished.append(stopped)
        width = max(1, max(len(x) for x in seqs))
        comp = torch.full((len(seqs), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, ids in enumerate(seqs):
            comp[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[i, :len(ids)] = 1
        return (enc["input_ids"].repeat_interleave(G, dim=0).to(device), enc["attention_mask"].repeat_interleave(G, dim=0).to(device),
                comp.to(device), mask.to(device), torch.tensor(finished, device=device))

    def close(self):
        del self.llm
        shutil.rmtree(self.tmp, ignore_errors=True)
        free_gpu()


def make_rollout(kind, model_path, tok, params, seed=0):
    """The backend named by a method's `rollout` parameter."""
    if kind not in BACKENDS:
        raise SystemExit(f"rollout must be one of {BACKENDS}, got '{kind}'")
    common = dict(group_size=params["group_size"], max_new_tokens=params["max_new_tokens"],
                  temperature=params["temperature"], top_p=params["top_p"])
    if kind == "hf":
        return HfRollout(tok, **common)
    return VllmRollout(model_path, tok, lora_rank=params["rank"], gpu_memory=params["vllm_gpu_memory"],
                       max_model_len=params["vllm_max_model_len"], enforce_eager=params["vllm_enforce_eager"], seed=seed, **common)
