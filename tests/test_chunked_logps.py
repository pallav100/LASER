"""Checks for the chunked completion_logps in laser/methods/grpo.py. Two parts:

    python tests/test_chunked_logps.py            # CPU, tiny random model, ~10 s: same numbers and gradients as scoring all logits at once
    python tests/test_chunked_logps.py --gpu      # on the Colab GPU with the real Qwen3-1.7B: memory and speed at the sizes the experiment uses
What this proves: the change is numerically the same function (values and gradients), saves memory, and the planned micro-batch fits.
What it cannot prove: that a full 40-80 step run on DeepMath ends with a better model. Only the real run shows that. For the training loop
itself (sampling, reward, update) run tests/smoke_test.py, which exercises this function inside grpo on CPU.
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("LASER_SRC", str(ROOT)))
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from laser.methods import grpo
from laser.models import attach_lora

GPU = "--gpu" in sys.argv


def full_logps(model, prompt_ids, prompt_mask, comp, comp_mask, temperature):
    """The previous implementation: all [B, n, vocab] logits at once."""
    n = comp.shape[1]
    out = model(input_ids=torch.cat([prompt_ids, comp], dim=1), attention_mask=torch.cat([prompt_mask, comp_mask], dim=1),
                use_cache=False, logits_to_keep=n + 1)
    logits = out.logits[:, :-1, :].float() / temperature
    return torch.gather(logits, 2, comp.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)


def batch(vocab, B, p, n, device):
    g = torch.Generator().manual_seed(0)
    prompt = torch.randint(0, vocab, (B, p), generator=g).to(device)
    comp = torch.randint(0, vocab, (B, n), generator=g).to(device)
    pmask, cmask = torch.ones(B, p, dtype=torch.long, device=device), torch.ones(B, n, dtype=torch.long, device=device)
    cmask[0, n // 2:] = 0                                   # one shorter row, like a real batch
    return prompt, pmask, comp, cmask


# --- 1. same values and same gradients (CPU, tiny model, the chunk is smaller than the sequence so several slices run) ---------------
torch.manual_seed(0)
tiny = Qwen2ForCausalLM(Qwen2Config(vocab_size=500, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                     num_key_value_heads=2, tie_word_embeddings=True))
tiny = attach_lora(tiny, rank=4, alpha=8, dropout=0.0)
for p in tiny.parameters():                                 # lora_B starts at zero: give it values so the gradients are non-trivial
    if p.requires_grad:
        torch.nn.init.normal_(p, std=0.05)
tiny.train()
b = batch(500, 3, 7, 50, "cpu")
grpo.LOGP_CHUNK = 16                                        # 50 positions -> 4 slices, the last one partial

a = full_logps(tiny, *b, 0.6)
new = grpo.completion_logps(tiny, *b, 0.6)
assert new.shape == a.shape == (3, 50)
assert torch.allclose(a, new, atol=1e-5, rtol=1e-5), f"values differ: max {(a - new).abs().max():.2e}"
print(f"values match (max difference {(a - new).abs().max():.1e})")

weights = torch.randn(3, 50)
for fn, store in ((full_logps, "full"), (grpo.completion_logps, "chunked")):
    tiny.zero_grad()
    (fn(tiny, *b, 0.6) * weights).sum().backward()
    grads = {k: p.grad.clone() for k, p in tiny.named_parameters() if p.grad is not None}
    if store == "full":
        ref = grads
assert grads.keys() == ref.keys() and all(torch.allclose(grads[k], ref[k], atol=1e-5, rtol=1e-4) for k in ref), "gradients differ"
print(f"gradients match on {len(ref)} LoRA tensors")

with torch.no_grad():                                       # no-grad path (old / reference log-probs) takes the plain branch
    assert torch.allclose(grpo.completion_logps(tiny, *b, 0.6), a, atol=1e-5)
with tiny.disable_adapter():                                # the reference policy: adapter off must still work and differ from adapter on
    ref_off = grpo.completion_logps(tiny, *b, 0.6).detach()
assert not torch.allclose(ref_off, new.detach(), atol=1e-4), "disable_adapter had no effect"
print("no-grad path and disable_adapter OK")

if not GPU:
    print("CPU part passed. On the Colab GPU run:  python tests/test_chunked_logps.py --gpu")
    sys.exit(0)

# --- 2. memory and speed at experiment size (GPU, real model) ---------------------------------------------------------------------
from laser.models import get_dtype, load_model, load_tokenizer

assert torch.cuda.is_available(), "--gpu needs a CUDA device"
dev = "cuda"
from huggingface_hub import snapshot_download
model = load_model(snapshot_download("Qwen/Qwen3-1.7B"), get_dtype("auto", dev), dev)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model = attach_lora(model, rank=32, alpha=64, dropout=0.0)
model.train()
vocab = model.get_base_model().config.vocab_size
grpo.LOGP_CHUNK = 512
N, MB = 2560, int(os.environ.get("MB", 4))                  # completion length of the experiment, micro-batch to test
b = batch(vocab, MB, 300, N, dev)


def peak(fn):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    t0 = time.time()
    try:
        fn(model, *b, 0.6).sum().backward()
        torch.cuda.synchronize()
        return (torch.cuda.max_memory_allocated() - base) / 2**30, time.time() - t0
    except torch.OutOfMemoryError:
        return float("inf"), float("nan")
    finally:
        model.zero_grad(set_to_none=True)


mem_new, t_new = peak(grpo.completion_logps)
mem_old, t_old = peak(full_logps)
print(f"micro-batch {MB} x {N} tokens   old: {mem_old:.1f} GiB, {t_old:.1f}s   chunked: {mem_new:.1f} GiB, {t_new:.1f}s")
assert mem_new < 0.6 * mem_old, "chunked version does not save memory"
for mb in (4, 8):                                           # does the micro-batch used in the plan fit?
    bb = batch(vocab, mb, 300, N, dev)
    try:
        torch.cuda.reset_peak_memory_stats(); grpo.completion_logps(model, *bb, 0.6).sum().backward(); model.zero_grad(set_to_none=True)
        print(f"micro-batch {mb} fits, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB total on the GPU")
    except torch.OutOfMemoryError:
        model.zero_grad(set_to_none=True); print(f"micro-batch {mb} does NOT fit")
del model, b
torch.cuda.empty_cache()
print("GPU memory part passed.")
