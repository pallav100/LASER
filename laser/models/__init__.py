"""Model plumbing shared by every method: devices, loading, LoRA, and saving a merged checkpoint."""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import torch

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def log(message):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


def resolve_model(repo_id: str, name: str | None = None) -> str:
    """Models come from the Hugging Face Hub and live in its cache (downloaded once). `name` is ignored (kept for callers)."""
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo_id)


def free_gpu():
    """Release GPU memory held by finished objects and PyTorch's cache (call after a stage, before inference)."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def vllm_dtype() -> str:
    """The dtype name vLLM should use on this GPU (same rule as get_dtype('auto'))."""
    return "bfloat16" if get_dtype("auto", get_device()) == torch.bfloat16 else "half"


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def get_dtype(name: str, device: str):
    if name == "auto":      # bfloat16 where the GPU has it (Ampere, e.g. A100: no overflow, no loss scaler); a T4 has none: half precision
        if device == "cuda":
            return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        return torch.bfloat16 if device == "mps" else torch.float32
    return getattr(torch, name)


def load_tokenizer(path, padding_side="right"):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok.padding_side = padding_side
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path, dtype, device):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, local_files_only=True).to(device)


def attach_lora(model, rank, alpha, dropout):
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    return model


def save_merged(model, tokenizer, out_dir, source_dir):
    """Adapter -> out_dir/adapter, merged full model + tokenizer -> out_dir (what inference loads)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir / "adapter")
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged.generation_config.eos_token_id = tokenizer.eos_token_id
    merged.generation_config.pad_token_id = tokenizer.pad_token_id
    merged.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    for name in ("vocab.json", "merges.txt", "LICENSE"):
        src = Path(source_dir) / name
        if src.exists() and not (out_dir / name).exists():
            shutil.copy(src, out_dir / name)
