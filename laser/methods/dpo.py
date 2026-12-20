"""DPO (Direct Preference Optimization) on (prompt, chosen, rejected) records, with a LoRA adapter.

loss = -log sigmoid( beta * [ (logp_policy(chosen) - logp_ref(chosen)) - (logp_policy(rejected) - logp_ref(rejected)) ] )
The reference is the starting model (adapter switched off). Start from an SFT checkpoint for best results.
"""
import random
from datetime import datetime

import torch
import torch.nn.functional as F

from ..models import attach_lora, get_device, get_dtype, load_model, load_tokenizer, log, save_merged
from ..registry import register_method
from .lora_sft import build_example, collate

DEFAULTS = dict(epochs=1, max_steps=None, batch_size=2, grad_accum=8, lr=5e-5, beta=0.1, rank=16, alpha=32,
                dropout=0.0, max_len=1024, dtype="auto")
SMOKE = dict(epochs=1, max_steps=2, batch_size=2, grad_accum=1, max_len=256)


def seq_logps(model, batch):
    """Per-row sum of log-probs of the response tokens (labels != -100)."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    mask = labels != -100
    lp = torch.gather(logits.log_softmax(-1), 2, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(dim=1)


@register_method("dpo", defaults=DEFAULTS, smoke=SMOKE, needs=["prompt", "chosen", "rejected"],
                 description="Direct Preference Optimization on chosen/rejected pairs (no reward model, no sampling).")
def dpo(ctx):
    from transformers import get_cosine_schedule_with_warmup
    a = ctx.params
    random.seed(ctx.seed)
    torch.manual_seed(ctx.seed)
    device = get_device()
    dtype = get_dtype(a["dtype"], device)
    tok = load_tokenizer(ctx.model_path)
    pairs = []
    for r in ctx.records:
        c = build_example(tok, r["prompt"], r["chosen"], a["max_len"])
        j = build_example(tok, r["prompt"], r["rejected"], a["max_len"])
        if c and j:
            pairs.append((c, j))
    log(f"{len(pairs)} preference pairs kept, {len(ctx.records) - len(pairs)} dropped")
    group = a["batch_size"] * a["grad_accum"]
    steps_per_epoch = len(pairs) // group
    if steps_per_epoch == 0:
        raise SystemExit(f"Only {len(pairs)} pairs, fewer than one optimizer step needs ({group})")
    total = a["max_steps"] or steps_per_epoch * a["epochs"]

    model = load_model(ctx.model_path, dtype, device)
    model.config.use_cache = False
    model = attach_lora(model, a["rank"], a["alpha"], a["dropout"])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a["lr"], weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.1 * total)), total)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16 and device == "cuda"))

    history, step, started = [], 0, datetime.now()
    model.train()
    for epoch in range(a["epochs"]):
        order = list(range(len(pairs)))
        random.shuffle(order)
        for g in range(steps_per_epoch):
            if step >= total:
                break
            idx = order[g * group:(g + 1) * group]
            loss_sum = acc_sum = margin_sum = 0.0
            for m in range(a["grad_accum"]):
                micro = [pairs[i] for i in idx[m * a["batch_size"]:(m + 1) * a["batch_size"]]]
                n = len(micro)
                batch = collate([p[0] for p in micro] + [p[1] for p in micro], tok.pad_token_id, device)   # chosen rows, then rejected rows
                with torch.no_grad(), model.disable_adapter():
                    ref = seq_logps(model, batch)
                pol = seq_logps(model, batch)
                margin = a["beta"] * ((pol[:n] - ref[:n]) - (pol[n:] - ref[n:]))
                loss = -F.logsigmoid(margin).mean() / a["grad_accum"]
                scaler.scale(loss).backward()
                loss_sum += loss.item(); acc_sum += (margin > 0).float().mean().item() / a["grad_accum"]
                margin_sum += margin.mean().item() / a["grad_accum"]
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            history.append({"step": step, "epoch": epoch + 1, "loss": loss_sum, "reward_accuracy": acc_sum, "reward_margin": margin_sum})
            if step % 10 == 0 or step in (1, total):
                log(f"epoch {epoch + 1} step {step}/{total} loss {loss_sum:.4f} acc {acc_sum:.2f}")
        if step >= total:
            break
    seconds = (datetime.now() - started).total_seconds()
    save_merged(model, tok, ctx.out_dir, ctx.model_path)
    return {"pairs": len(pairs), "optimizer_steps": step, "train_seconds": seconds, "history": history}
