"""Measure a full-length Phase 2 update in a disposable process. Never save probe weights."""
import argparse
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def measure(model, optimizer, tokens, batch):
    ids = tokens.expand(batch, -1).contiguous()
    mask = torch.ones_like(ids)

    def backward():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(input_ids=ids, attention_mask=mask, use_cache=False, return_aux_logits=False)
            output.logits = output.logits.float()
            loss = model.multitask_loss_sums(output, ids)["clm_sum"] / (ids.numel() - batch)
        loss.backward()
        return loss.detach()

    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    backward()
    optimizer.step()  # lr=0, allocate the Adam states before measuring accumulated gradients
    torch.cuda.synchronize()
    start = time.monotonic()
    for _ in range(3):
        loss = backward()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite batch probe loss")
    return {"batch": batch, "peak_bytes": torch.cuda.max_memory_allocated(),
            "tokens_per_second": round(3 * ids.numel() / elapsed, 2)}


def probe(path, phase, world):
    free, total = torch.cuda.mem_get_info()
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().train()
    if not getattr(model.config, "cc_ablation", None) or not model.config.pgca_enabled:
        raise ValueError("Expected an active structural ablation")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for name, param in model.named_parameters():
        branch = ".pgca_attn." in name or name.startswith("model.feature_memory_builder.")
        param.requires_grad_(not name.startswith("auxiliary_heads.") and (phase == "b" or branch))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0, fused=True)
    # The single-device probe does not allocate the DDP gradient buckets or NCCL buffers.
    reserve = sum(p.numel() * p.element_size() for p in params) + 2 * 1024**3
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True)
    text = tok.encode("银行行长研究音乐与文字，春风又绿江南岸。", add_special_tokens=False)
    ids = torch.tensor((text * (4096 // len(text) + 1))[:4096], device="cuda").unsqueeze(0)
    trials = []
    for batch in (1, 2, 4, 8, 16, 32, 64):
        if batch * world > 128:
            break
        try:
            row = measure(model, optimizer, ids, batch)
        except torch.cuda.OutOfMemoryError:
            trials.append({"batch": batch, "oom": True})
            break
        row["fits"] = row["peak_bytes"] + reserve <= free
        trials.append(row)
        print(phase, row, flush=True)
        if not row["fits"]:
            break
        gc.collect()
    safe = [t for t in trials if t.get("fits")]
    if not safe:
        raise RuntimeError(f"No safe Phase 2-{phase} batch on {torch.cuda.get_device_name()}: {trials}")
    best = max(t["tokens_per_second"] for t in safe)
    chosen = max(t["batch"] for t in safe if t["tokens_per_second"] >= 0.95 * best)
    return dict(phase=phase, gpu=torch.cuda.get_device_name(), model=str(path), world=world,
                free_bytes=free, total_bytes=total, reserve_bytes=reserve, trials=trials,
                batch=chosen, accumulation=128 // (chosen * world))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("phase", choices=["a", "b"])
    parser.add_argument("world", type=int, choices=[2, 8])
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = probe(args.model, args.phase, args.world)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
