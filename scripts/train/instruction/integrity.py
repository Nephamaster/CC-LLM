"""Precision-aligned probes for the EOS adapter, merge and published checkpoint."""
from __future__ import annotations

from pathlib import Path


def bare_state(model):
    import torch

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    state = {"outer_amp_wrapper": hasattr(model, "_original_forward"),
             "base_amp_wrapper": hasattr(base, "_original_forward"),
             "autocast_cpu": torch.is_autocast_enabled("cpu"),
             "autocast_cuda": torch.is_autocast_enabled("cuda")}
    if any(state.values()):
        raise ValueError(f"EOS integrity probes require bare HF without AMP: {state}")
    return state


def points(processor, base, adapter, dev):
    import json
    from scripts.train.downstream import plugin  # noqa: F401 -- finish runs outside the training process
    from scripts.evaluation.inference import training_contract, training_template
    from scripts.train.downstream.dev_check import encoded_case, fixed_samples

    contract = training_contract(base, adapter)
    args = json.loads(Path(contract["args_path"]).read_text())
    template = training_template(processor, contract, args.get("max_length") or 4096)
    result = []
    for sample in fixed_samples(dev, "instruction", 2):
        _, prefix, tail, token_id, supervised, aligned = encoded_case(template, sample)
        if not supervised or not aligned:
            raise ValueError("EOS merge probes require aligned, EOS-supervised complete Dev references")
        ids = prefix + tail
        position = max(i for i, value in enumerate(ids) if value == token_id)
        result.append({"dev_index": sample["index"], "input_ids": ids[:position]})
    return result


def logits(model, samples):
    import torch
    from scripts.train.downstream.dev_check import forward

    bare_state(model)
    model.eval()
    with torch.inference_mode():
        return [forward(model, point["input_ids"]).logits[0, -1].float().cpu() for point in samples]


def compare(left, right, *, dtype):
    import torch

    atol, rtol = ((1e-4, 1e-4) if dtype == torch.float32 else
                  (0.1, 0.02) if dtype == torch.bfloat16 else (0.02, 0.005))
    if not left or len(left) != len(right):
        raise ValueError("EOS probe point sets differ or are empty")
    result = []
    for a, b in zip(left, right):
        if a.shape != b.shape:
            raise ValueError("EOS probe vocabulary shapes differ")
        result.append({"exact_logits": torch.equal(a, b),
            "numeric_close": bool(torch.isclose(a, b, atol=atol, rtol=rtol).all()),
            "max_abs_error": float((a.double() - b.double()).abs().max()),
            "argmax_same": a.argmax().item() == b.argmax().item(), "atol": atol, "rtol": rtol})
    return result


def require_comparison(values):
    if not values or not all(v["numeric_close"] and v["argmax_same"] for v in values):
        raise ValueError(f"EOS precision-aligned logits check failed: {values}")


def cast_for_export(model, dtype):
    # RoPE's nonpersistent FP32 buffers are reconstructed by the loader. Casting
    # them with the weights would change the pre-save reference, not the file.
    retained = [(path, module, name, value.detach().clone())
                for path, module in model.named_modules()
                for name, value in module.named_buffers(recurse=False)
                if name in module._non_persistent_buffers_set and value.is_floating_point()]
    model.to(dtype)
    for _, module, name, value in retained:
        module._buffers[name] = value
    return {f"{path}.{name}".lstrip("."): str(value.dtype) for path, _, name, value in retained}


def merged_row(model, token_id, expected):
    import torch

    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    if hasattr(embedding, "token_adapter") or hasattr(head, "token_adapter"):
        raise ValueError("merged model still contains a token adapter")
    tied = embedding.weight is head.weight
    if tied != bool(model.config.tie_word_embeddings):
        raise ValueError("merged checkpoint changed input/output weight tying")
    for layer, target in zip((embedding, head), expected, strict=True):
        actual = layer.weight[token_id].detach().cpu()
        if not torch.isfinite(actual).all() or not torch.equal(actual, target.to(actual.dtype)):
            raise ValueError("merged or reloaded checkpoint lost an EOS row")
    return {"tied": tied, "eos_row_matches_adapter": True}
