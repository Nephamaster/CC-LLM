"""Export dtype handling and the optional standalone Dev probe."""
from __future__ import annotations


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


def cast_for_export(model, dtype):
    """Cast saved weights without changing the precision of reconstructed RoPE buffers."""
    retained = [(module, name, value) for module in model.modules()
                for name, value in module.named_buffers(recurse=False)
                if name in module._non_persistent_buffers_set and value.is_floating_point()]
    model.to(dtype)
    for module, name, value in retained:
        module._buffers[name] = value
