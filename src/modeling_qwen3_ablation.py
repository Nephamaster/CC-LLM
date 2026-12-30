"""Trainable CC-LLM ablations. This runtime is exported only for A03, M02 and M03."""

from __future__ import annotations

import torch
from torch import nn

from .modeling_qwen3_pgca import Qwen3PGCAForCausalLM, Qwen3PGCAModel


class MaskedMeanProjection(nn.Module):
    """Keep the injection point but replace cross attention with a layer-local linear map."""

    def __init__(self, width):
        super().__init__()
        self.o_proj = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.o_proj.weight)

    def forward(self, hidden_states, feature_memory, feature_mask):
        count = feature_mask.sum(dim=-1, keepdim=True)
        valid = feature_memory.masked_fill(~feature_mask.unsqueeze(-1), 0)
        mean = valid.sum(dim=-2) / count.clamp_min(1)
        return self.o_proj(mean).masked_fill(count == 0, 0)


class SingleModality(nn.Module):
    """Retain only the selected embedding and projector, preserving slot numbering."""

    def __init__(self, original, phonetic):
        super().__init__()
        self.phonetic = phonetic
        names = (("pinyin", "shengmu", "yunmu", "tone") if phonetic
                 else ("stroke_count", "radical_stroke", "structure"))
        self.names = names
        for name in names:
            setattr(self, name + "_embed", getattr(original, name + "_embed"))
        if phonetic:
            self.pinyin_projector = original.pinyin_projector
        else:
            self.shape_projector = original.shape_projector

    def forward(self, ids):
        hanzi = ids["is_hanzi"].bool()
        features = torch.cat([getattr(self, name + "_embed")(ids[name + "_ids"]) for name in self.names], dim=-1)
        if self.phonetic:
            pinyin = self.pinyin_projector(features)
            active = ids["pinyin_mask"].bool() & hanzi[..., None] & (ids["pinyin_ids"] > 2)
            shape = torch.zeros_like(pinyin[..., :1, :])
            mask = torch.cat((active, torch.zeros_like(hanzi[..., None])), dim=-1)
        else:
            shape = self.shape_projector(features).unsqueeze(-2)
            slots = ids["pinyin_mask"].shape[-1]
            pinyin = shape.new_zeros((*shape.shape[:2], slots, shape.shape[-1]))
            active = hanzi & ((ids["stroke_count_ids"] > 2) | (ids["radical_stroke_ids"] > 2)
                              | (ids["structure_ids"] > 2))
            mask = torch.cat((torch.zeros_like(ids["pinyin_mask"], dtype=torch.bool), active[..., None]), dim=-1)
        memory = torch.cat((pinyin, shape), dim=-2)
        return memory.masked_fill(~mask[..., None], 0), mask


class NoPinyinSignal(nn.Module):
    def forward(self, missing):
        return 0


def configure_modules(core, config):
    variant = config.cc_ablation
    if variant == "A03":
        for i in config.pgca_layers:
            core.layers[i].pgca_attn = MaskedMeanProjection(config.hidden_size)
    elif variant in ("M02", "M03"):
        builder = core.feature_memory_builder
        builder.feature_embedding = SingleModality(builder.feature_embedding, variant == "M02")
        if variant == "M03":
            for encoder in builder.context_encoders:
                encoder.missing_pinyin_embedding = NoPinyinSignal()
    else:
        raise ValueError(f"Unsupported ablation {variant}")


class AblationModel(Qwen3PGCAModel):
    def __init__(self, config):
        super().__init__(config)
        configure_modules(self, config)


class AblationForCausalLM(Qwen3PGCAForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        configure_modules(self.model, config)


AblationModel.register_for_auto_class("AutoModel")
AblationForCausalLM.register_for_auto_class("AutoModelForCausalLM")
