"""Offline test of checkpoint export, trainable branches and HF reload on a small CPU model."""
import json
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from src.configuration_qwen3_pgca import Qwen3PGCAConfig
from src.modeling_qwen3_pgca import Qwen3PGCAForCausalLM
from src.pgca.build_pgca import AUTO_MAP, copy_runtime_code, save_pretrained_without_auto_copy
from scripts.acl2027.ablations.prepare import START, prepare
from scripts.acl2027.ablations.stopping import stop_decision
from scripts.acl2027.interventions import check_cache


class Tokens:
    def encode(self, text, **kwargs):
        return [1, 2, 3, 4]


def run():
    history = [dict(step=0, eval_clm_loss=1.95, eval_clm_tokens=20)]
    for loss, tokens, stop in ((1.945, 20, False), (1.9451, 20, True), (1.96, 20, True),
                               (float("nan"), 20, False), (1.9451, 19, False)):
        metrics = dict(eval_clm_loss=loss, eval_clm_tokens=tokens)
        assert bool(stop_decision(history, 500, metrics, 20)) == stop
    torch.manual_seed(42)
    names = ("pinyin", "shengmu", "yunmu", "tone", "stroke_count", "radical_stroke", "structure")
    config = Qwen3PGCAConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=28,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, use_pgca=True, pgca_enabled=False,
        pgca_layers=list(range(9, 18)), pgca_max_pinyin_per_char=2, pgca_feature_vocab_sizes=dict.fromkeys(names, 12),
        pgca_feature_embedding_dim=8, pgca_context_enabled=True, pgca_context_mode="hierarchical",
        pgca_context_hidden_size=32, pgca_context_num_heads=4, pgca_context_intermediate_size=48,
        tie_word_embeddings=True, use_cache=False, auto_map=AUTO_MAP)
    original = Qwen3PGCAForCausalLM(config).eval()
    source = original.model.feature_memory_builder
    for name, value in source.named_buffers(recurse=False):
        if value.dtype == torch.bool:
            value.fill_(True)
        elif name != "token_type_ids":
            value.random_(3, 11)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    raw, mask = source.feature_embedding(source.lookup(ids))
    with tempfile.TemporaryDirectory() as tmp:
        parent = Path(tmp) / "initial"
        save_pretrained_without_auto_copy(original, parent)
        copy_runtime_code(parent)
        (parent / "cc_llm_state.json").write_text(json.dumps({"stage": "phase1", "global_step": 1572}))
        for variant, start in START.items():
            path = Path(tmp) / variant
            prepare(parent, path, variant)
            model, info = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, local_files_only=True,
                                                               output_loading_info=True)
            assert not info["unexpected_keys"] and not (set(info["missing_keys"]) - {"lm_head.weight"})
            core = model.model
            builder = core.feature_memory_builder
            assert torch.equal(core.embed_tokens.weight, original.model.embed_tokens.weight)
            if variant == "A02":
                assert not builder.context_encoders
                x, valid = builder(ids)
                assert torch.equal(x, raw) and torch.equal(valid, mask)
            else:
                assert len(builder.context_encoders) == 3
            if variant in ("M02", "M03"):
                x, valid = builder.feature_embedding(builder.lookup(ids))
                keep = slice(None, -1) if variant == "M02" else slice(-1, None)
                drop = slice(-1, None) if variant == "M02" else slice(None, -1)
                assert torch.equal(x[:, :, keep], raw[:, :, keep]) and torch.equal(valid[:, :, keep], mask[:, :, keep])
                assert not valid[:, :, drop].any() and not x[:, :, drop].count_nonzero()
            if variant == "A03":
                proj = core.layers[start].pgca_attn
                assert list(proj.state_dict()) == ["o_proj.weight"] and not proj.o_proj.weight.count_nonzero()
                with torch.no_grad():
                    proj.o_proj.weight.copy_(torch.eye(32))
                    valid = mask.clone()
                    valid[:, 0, :] = False
                    valid[:, :, 1] = False
                    y = proj(None, raw, valid)
                    assert not y[:, 0].count_nonzero()
                    torch.testing.assert_close(y[:, 1:], raw[:, 1:, [0, 2]].mean(dim=2))
                    proj.o_proj.weight.zero_()
            else:
                for offset in range(9):
                    assert torch.equal(core.layers[start+offset].pgca_attn.q_proj.weight,
                                       original.model.layers[9+offset].pgca_attn.q_proj.weight)
            for name, p in model.named_parameters():
                p.requires_grad_(".pgca_attn." in name or "feature_memory_builder." in name)
            opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
            model.train()
            for _ in range(2):
                opt.zero_grad()
                loss = model(ids, labels=ids, use_cache=False).loss
                loss.backward()
                assert torch.isfinite(loss)
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
                opt.step()
            assert torch.equal(core.embed_tokens.weight, original.model.embed_tokens.weight)
            assert check_cache(model.eval(), Tokens(), "full")["deployment_cache"]["passed"]
            saved = Path(tmp) / f"saved_{variant}"
            model.save_pretrained(saved)
            reloaded = AutoModelForCausalLM.from_pretrained(saved, trust_remote_code=True, local_files_only=True)
            torch.testing.assert_close(model(ids).logits, reloaded(ids).logits)
            print(variant, "passed", flush=True)


if __name__ == "__main__":
    run()
