"""Offline functional checks. No downloads, services or saved weights."""

import tempfile
from pathlib import Path


def run():
    import torch
    from peft import LoraConfig, get_peft_model

    from src.configuration_qwen3_pgca import Qwen3PGCAConfig
    from src.modeling_qwen3_pgca import Qwen3PGCAForCausalLM

    from .interventions import MODES, BranchMonitor, check_cache, intervene

    torch.manual_seed(42)
    vocab = {
        k: 12 for k in ("pinyin", "shengmu", "yunmu", "tone", "stroke_count", "radical_stroke", "structure")
    }
    cfg = Qwen3PGCAConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=18,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        pgca_max_pinyin_per_char=2,
        use_pgca=True,
        pgca_layers=list(range(9, 18)),
        pgca_feature_vocab_sizes=vocab,
        pgca_feature_embedding_dim=8,
        pgca_context_enabled=True,
        pgca_context_mode="hierarchical",
        pgca_context_hidden_size=32,
        pgca_context_num_heads=4,
        pgca_context_intermediate_size=48,
        pgca_context_num_layers=4,
        pgca_zero_init_output=False,
        tie_word_embeddings=True,
    )
    model = Qwen3PGCAForCausalLM(cfg).eval()
    builder = model.model.feature_memory_builder
    for name, buf in builder.named_buffers(recurse=False):
        if buf.dtype == torch.bool:
            buf.fill_(True)
        elif name != "token_type_ids":
            buf.random_(3, 11)
    inputs = torch.tensor([[1, 2, 3, 4]])

    class Tokens:
        def encode(self, text, **kw):
            return [1, 2, 3, 4]

    with torch.no_grad():

        def get():
            return model(inputs, use_cache=False).logits

        ref = get()
        for mode in MODES:
            with intervene(model, mode):
                assert check_cache(model, Tokens(), mode)["deployment_cache"]["passed"], mode
                if mode != "full":
                    assert not torch.equal(ref, get()), mode
                if mode == "off":
                    off = get()
            torch.testing.assert_close(get(), ref, rtol=0, atol=0)
        model.config.pgca_enabled = False
        torch.testing.assert_close(get(), off, rtol=0, atol=0)
        model.config.pgca_enabled = True
        for layer in model.model.layers[9:]:
            layer.pgca_attn.o_proj.weight.zero_()
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["o_proj"])).train()
    monitor = BranchMonitor(model)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    for i in range(8):
        optimizer.zero_grad()
        model(inputs, labels=inputs, use_cache=False).loss.backward()
        optimizer.step()
    with tempfile.TemporaryDirectory() as tmp:
        monitor.finish(8, Path(tmp) / "monitor.json")
    print("Passed all PGCA interventions, cache checks, restoration and eight Full-0 LoRA updates.")


if __name__ == "__main__":
    run()
