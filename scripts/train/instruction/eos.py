"""EOS-row LoRA contract for General-SFT checkpoints."""
from __future__ import annotations

import json
from pathlib import Path

from swift.tuner_plugin.base import PeftTuner

from scripts.evaluation.common import write_json

TUNER = "cc_llm_instruction_lora"
CONTRACT = "eos_training.json"


def eos_id(tokenizer):
    ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if len(ids) != 1 or tokenizer.get_vocab().get("<|im_end|>") != ids[0]:
        raise ValueError("General-SFT requires a single, registered im_end token")
    return ids[0]


def raw_layer(module):
    return module.token_adapter.base_layer if hasattr(module, "token_adapter") else module


def row_spec(token_id, tied):
    return [token_id] if tied else {"embed_tokens": [token_id], "lm_head": [token_id]}


def deltas(model):
    return tuple(m.token_adapter.trainable_tokens_delta["default"]
                 for m in (model.get_input_embeddings(), model.get_output_embeddings()))


def contract(model, token_id, *, training=False):
    import torch

    configs = getattr(model, "peft_config", {})
    if set(configs) != {"default"}:
        raise ValueError("General-SFT requires exactly one default LoRA adapter")
    config = configs["default"]
    base, head = map(raw_layer, (model.get_input_embeddings(), model.get_output_embeddings()))
    tied = base.weight is head.weight
    if tied != bool(model.config.tie_word_embeddings) or head.bias is not None:
        raise ValueError("unexpected output head or embedding sharing")
    if config.trainable_token_indices != row_spec(token_id, tied) or config.modules_to_save:
        raise ValueError("INS requires trainable im_end rows and no full saved modules")
    left, right = deltas(model)
    if (left is right) != tied:
        raise ValueError("EOS parameters must preserve the backbone's weight tying")
    rows = {id(left): left, id(right): right}
    if any(tuple(row.shape) != (1, base.weight.shape[1]) or not torch.isfinite(row).all()
           for row in rows.values()):
        raise ValueError("invalid EOS row")
    names = [name for name, p in model.named_parameters() if id(p) in rows]
    if len(names) != len(rows) or (training and not all(p.requires_grad for p in rows.values())):
        raise ValueError("incomplete EOS parameters")
    return {"schema_version": 1, "eos_token": "<|im_end|>", "eos_id": token_id,
            "row_parameter_names": names, "row_parameters": sum(p.numel() for p in rows.values()),
            "row_dtype": str(left.dtype), "base_weights_tied": tied, "row_parameter_shared": tied}


def saved_state_check(model, directory, *, strict_dtype=True):
    import torch
    from peft import get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights

    expected = get_peft_model_state_dict(model, save_embedding_layers=False)
    saved = load_peft_weights(str(directory), device="cpu", local_files_only=True)
    if expected.keys() != saved.keys():
        raise ValueError("saved adapter keys differ from the in-memory adapter")
    for name, value in expected.items():
        actual = saved[name]
        if (strict_dtype and value.dtype != actual.dtype) or not torch.equal(value.detach().cpu(), actual):
            raise ValueError(f"saved adapter value differs: {name}")
    rows = [name for name in saved if "trainable_tokens_delta" in name]
    if len(rows) != len({id(p) for p in deltas(model)}):
        raise ValueError("saved adapter must contain the expected EOS row states")
    return {"all_values_equal": True, "keys": len(saved), "token_row_keys": rows}


def read_contract(directory, tokenizer=None):
    path = Path(directory) / CONTRACT
    if not path.is_file():
        raise ValueError("checkpoint lacks the General-SFT EOS contract; legacy LoRA-only resume is unsupported")
    saved = json.loads(path.read_text())
    if saved.get("schema_version") != 1 or saved.get("eos_token") != "<|im_end|>":
        raise ValueError("unknown General-SFT EOS contract")
    if tokenizer is not None and saved["eos_id"] != eos_id(tokenizer):
        raise ValueError("checkpoint EOS ID differs from the current tokenizer")
    return saved


def check_reloaded(model, directory, tokenizer):
    saved = read_contract(directory, tokenizer)
    current = contract(model, saved["eos_id"])
    for key in ("row_parameters", "base_weights_tied", "row_parameter_shared"):
        if current[key] != saved[key]:
            raise ValueError(f"reloaded EOS contract differs: {key}")
    current["adapter_state"] = saved_state_check(model, directory, strict_dtype=False)
    return current


class InstructionLora(PeftTuner):
    @staticmethod
    def prepare_model(args, model):
        import torch
        from transformers import AutoTokenizer
        from swift.pipelines.train.tuner import get_target_modules
        from swift.tuners import LoraConfig, Swift

        if args.tuner_backend != "peft" or args.task_type.upper() != "CAUSAL_LM":
            raise ValueError("General-SFT EOS tuner requires PEFT causal-LM LoRA")
        if args.modules_to_save or args.lora_bias != "none":
            raise ValueError("General-SFT permits LoRA plus EOS rows, without full modules or trainable bias")
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
        token_id = eos_id(tokenizer)
        embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
        tied = embedding.weight is head.weight
        initial = [layer.weight[[token_id]].detach().clone() for layer in (embedding, head)]
        config = LoraConfig(task_type="CAUSAL_LM", r=args.lora_rank, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, target_modules=get_target_modules(args, model),
            bias="none", use_rslora=args.use_rslora, use_dora=args.use_dora,
            init_lora_weights=args.init_weights, lora_dtype=args.lora_dtype,
            lorap_lr_ratio=args.lorap_lr_ratio, target_parameters=args.target_parameters,
            trainable_token_indices=row_spec(token_id, tied), ensure_weight_tying=tied)
        model = Swift.prepare_model(model, config)
        for row, original in zip(deltas(model), initial):
            if not torch.equal(row.detach().to(original.dtype), original):
                raise ValueError("EOS row initialization changed the starting function")
        contract(model, token_id)
        return model

    @staticmethod
    def save_pretrained(model, save_directory, state_dict=None, safe_serialization=True, **kwargs):
        spec = model.peft_config["default"].trainable_token_indices
        token_id, = spec["embed_tokens"] if isinstance(spec, dict) else spec
        info = contract(model, token_id)
        model.save_pretrained(save_directory, state_dict=state_dict, safe_serialization=safe_serialization,
                              selected_adapters=["default"], save_embedding_layers=False, **kwargs)
        info["adapter_state"] = saved_state_check(model, save_directory)
        write_json(Path(save_directory) / CONTRACT, info)

    @staticmethod
    def from_pretrained(model, model_id, **kwargs):
        from peft import PeftModel
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model.model_dir, trust_remote_code=True, local_files_only=True)
        read_contract(model_id, tokenizer)
        model = PeftModel.from_pretrained(model, model_id, **kwargs)
        check_reloaded(model, model_id, tokenizer)
        return model
