"""Shared EOS-row LoRA contract for General-SFT checkpoints."""
from __future__ import annotations

import hashlib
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


def row_digest(value):
    return hashlib.sha256(value.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def contract(model, token_id, *, training=False):
    import torch

    configs = getattr(model, "peft_config", {})
    if set(configs) != {"default"}:
        raise ValueError("General-SFT requires exactly one default LoRA adapter")
    config = configs["default"]
    if config.trainable_token_indices != [token_id] or not config.ensure_weight_tying or config.modules_to_save:
        raise ValueError("General-SFT adapter must train only the shared im_end row alongside LoRA")
    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    if not hasattr(embedding, "token_adapter") or not hasattr(head, "token_adapter"):
        raise ValueError("both input embedding and output head must wrap the shared EOS row")
    base, output = raw_layer(embedding), raw_layer(head)
    if not isinstance(output, torch.nn.Linear) or output.bias is not None or base.weight is not output.weight:
        raise ValueError("General-SFT EOS training requires tied embeddings and a bias-free linear head")
    row = embedding.token_adapter.trainable_tokens_delta["default"]
    if row is not head.token_adapter.trainable_tokens_delta["default"]:
        raise ValueError("input/output EOS parameters are not shared")
    if tuple(row.shape) != (1, base.weight.shape[1]) or not torch.isfinite(row).all():
        raise ValueError("invalid EOS row shape or non-finite values")
    names = [name for name, p in model.named_parameters() if p is row]
    if len(names) != 1 or (training and not row.requires_grad):
        raise ValueError("EOS row must be one trainable shared parameter")
    if training:
        illegal = [name for name, p in model.named_parameters() if p.requires_grad and
                   name not in names and ("lora_" not in name or "auxiliary_heads" in name.split("."))]
        if illegal:
            raise ValueError(f"unexpected General-SFT trainable parameters: {illegal[:5]}")
    return {"schema_version": 1, "eos_token": "<|im_end|>", "eos_id": token_id,
            "row_parameter_names": names, "row_parameters": row.numel(), "row_dtype": str(row.dtype),
            "row_sha256": row_digest(row), "base_weights_tied": True, "row_parameter_shared": True}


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
    if len(rows) != 1:
        raise ValueError("saved adapter must contain exactly one EOS row state")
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
    for key in ("row_parameters", "row_sha256", "base_weights_tied", "row_parameter_shared"):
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
            raise ValueError("General-SFT permits LoRA plus one EOS row, without full modules or trainable bias")
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
        token_id = eos_id(tokenizer)
        embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
        if embedding.weight is not head.weight:
            raise ValueError("General-SFT EOS tuner requires tied input/output weights")
        initial = embedding.weight[[token_id]].detach().clone()
        config = LoraConfig(task_type="CAUSAL_LM", r=args.lora_rank, lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout, target_modules=get_target_modules(args, model),
            bias="none", use_rslora=args.use_rslora, use_dora=args.use_dora,
            init_lora_weights=args.init_weights, lora_dtype=args.lora_dtype,
            lorap_lr_ratio=args.lorap_lr_ratio, target_parameters=args.target_parameters,
            trainable_token_indices=[token_id], ensure_weight_tying=True)
        model = Swift.prepare_model(model, config)
        row = model.get_input_embeddings().token_adapter.trainable_tokens_delta["default"]
        if not torch.equal(row.detach().to(initial.dtype), initial):
            raise ValueError("EOS row initialization changed the starting function")
        contract(model, token_id)
        return model

    @staticmethod
    def save_pretrained(model, save_directory, state_dict=None, safe_serialization=True, **kwargs):
        token_id, = model.peft_config["default"].trainable_token_indices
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
