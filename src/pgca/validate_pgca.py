"""Validate a PGCA checkpoint through the standard Transformers AutoClass API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


EXPECTED_AUTO_MAP = {
    "AutoConfig": "configuration_qwen3_pgca.Qwen3PGCAConfig",
    "AutoModel": "modeling_qwen3_pgca.Qwen3PGCAModel",
    "AutoModelForCausalLM": "modeling_qwen3_pgca.Qwen3PGCAForCausalLM",
}
REQUIRED_RUNTIME_FILES = (
    "configuration_qwen3_pgca.py",
    "modeling_qwen3_pgca.py",
    "embedding_config.py",
    "feature_embedding.py",
    "feature_memory.py",
    "context_encoder.py",
    "pgca_auxiliary.py",
    "pgca_attention.py",
    "pgca_config.py",
)


def _check_repository(model_path: Path, config: Any) -> dict:
    missing_files = [path for path in REQUIRED_RUNTIME_FILES if not (model_path / path).is_file()]
    return {
        "model_type": config.model_type,
        "model_type_matches": config.model_type == "qwen3_pgca",
        "architectures": list(config.architectures or []),
        "architecture_matches": list(config.architectures or []) == ["Qwen3PGCAForCausalLM"],
        "auto_map": dict(config.auto_map or {}),
        "auto_map_matches": dict(config.auto_map or {}) == EXPECTED_AUTO_MAP,
        "missing_runtime_files": missing_files,
        "external_feature_index_absent": not (model_path / "features" / "feature_index.pt").exists(),
        "external_embedding_config_absent": not (model_path / "embedding_config.json").exists(),
    }


def _check_config(config: Any) -> dict:
    layers = list(config.pgca_layers or [])
    feature_vocab_sizes = dict(config.pgca_feature_vocab_sizes or {})
    return {
        "use_pgca": bool(config.use_pgca),
        "layers_in_range": all(0 <= layer_idx < config.num_hidden_layers for layer_idx in layers),
        "hidden_size_matches": config.hidden_size == config.pgca_feature_hidden_size,
        "head_shape_matches": config.num_attention_heads == config.pgca_num_attention_heads
        and config.num_key_value_heads == config.pgca_num_key_value_heads
        and config.head_dim == config.pgca_head_dim,
        "feature_slots_match": config.pgca_feature_slots == config.pgca_max_pinyin_per_char + 1,
        "feature_vocab_sizes_present": bool(feature_vocab_sizes),
        "pgca_layers": layers,
    }


def _check_modules(model: Any) -> dict:
    expected_layers = set(model.config.pgca_layers or [])
    actual_layers = {
        index
        for index, layer in enumerate(model.model.layers)
        if getattr(layer, "pgca_attn", None) is not None
    }
    pgca_parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if ".pgca_attn." in name or "feature_memory_builder." in name or "auxiliary_heads." in name
    }
    meta_parameters = [name for name, parameter in pgca_parameters.items() if parameter.is_meta]
    non_finite_parameters = [
        name
        for name, parameter in pgca_parameters.items()
        if not parameter.is_meta and not bool(torch.isfinite(parameter).all().item())
    ]
    gate_parameters = [
        name
        for name in pgca_parameters
        if name.endswith("pgca_attn.gate")
    ]
    context = getattr(model.model.feature_memory_builder, "context_encoder", None)
    encoders = getattr(model.model.feature_memory_builder, "context_encoders", (context,) if context is not None else ())
    hierarchical = getattr(model.config, "pgca_context_mode", "shared") == "hierarchical"
    return {
        "expected_layers": sorted(expected_layers),
        "actual_layers": sorted(actual_layers),
        "layers_match": actual_layers == expected_layers,
        "gate_parameters": gate_parameters,
        "gate_free": not gate_parameters,
        "meta_parameters": meta_parameters,
        "non_finite_parameters": non_finite_parameters,
        "parameters_finite": not meta_parameters and not non_finite_parameters,
        "context_matches": (context is not None) == model.config.pgca_context_enabled,
        "context_mode": getattr(model.config, "pgca_context_mode", "shared"),
        "context_stage_starts": getattr(model.config, "pgca_context_stage_starts", []),
        "context_stages_match": len(encoders) == (3 if hierarchical else 1 if context is not None else 0),
        "context_layers_match": all(len(encoder.layers) == model.config.pgca_context_num_layers for encoder in encoders),
        "context_stage_parameter_counts": {f"C{i + 1}": sum(p.numel() for p in encoder.parameters())
                                           for i, encoder in enumerate(encoders)},
        "auxiliary_heads_match": (model.auxiliary_heads is not None) == model.config.pgca_aux_enabled,
    }


def _check_feature_memory(model: Any, input_ids: torch.Tensor) -> dict:
    builder = getattr(model.model, "feature_memory_builder", None)
    if builder is None:
        return {"available": False}

    with torch.no_grad():
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        memory, mask = builder(input_ids, position_ids=positions)
    memories = memory if isinstance(memory, tuple) else (memory,)
    expected_shape = [
        input_ids.shape[0],
        input_ids.shape[1],
        int(model.config.pgca_feature_slots),
        int(model.config.hidden_size),
    ]
    buffer_prefix = "model.feature_memory_builder."
    persistent_keys = sorted(key for key in model.state_dict() if key.startswith(buffer_prefix))
    expected_buffer_keys = {
        buffer_prefix + key
        for key in (
            "is_hanzi",
            "pinyin_ids",
            "shengmu_ids",
            "yunmu_ids",
            "tone_ids",
            "pinyin_mask",
            "stroke_count_ids",
            "radical_stroke_ids",
            "structure_ids",
            "feature_index_ready",
        )
    }
    return {
        "available": True,
        "memory_shape": list(memories[0].shape),
        "stage_memory_shapes": [list(value.shape) for value in memories],
        "mask_shape": list(mask.shape),
        "expected_memory_shape": expected_shape,
        "memory_shape_matches": all(list(value.shape) == expected_shape for value in memories),
        "mask_shape_matches": list(mask.shape) == expected_shape[:-1],
        "has_any_feature": bool(mask.any().item()),
        "index_rows": int(builder.is_hanzi.shape[0]),
        "index_rows_match": builder.is_hanzi.shape[0] == model.config.vocab_size,
        "persistent_buffer_keys": persistent_keys,
        "persistent_buffers_match": expected_buffer_keys.issubset(persistent_keys),
        "index_ready": bool(builder.feature_index_ready.item()),
    }


def _check_forward(model: Any, inputs: dict[str, torch.Tensor]) -> dict:
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"], return_aux_logits=model.config.pgca_aux_enabled)
    input_ids = inputs["input_ids"]
    expected_shape = [input_ids.shape[0], input_ids.shape[1], model.config.vocab_size]
    return {
        "logits_shape": list(outputs.logits.shape),
        "expected_logits_shape": expected_shape,
        "logits_shape_matches": list(outputs.logits.shape) == expected_shape,
        "loss_is_finite": bool(torch.isfinite(outputs.loss).item()) if outputs.loss is not None else False,
        "auxiliary_logits_finite": (outputs.phonetic_logits is None or bool(torch.isfinite(outputs.phonetic_logits).all()))
        and (outputs.glyph_logits is None or all(bool(torch.isfinite(value).all()) for value in outputs.glyph_logits.values())),
    }


def _compare_cache(model, inputs):
    """Compare the same full sequence and prefill plus incremental decoding."""
    ids = inputs["input_ids"]
    size = ids.shape[1]
    prefix = max(1, size // 2)
    lengths = []
    with torch.no_grad():
        expected = model(**inputs, use_cache=False).logits
        output = model(**{key: value[:, :prefix] for key, value in inputs.items()}, use_cache=True)
        actual = [output.logits]
        for position in range(prefix, size + 1):
            past = output.past_key_values
            caches = getattr(past, "feature_caches", (past.feature_cache,) if hasattr(past, "feature_cache") else ())
            lengths.append({"expected": position, "backbone": past.get_seq_length(),
                            "features": [cache.get_seq_length() for cache in caches]})
            if position < size:
                incremental = {key: value[:, position:position + 1] for key, value in inputs.items()}
                if "attention_mask" in inputs:
                    incremental["attention_mask"] = inputs["attention_mask"][:, :position + 1]
                output = model(**incremental, past_key_values=past, use_cache=True)
                actual.append(output.logits)
    actual = torch.cat(actual, dim=1)
    atol, rtol = (0.1, 0.02) if expected.dtype == torch.bfloat16 else (0.02, 0.005) if expected.dtype == torch.float16 else (1e-4, 1e-4)
    stages = (3 if getattr(model.config, "pgca_context_mode", "shared") == "hierarchical" else 1) if model.config.pgca_context_enabled and model.config.pgca_enabled else 0
    synchronized = all(row["backbone"] == row["expected"] and len(row["features"]) == stages
                       and all(n == row["expected"] for n in row["features"]) for row in lengths)
    return {"passed": synchronized and torch.allclose(actual, expected, atol=atol, rtol=rtol),
            "atol": atol, "rtol": rtol, "max_abs_error": float((actual.float() - expected.float()).abs().max()),
            "top1_agreement": float(actual.argmax(-1).eq(expected.argmax(-1)).float().mean()), "lengths": lengths}


def _check_cache(model, inputs):
    # ALIGN checkpoints disable PGCA; audit its caches explicitly, then restore that setting.
    enabled = model.config.pgca_enabled
    try:
        model.config.pgca_enabled = True
        report = _compare_cache(model, inputs)
        return {**report, "original_pgca_enabled": enabled, "pgca_enabled_for_check": True}
    finally:
        model.config.pgca_enabled = enabled


def validate_pgca_model(model_path: Path, text: str) -> dict:
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        config=config,
        trust_remote_code=True,
        dtype=torch.float32,
    )
    model.eval()

    inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt")
    input_ids = inputs["input_ids"]

    repository_checks = _check_repository(model_path, config)
    config_checks = _check_config(config)
    module_checks = _check_modules(model)
    feature_checks = _check_feature_memory(model, input_ids)
    forward_checks = _check_forward(model, inputs)
    cache_checks = _check_cache(model, inputs)
    repository_passed = (
        repository_checks["model_type_matches"]
        and repository_checks["architecture_matches"]
        and repository_checks["auto_map_matches"]
        and not repository_checks["missing_runtime_files"]
        and repository_checks["external_feature_index_absent"]
        and repository_checks["external_embedding_config_absent"]
    )
    feature_passed = (
        feature_checks.get("available", False)
        and feature_checks["memory_shape_matches"]
        and feature_checks["mask_shape_matches"]
        and feature_checks["has_any_feature"]
        and feature_checks["index_rows_match"]
        and feature_checks["persistent_buffers_match"]
        and feature_checks["index_ready"]
    )
    passed = (
        repository_passed
        and config_checks["use_pgca"]
        and config_checks["layers_in_range"]
        and config_checks["hidden_size_matches"]
        and config_checks["head_shape_matches"]
        and config_checks["feature_slots_match"]
        and config_checks["feature_vocab_sizes_present"]
        and module_checks["layers_match"]
        and module_checks["gate_free"]
        and module_checks["parameters_finite"]
        and module_checks["context_matches"]
        and module_checks["context_layers_match"]
        and module_checks["context_stages_match"]
        and module_checks["auxiliary_heads_match"]
        and feature_passed
        and forward_checks["logits_shape_matches"]
        and forward_checks["loss_is_finite"]
        and forward_checks["auxiliary_logits_finite"]
        and cache_checks["passed"]
    )

    return {
        "model_path": str(model_path),
        "loader": {
            "config_class": type(config).__name__,
            "tokenizer_class": type(tokenizer).__name__,
            "model_class": type(model).__name__,
        },
        "repository": repository_checks,
        "config": config_checks,
        "modules": module_checks,
        "feature_memory": feature_checks,
        "forward": forward_checks,
        "cache": cache_checks,
        "passed": bool(passed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=Path("output/models/build/pgca"))
    parser.add_argument("--text", type=str, default="中国ABC")
    args = parser.parse_args()

    report = validate_pgca_model(args.model_path, args.text)
    report_dir = args.model_path / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "pgca_validation_report.json"
    with report_path.open("wt", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
