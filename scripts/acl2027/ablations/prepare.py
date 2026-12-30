"""Derive a fresh trainable architecture from the same, unmodified Phase 1 weights."""

import argparse
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

LAYERS = list(range(9, 18))
START = {"A02": 9, "A03": 9, "M02": 9, "M03": 9, "L01": 0, "L03": 19}
BUILDER = "model.feature_memory_builder."
DROP_EMBEDDINGS = {
    "M02": {"stroke_count_embed", "radical_stroke_embed", "structure_embed", "shape_projector"},
    "M03": {"pinyin_embed", "shengmu_embed", "yunmu_embed", "tone_embed", "pinyin_projector"},
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def configure(config, variant):
    if (config.get("model_type") != "qwen3_pgca" or config.get("pgca_enabled") or not config.get("use_pgca")
            or config.get("pgca_context_mode") != "hierarchical" or not config.get("pgca_context_enabled")
            or config.get("pgca_layers") != LAYERS or config.get("pgca_context_stage_starts") != [9, 13, 17]):
        raise ValueError("Expected the original aligned 9-layer Full checkpoint with PGCA off")
    start = START[variant]
    config.update(pgca_enabled=True, cc_ablation=variant, pgca_layers=list(range(start, start + 9)),
                  pgca_context_stage_starts=[start, start + 4, start + 8])
    if variant == "A02":
        # The existing context-free constructor uses the default mode and no feature KV caches.
        config.update(pgca_context_enabled=False, pgca_context_num_layers=0,
                      pgca_context_mode="shared", pgca_context_stage_starts=[])
    elif variant in {"A03", "M02", "M03"}:
        config["architectures"] = ["AblationForCausalLM"]
        config["auto_map"].update(AutoModel="modeling_qwen3_ablation.AblationModel",
                                  AutoModelForCausalLM="modeling_qwen3_ablation.AblationForCausalLM")


def target_key(key, variant):
    if key.startswith(BUILDER + "feature_embedding.") and key.split(".")[3] in DROP_EMBEDDINGS.get(variant, ()):
        return None
    if variant == "M03" and ".missing_pinyin_embedding." in key:
        return None
    if variant == "A02" and (key.startswith((BUILDER + "context_encoder.", BUILDER + "context_refiners."))
                             or key == BUILDER + "token_type_ids"):
        return None
    match = re.fullmatch(r"model\.layers\.(\d+)\.pgca_attn\.(.+)", key)
    if match:
        if variant == "A03":
            return None
        index = LAYERS.index(int(match[1]))
        return f"model.layers.{START[variant] + index}.pgca_attn.{match[2]}"
    return key


def prepare(parent, dest, variant):
    parent, dest = parent.resolve(), dest.resolve()
    state = read(parent / "cc_llm_state.json")
    if state.get("stage") != "phase1" or state.get("global_step") != 1572:
        raise ValueError("The controlled Full runs start from Phase 1 step 1572")
    config = read(parent / "config.json")
    configure(config, variant)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        report = read(dest / "architecture.json")
        if report["parent"] != str(parent) or report["variant"] != variant or not (dest / "model.safetensors").is_file():
            raise ValueError(f"Different or incomplete architecture already present at {dest}")
        return report
    with TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp) / "model"
        out.mkdir()
        for file in parent.iterdir():
            if file.suffix in {".py", ".jinja"} or file.name in {
                "tokenizer.json", "tokenizer_config.json", "added_tokens.json", "vocab.json", "merges.txt",
                "special_tokens_map.json", "generation_config.json", "cc_llm_state.json",
            }:
                shutil.copyfile(file, out / file.name)
        if variant in {"A03", "M02", "M03"}:
            runtime = Path(__file__).resolve().parents[3] / "src/modeling_qwen3_ablation.py"
            shutil.copyfile(runtime, out / runtime.name)
        write(out / "config.json", config)
        tensors, removed, moved = {}, [], {}
        with safe_open(parent / "model.safetensors", framework="pt", device="cpu") as source:
            for key in source.keys():
                target = target_key(key, variant)
                if target is None:
                    removed.append(key)
                    continue
                if target in tensors:
                    raise ValueError(f"Duplicate ablation key {target}")
                if target != key:
                    moved[key] = target
                tensors[target] = source.get_tensor(key)
            for i in config["pgca_layers"]:
                if variant == "A03":
                    dim = config["hidden_size"]
                    name = f"model.layers.{i}.pgca_attn.o_proj.weight"
                    tensors[name] = torch.zeros((dim, dim), dtype=source.get_tensor(name).dtype)
                if f"model.layers.{i}.pgca_attn.o_proj.weight" not in tensors:
                    raise ValueError(f"Missing output projection at {i}")
            if variant == "A02" and not any("context_refiners." in k for k in removed):
                raise ValueError("Source has no hierarchical encoder weights")
            save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
        report = dict(variant=variant, parent=str(parent), checkpoint=str(dest), layers=config["pgca_layers"],
                      context=config["pgca_context_enabled"], retained_tensors=len(tensors) - (9 if variant == "A03" else 0),
                      new_zero_projections=9 if variant == "A03" else 0,
                      removed=removed, moved=moved)
        write(out / "architecture.json", report)
        out.rename(dest)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=START)
    parser.add_argument("parent", type=Path)
    parser.add_argument("dest", type=Path)
    result = prepare(**vars(parser.parse_args()))
    print(result["variant"], result["checkpoint"], "retained", result["retained_tensors"],
          "removed", len(result["removed"]), "moved", len(result["moved"]))
