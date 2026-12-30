"""Check the exported model itself, both before training and after the short Phase 2 run."""

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.train.downstream.dev_check import cache_probe, DevPolicy


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


@torch.inference_mode()
def check(path, variant, trained):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, info = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=True, dtype=torch.float32,
        attn_implementation="sdpa", output_loading_info=True,
    )
    require(not info.get("unexpected_keys") and not info.get("mismatched_keys"), str(info)[:500])
    require(not set(info.get("missing_keys", [])) - {"lm_head.weight"}, str(info)[:500])
    model = model.cuda().eval()
    cfg = model.config
    core = model.model
    builder = core.feature_memory_builder
    require(cfg.pgca_enabled and cfg.cc_ablation == variant, "wrong ablation or disabled PGCA")
    require([i for i, layer in enumerate(core.layers) if layer.pgca_attn is not None] == cfg.pgca_layers,
            "PGCA layer indices differ from config")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True)
    prefix = tok.encode("我到银行", add_special_tokens=False)
    tail = tok.encode("办理业务。", add_special_tokens=False)
    ids = torch.tensor([prefix + tail], device="cuda")
    raw, mask = builder.feature_embedding(builder.lookup(ids))
    require(mask.any(), "test contains no active slots")
    seen, peaks = [], {}
    hooks = []

    def observe(i):
        def inspect(module, args, value):
            seen.append(i)
            if variant == "A02":
                require(torch.equal(args[1], raw) and torch.equal(args[2], mask), f"layer {i} bypassed M0")
            peaks[i] = value.abs().max().item()
        return inspect

    if variant == "A02":
        require(not cfg.pgca_context_enabled and not builder.context_encoders and not hasattr(builder, "token_type_ids"),
                "context encoder still present")
    else:
        first = {"L01": 0, "L03": 19}.get(variant, 9)
        require(len(builder.context_encoders) == 3 and cfg.pgca_context_stage_starts == [first, first + 4, first + 8],
                "unexpected context stage assignment")
    if variant in ("M02", "M03"):
        dropped = slice(-1, None) if variant == "M02" else slice(None, -1)
        require(not mask[..., dropped].any() and not raw[:, :, dropped].count_nonzero(), "removed modality is active")
    if variant == "A03":
        for i in cfg.pgca_layers:
            layer = core.layers[i].pgca_attn
            require(list(layer.state_dict()) == ["o_proj.weight"], "mean fusion still has attention parameters")
            if not trained:
                require(not layer.o_proj.weight.count_nonzero(), "mean projection is not zero-initialized")
    for i in cfg.pgca_layers:
        hooks.append(core.layers[i].pgca_attn.register_forward_hook(observe(i)))
    try:
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1, return_aux_logits=False).logits
    finally:
        for hook in hooks:
            hook.remove()
    require(seen == cfg.pgca_layers and torch.isfinite(logits).all(), "incomplete or non-finite forward")
    if trained:
        require(all(x > 0 for x in peaks.values()), "one or more branch outputs stayed zero")
    cache = cache_probe(model, prefix, tail, DevPolicy())
    require(cache["passed"], f"FP32 cache mismatch {cache}")
    if variant == "A02":
        require(all(not x["feature_stages"] for x in cache["cache_lengths"]), "unexpected encoder cache")
    return dict(model=str(path), variant=variant, layers=seen, context_encoders=len(builder.context_encoders),
                parameters=sum(p.numel() for p in model.parameters()), trained=trained, peaks=peaks, cache=cache)


def verify_steps(smoke):
    """Reject an apparently successful short run if the optimizer did not update the intended path."""
    reports = {}
    for stage in ("adaptation", "joint"):
        checkpoint = Path((smoke / stage / "budget_endpoint_model.txt").read_text().strip())
        r = json.loads((checkpoint.parent / "phase2_training_report.json").read_text())
        stats = r["parameters"]
        frozen = stage == "adaptation"
        require(r["complete"] and not r["runtime_contract"]["auxiliary_tasks"], "invalid Phase 2 budget")
        require((stats["trainable_backbone"] == 0) == frozen and stats["trainable_branch"] > 0,
                "unexpected training scope")
        with (checkpoint.parent / "logging.jsonl").open() as stream:
            rows = [json.loads(line) for line in stream]
        for key in ("loss", "grad_norm", "eval_clm_loss", "branch_grad_norm", "backbone_grad_norm"):
            values = [row[key] for row in rows if key in row]
            require(values and all(math.isfinite(x) for x in values), f"missing or nonfinite {key}")
            if key in ("branch_grad_norm", "backbone_grad_norm"):
                require((max(values) == 0) == (frozen and key == "backbone_grad_norm"), f"unexpected {key}")
        reports[stage] = dict(targets=r["supervised_targets"], steps=r["optimizer_steps"], **stats)
    return reports


def smoke_data(raw, dest):
    from datasets import Dataset
    for split, count in (("train", 64), ("val", 8)):
        source = Dataset.from_file(str(min((raw / split).glob("data-*.arrow"))))
        rows = []
        for row in source:
            ids = row["input_ids"][:384]
            labels = row["labels"][:384]
            if len(ids) == 384 and all(x >= 0 for x in labels[1:]):
                rows.append(dict(input_ids=ids, labels=labels))
            if len(rows) == count:
                break
        require(len(rows) == count, "insufficient smoke data")
        Dataset.from_list(rows).save_to_disk(str(dest / split))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant")
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trained", action="store_true")
    parser.add_argument("--smoke-source", type=Path)
    args = parser.parse_args()
    result = check(args.model, args.variant, args.trained)
    if args.trained:
        result["training"] = verify_steps(args.output.parent)
    if args.smoke_source:
        smoke_data(args.smoke_source, args.output.parent / "raw")
    args.output.write_text(json.dumps(result, indent=2))
    print(result)
