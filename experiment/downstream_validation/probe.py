"""Read-only BF16/FP32 and PGCA On/Off probes on the failed downstream Dev cases."""

import argparse
from collections import Counter
from dataclasses import replace
import gc
import inspect
import json
from pathlib import Path
import traceback

from scripts.evaluation.common import ROOT, iter_jsonl, write_json
from scripts.evaluation.runs import new_run_directory
from .token_audit import REPORTS, audit_tokenizer


def distribution_difference(expected, actual, tokenizer):
    import torch

    left, right = expected.float(), actual.float()
    delta = right.double() - left.double()
    positions = []
    for index, (a, b) in enumerate(zip(left.reshape(-1, left.shape[-1]), right.reshape(-1, right.shape[-1]))):
        av, bv = a.topk(2).values, b.topk(2).values
        ai, bi = a.argmax().item(), b.argmax().item()
        positions.append({"position": index, "full_top1": ai, "cached_top1": bi,
                          "full_token": tokenizer.convert_ids_to_tokens(ai),
                          "cached_token": tokenizer.convert_ids_to_tokens(bi),
                          "full_top2_gap": (av[0] - av[1]).item(), "cached_top2_gap": (bv[0] - bv[1]).item(),
                          "full_tied_maxima": int((a == av[0]).sum().item()),
                          "cached_tied_maxima": int((b == bv[0]).sum().item())})
    return {"max_abs_error": delta.abs().max().item(), "rms_error": delta.square().mean().sqrt().item(),
            "mean_logit_offset": delta.mean(-1).tolist(),
            "centered_max_abs_error": (delta - delta.mean(-1, keepdim=True)).abs().max().item(),
            "max_probability_error": (left.softmax(-1) - right.softmax(-1)).abs().max().item(),
            "positions": positions}


def cache_case(model, template, sample, policy):
    import torch
    from scripts.train.downstream.dev_check import cache_probe, encoded_case, forward

    _, prefix, continuation, _, supervised, aligned = encoded_case(template, sample)
    captures = []

    def capture(module, arguments, output):
        captures.append(output.logits.detach().float().cpu())

    hook = model.register_forward_hook(capture)
    try:
        summary = cache_probe(model, prefix, continuation, policy)
    finally:
        hook.remove()
    expected = captures[0].transpose(0, 1)
    actual = torch.stack([value[:, -1] for value in captures[1:]])
    tail = continuation[:policy.cache_steps]
    control = forward(model, prefix + tail, cache=True, keep=len(tail) + 1).logits.detach().float().cpu().transpose(0, 1)
    return {"index": sample["index"], "channel": sample["channel"],
            "prefix_tokens": len(prefix), "im_end_supervised": supervised, "prompt_aligned": aligned,
            "next_reference_ids": [continuation[i] if i < len(continuation) else None for i in range(len(tail) + 1)],
            "original_gate": summary, "full_vs_incremental": distribution_difference(expected, actual, template.tokenizer),
            "full_cache_off_vs_on": distribution_difference(expected, control, template.tokenizer)}


def rare_cases(model, template, rows, token_audit):
    from scripts.train.downstream.dev_check import encoded_case, forward

    result = []
    for evidence in token_audit["cases"]:
        if evidence["task"] != "ancient":
            continue
        sample = next(row for row in rows if row["index"] == evidence["index"])
        _, prefix, continuation, _, _, _ = encoded_case(template, sample)
        bad_tokens = [span for failure in evidence["invalid_byte_sequences"] for span in failure["tokens"]]
        characters = [char for char in token_audit["characters"] if char in sample["reference"]]
        characters.sort(key=lambda char: sample["reference"].index(char))
        for char, bad in zip(characters, bad_tokens):
            target_ids = template.tokenizer.encode(char, add_special_tokens=False)
            if len(target_ids) != 1 or continuation.count(target_ids[0]) != 1:
                result.append({"index": sample["index"], "character": char, "error": "target is not uniquely aligned"})
                continue
            target = target_ids[0]
            contexts = {"reference_prefix": prefix + continuation[:continuation.index(target)],
                        "saved_generation_prefix": prefix + sample["token_ids"][:bad["index"]]}
            for kind, ids in contexts.items():
                logits = forward(model, ids).logits[0, -1].float()
                probabilities = logits.softmax(-1)
                top = logits.topk(10).indices.tolist()
                scores = [{"id": index, "token": template.tokenizer.convert_ids_to_tokens(index),
                           "probability": probabilities[index].item(),
                           "rank": int((logits > logits[index]).sum().item()) + 1}
                          for index in dict.fromkeys([target, bad["id"], *top])]
                result.append({"index": sample["index"], "character": char, "target_id": target, "use_cache": False,
                               "saved_invalid_id": bad["id"], "context": kind, "scores": scores})
    return result


def run_task(task, output, token_audit, device):
    import torch
    from peft import PeftModel
    from swift.model import get_model_processor
    from swift.utils import import_external_file
    from scripts.evaluation.inference import training_contract, training_template
    from scripts.train.downstream.dev_metrics import DevPolicy

    source = REPORTS[task]
    previous = json.loads(source.read_text())
    rows = list(iter_jsonl(source.with_name("samples.jsonl")))
    base, adapter = Path(previous["model"]), Path(previous["adapter_path"])
    contract = training_contract(base, adapter)
    for plugin in contract["external_plugins"]:
        import_external_file(plugin)
    policy = replace(DevPolicy(), cache_steps=previous["settings"]["cache_steps"])
    channels = {}
    for row in rows:
        channels.setdefault(row["channel"], row)
    original_tf32 = {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32}
    # FP32 controls must not silently execute reduced-precision TF32 operations.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = {"task": task, "model": str(base), "adapter": str(adapter), "source_report": str(source),
              "complete": False, "diagnostic_only": True, "training_steps": 0, "cases": [], "errors": [],
              "device": device, "torch": torch.__version__, "original_tf32": original_tf32,
              "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
              "tf32_cudnn": torch.backends.cudnn.allow_tf32,
              "generation_replayed": False, "thresholds_changed": False}
    output.mkdir(parents=True, exist_ok=True)
    path = output / "cache_probe.json"
    write_json(path, report)
    for name, dtype in (("bfloat16", torch.bfloat16), ("float32", torch.float32)):
        model = processor = template = None
        try:
            model, processor = get_model_processor(str(base), model_type=contract["model_type"],
                torch_dtype=dtype, device_map={"": device}, attn_impl="sdpa", download_model=False)
            model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False).eval()
            args = json.loads(Path(contract["args_path"]).read_text())
            template = training_template(processor, contract, args.get("max_length") or 2048)
            dtypes = Counter()
            for parameter in model.parameters():
                dtypes[str(parameter.dtype)] += parameter.numel()
            report.setdefault("runtime", {})[name] = {
                "model_source": inspect.getfile(type(model.get_base_model())),
                "embedding_dtype": str(model.get_input_embeddings().weight.dtype),
                "parameter_dtypes": dict(dtypes), "autocast_cuda": torch.is_autocast_enabled(),
                "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "trainable": sum(parameter.requires_grad for parameter in model.parameters())}
            enabled = model.config.pgca_enabled
            context = model.config.pgca_context_enabled
            try:
                with torch.inference_mode():
                    for pgca in (True, False):
                        model.config.pgca_enabled = pgca
                        # The Off control has no feature path or feature KV cache.
                        model.config.pgca_context_enabled = context if pgca else False
                        for sample in channels.values():
                            print(f"[probe] {task} {name} PGCA={pgca} {sample['channel']}", flush=True)
                            case = cache_case(model, template, sample, policy)
                            case.update(dtype=name, pgca=pgca)
                            report["cases"].append(case)
                            write_json(path, report)
                        if task == "ancient":
                            report.setdefault("rare_tokens", []).append({"dtype": name, "pgca": pgca,
                                "cases": rare_cases(model, template, rows, token_audit)})
                            write_json(path, report)
            finally:
                model.config.pgca_enabled, model.config.pgca_context_enabled = enabled, context
        except Exception as error:
            traceback.print_exc()
            report["errors"].append({"dtype": name, "error": str(error)})
            write_json(path, report)
        finally:
            del model, processor, template
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    report["complete"] = not report["errors"]
    write_json(path, report)
    print(f"[probe] complete={report['complete']} report={path}", flush=True)
    return report["complete"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=(*REPORTS, "all"), default="all")
    parser.add_argument("--offline", action="store_true", help="only inspect saved generated IDs and vocabulary")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    tasks = tuple(REPORTS) if args.task == "all" else (args.task,)
    output = new_run_directory(ROOT / "experiment/downstream_validation/runs")
    print(f"[probe] output={output}", flush=True)
    evidence = audit_tokenizer(tasks)
    write_json(output / "tokenizer_audit.json", evidence)
    if not args.offline:
        completed = [run_task(task, output / task, evidence, args.device) for task in tasks]
        if not all(completed):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
