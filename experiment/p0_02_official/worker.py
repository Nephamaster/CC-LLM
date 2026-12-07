"""Official native chat formatting, Harness-HF generation/labels and native HF."""
import argparse
from copy import deepcopy
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import time
import traceback

from experiment.p0_01_generation.records import HFTrace, append_jsonl, complete_record, write_json
from experiment.p0_01_generation.worker import read_cases, runtime

OFFICIAL_SHAPE = {"model_type": "qwen3", "hidden_size": 2048, "num_hidden_layers": 28}


def render(tokenizer, messages):
    kwargs = {"add_generation_prompt": True, "enable_thinking": False}
    prompt = tokenizer.apply_chat_template(deepcopy(messages), tokenize=False, **kwargs)
    ids = tokenizer.apply_chat_template(deepcopy(messages), tokenize=True, return_dict=False, **kwargs)
    if tokenizer.encode(prompt, add_special_tokens=False) != ids:
        raise ValueError("native rendered text and chat-template IDs differ")
    return prompt, ids


def prepare(args):
    from transformers import AutoTokenizer

    config = json.loads((args.model / "config.json").read_text())
    if any(config.get(k) != v for k, v in OFFICIAL_SHAPE.items()) or (args.model / "adapter_config.json").exists():
        raise ValueError("expected the full official Qwen3-1.7B, not Base/Char/PGCA/an adapter")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    eos = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if len(eos) != 1 or config.get("eos_token_id") != eos[0]:
        raise ValueError("official instruct EOS config expected; Base is not the reference model")
    example, _ = render(tokenizer, [{"role": "user", "content": "Hello"}])
    if not example.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"):
        raise ValueError("official native non-thinking template expected; do not substitute the CC-LLM template")
    generation = json.loads((args.model / "generation_config.json").read_text())
    if generation.get("forced_eos_token_id") is not None or generation.get("suppress_tokens"):
        raise ValueError("unexpected forced EOS or token suppression in reference checkpoint")
    context = min(8192, int(config["max_position_embeddings"]))
    prepared = []
    for case in read_cases(args.run / "inputs/cases.jsonl"):
        prompt, ids = render(tokenizer, case["messages"])
        budget = int(case["generation"]["max_gen_toks"]) if case["kind"] == "generation" else max(
            len(tokenizer.encode(c, add_special_tokens=False)) for c in case["choices"])
        if len(ids) + budget > context:
            raise ValueError(f"context overflow; no truncation: {case['id']}")
        prepared.append({**case, "prompt": prompt, "prompt_ids": ids, "budget": budget})
    (args.run / "prepared.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prepared))
    weights = sorted([*args.model.glob("*.safetensors"), *args.model.glob("pytorch_model*.bin")])
    if not weights:
        raise ValueError("official full weights absent")
    identity = {name: hashlib.sha256((args.model / name).read_bytes()).hexdigest() for name in
                ("config.json", "tokenizer_config.json", "tokenizer.json", "generation_config.json", "chat_template.jinja")
                if (args.model / name).is_file()}
    metadata = args.model / ".cache/huggingface/download/config.json.metadata"
    write_json(args.run / "model.json", {"model_path": str(args.model), "expected_repo": "Qwen/Qwen3-1.7B",
        "config": {k: config.get(k) for k in (*OFFICIAL_SHAPE, "vocab_size", "eos_token_id")},
        "native_chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "metadata_sha256": identity, "weights": [{"name": p.name, "bytes": p.stat().st_size,
                                                   "mtime_ns": p.stat().st_mtime_ns} for p in weights],
        "download_commit": metadata.read_text().splitlines()[0] if metadata.exists() else None,
        "identity_limit": "shape/template/config guards and local metadata; full weight hashes not computed",
        "saved_generation_config": generation, "context_limit": context,
        "rendering": {"api": "tokenizer.apply_chat_template", "enable_thinking": False, "add_generation_prompt": True},
        "cc_llm_training_template_loaded": False})


def generate_cases(args, model, tokenizer, cases, backend=None):
    import torch
    from transformers import GenerationConfig, StopStringCriteria, StoppingCriteriaList
    from lm_eval.api.instance import Instance

    saved = json.loads((args.model / "generation_config.json").read_text())
    for case in cases:
        if case["kind"] != "generation":
            continue
        print(f"[P0-02] {args.stage} {case['id']} budget={case['budget']}", flush=True)
        record = {"case_id": case["id"], "benchmark": case["benchmark"], "group": args.stage,
            "prompt": case["prompt"], "expected_prompt_ids": case["prompt_ids"], "budget": case["budget"],
            "requested_stop_strings": case["generation"]["until"], "completed": False,
            "seed": 42, "batch_size": 1, "effective_config_observed": False}
        start = time.monotonic()
        try:
            with HFTrace(model).observe(record, case["prompt_ids"]):
                if backend is not None:
                    options = {**case["generation"], "do_sample": False,
                               "eos_token_id": saved["eos_token_id"]}
                    record["processed_text"] = backend.generate_until([Instance(request_type="generate_until",
                        doc=case["document"], arguments=(case["prompt"], options), idx=0)])[0]
                else:
                    config = GenerationConfig.from_dict(saved)
                    config.update(max_new_tokens=case["budget"], do_sample=False, temperature=0., use_cache=True,
                                  num_beams=1, num_return_sequences=1, return_dict_in_generate=True,
                                  output_scores=False, output_logits=False)
                    stop = case["generation"]["until"]
                    criteria = StoppingCriteriaList([StopStringCriteria(tokenizer, stop)]) if stop else StoppingCriteriaList()
                    ids = torch.tensor([case["prompt_ids"]], dtype=torch.long, device=model.device)
                    model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                   generation_config=config, stopping_criteria=criteria)
                    record["processed_text"] = tokenizer.decode(record["generated_ids"], skip_special_tokens=True)
            complete_record(record, tokenizer)
            effective = record.get("effective_generation_config", {})
            stop_ids = effective.get("eos_token_id")
            expected_stops = saved["eos_token_id"]
            stop_ids = {stop_ids} if isinstance(stop_ids, int) else set(stop_ids or [])
            expected_stops = {expected_stops} if isinstance(expected_stops, int) else set(expected_stops)
            lengths = [s["max_length"] for s in record.get("effective_stopping_criteria", [])
                       if s["class"] == "MaxLengthCriteria"]
            if (effective.get("do_sample") is not False or effective.get("use_cache") is not True
                    or effective.get("num_beams") != 1 or effective.get("num_return_sequences") != 1
                    or stop_ids != expected_stops or lengths != [len(case["prompt_ids"]) + case["budget"]]):
                raise ValueError("observed greedy/cache/EOS/budget protocol differs from the controlled reference")
            record["completed"] = record["effective_config_observed"] and record["prompt_ids_match"]
        except Exception as error:
            traceback.print_exc()
            record["error"] = f"{type(error).__name__}: {error}"
        record["elapsed_seconds"] = time.monotonic() - start
        append_jsonl(args.output / "generations.jsonl", record)
        if not record["completed"]:
            raise ValueError(f"generation failed: {case['id']}")


def collect(args):
    from scripts.evaluation.ppl.evaluate import load_model, runtime_info

    cases = read_cases(args.run / "prepared.jsonl")
    identity = json.loads((args.run / "model.json").read_text())
    for name, digest in identity["metadata_sha256"].items():
        if hashlib.sha256((args.model / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"model metadata changed after prepare: {name}")
    for weight in identity["weights"]:
        stat = (args.model / weight["name"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (weight["bytes"], weight["mtime_ns"]):
            raise ValueError("weights changed between reference cells")
    model, tokenizer, loading = load_model(str(args.model), "bfloat16", args.device, "sdpa")
    model.config.use_cache = model.generation_config.use_cache = True
    write_json(args.output / "loading.json", runtime_info(model, tokenizer, loading))
    backend = None
    if args.stage == "A":
        from scripts.evaluation.lmeh.backend import StrictHFLM
        backend = StrictHFLM(pretrained=model, tokenizer=tokenizer, backend="causal", batch_size=1,
            max_length=json.loads((args.run / "model.json").read_text())["context_limit"],
            device=args.device, add_bos_token=False, softmax_dtype="float32")
        backend.instruct_protocol = {"formatter": "official native template, frozen text/IDs"}
    generate_cases(args, model, tokenizer, cases, backend)
    if backend is not None:
        from lm_eval.api.instance import Instance
        for case in cases:
            if case["kind"] != "label":
                continue
            print(f"[P0-02] CLUE diagnostic {case['id']} candidates={len(case['choices'])}", flush=True)
            pairs = [backend._encode_pair(case["prompt"], c) for c in case["choices"]]
            requests = [Instance(request_type="loglikelihood", doc=case["document"],
                        arguments=(case["prompt"], c), idx=i) for i, c in enumerate(case["choices"])]
            scores = backend.loglikelihood(requests)
            values = [float(value[0]) for value in scores]
            if len(values) != len(case["choices"]) or not all(math.isfinite(v) for v in values):
                raise ValueError("incomplete or non-finite CLUE candidate scores")
            selected = max(range(len(values)), key=values.__getitem__)
            contexts = list(dict.fromkeys(tuple(p) for p, _ in pairs))
            append_jsonl(args.output / "labels.jsonl", {"case_id": case["id"], "task": case["benchmark"],
                "prompt": case["prompt"], "prompt_ids": case["prompt_ids"], "choices": case["choices"],
                "encoded_contexts": contexts,
                "candidate_encodings": [{"context_index": contexts.index(tuple(p)), "continuation_ids": c} for p, c in pairs],
                "scores": values, "greedy_matches": [bool(s[1]) for s in scores],
                "prediction": selected, "predicted_label": case["choices"][selected], "target": case["target"],
                "previous_base": case["previous_base"], "previous_shared": case["previous_shared"],
                "protocol": "current repository raw candidate loglikelihood; diagnostic only, not formal CLUE acceptance"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "A", "B"), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output = args.run / args.stage
    args.output.mkdir(exist_ok=True)
    try:
        from transformers import set_seed
        set_seed(42)
        environment = runtime()
        for package in ("accelerate", "peft"):
            try:
                environment["packages"][package] = version(package)
            except PackageNotFoundError:
                environment["packages"][package] = None
        write_json(args.output / "runtime.json", environment)
        if args.stage == "prepare":
            prepare(args)
        else:
            collect(args)
        write_json(args.output / "status.json", {"state": "complete"})
    except Exception as error:
        traceback.print_exc()
        write_json(args.output / "status.json", {"state": "failed", "error": str(error)})
        raise SystemExit(1)


if __name__ == "__main__":
    main()
