"""Run local benchmark protocols with HF or vLLM inference."""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path

from ..common import ROOT
from ..runs import new_run_directory
from ..ppl.evaluate import checkpoint_identity, load_model, write_report
from .protocol import (BENCHMARKS, CLUE_CORE_LABELS, CLUE_CORE_ROWS, CLUE_FULL_PROFILES, benchmark_spec,
                       CLUE_V2_LABELS, CLUE_V2_ROWS, build_bundle, clue_identity,
                       select_benchmarks, table_metrics, validate_full_structure)
from ..generation_config import EVALUATION_SEED, GENERATION_PROTOCOL, GenerationConfigLog
from ..inference import BACKEND_POLICY, resolve_backend as resolve_inference_backend


def validate_component(value):
    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError("MODEL_NAME/RUN_NAME must be single directory components")
    return value


def output_directory(root, benchmark, model_name, run_name=None, clue_profile="legacy", backend="hf"):
    if resolve_inference_backend(None, backend) == "vllm":
        root = Path(root) / "supplementary" / "vllm"
    family, *subset = benchmark_spec(benchmark, clue_profile)["output"].split("/")
    path = Path(root) / family / validate_component(model_name)
    if subset:
        path /= subset[0]
    if run_name:
        path /= validate_component(run_name)
    return path


def load_tasks(bundle, benchmark, clue_profile="legacy"):
    from lm_eval.tasks import TaskManager

    manager = TaskManager(include_defaults=False, include_path=str(bundle))
    spec = benchmark_spec(benchmark, clue_profile)
    loaded = manager.load([spec["task"]])
    leaves = loaded["tasks"]
    if len(leaves) != spec["leaves"]:
        raise ValueError(f"unexpected number of tasks for {benchmark}: {len(leaves)}")
    inventory = {}
    for name, task in leaves.items():
        # SQuAD is a Python task whose upstream constructor ignores most YAML overrides.
        task.set_config("num_fewshot", spec["shots"])
        task.set_fewshot_seed(EVALUATION_SEED)
        docs = task.eval_docs
        if not len(docs):
            raise ValueError(f"empty evaluation split: {name}")
        if benchmark == "clue" and "label" in docs.column_names:
            if any(label < 0 for label in docs["label"]):
                raise ValueError(f"unlabelled CLUE data: {name}; validation is required")
        dataset = getattr(task, "dataset", {})
        revised_clue = benchmark == "clue" and clue_profile != "legacy"
        labels = CLUE_V2_LABELS if clue_profile in CLUE_FULL_PROFILES else CLUE_CORE_LABELS
        counts = CLUE_V2_ROWS if clue_profile in CLUE_FULL_PROFILES else CLUE_CORE_ROWS
        if revised_clue:
            if len(docs) != counts[task.DATASET_NAME]:
                raise ValueError(f"frozen CLUE validation count mismatch: {name}")
            if task.DATASET_NAME in labels:
                actual = getattr(docs.features.get("label"), "names", None)
                if actual != labels[task.DATASET_NAME]:
                    raise ValueError(f"frozen CLUE label semantics/order mismatch: {name}")
        inventory[name] = {"evaluation_documents": len(docs),
                           "num_fewshot": spec["shots"],
                           "dataset_path": task.DATASET_PATH, "dataset_name": task.DATASET_NAME,
                           "dataset_kwargs": task.config.dataset_kwargs,
                           "splits": {split: {"rows": len(data)} for split, data in dataset.items()}}
        if revised_clue:
            inventory[name]["validation_fingerprint"] = docs._fingerprint
            inventory[name]["label_names"] = labels.get(task.DATASET_NAME)
            if clue_profile in CLUE_FULL_PROFILES:
                inventory[name]["structure"] = validate_full_structure(task.DATASET_NAME, docs)
            if clue_profile == "full-v3":
                inventory[name]["generation_kwargs"] = task.config.generation_kwargs
    return manager, loaded, inventory


def resolve_backend(args):
    backend = resolve_inference_backend(args.model, args.backend)
    if getattr(args, "clue_profile", "legacy") in {"core-v2", *CLUE_FULL_PROFILES}:
        if backend == "vllm":
            raise ValueError("revised CLUE profiles require the HF primary backend")
    return backend


def json_ready(value):
    """Keep harness numpy scalars serializable without permitting NaN in reports."""
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(item) for item in value]
    if hasattr(value, "item"):
        return json_ready(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite harness result")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)  # Harness resolved task configs may contain callable descriptions.


def evaluate_one(args, benchmark, backend):
    from lm_eval import evaluator

    profile = getattr(args, "clue_profile", "legacy")
    spec = benchmark_spec(benchmark, profile)
    backend_name = resolve_backend(args)
    output = output_directory(args.output_root, benchmark, args.model_name, args.run_name, profile, backend_name).resolve()
    if output.is_relative_to(args.model.resolve()):
        raise ValueError("evaluation output must not be inside the model directory")
    output = new_run_directory(output)
    print(f"[evaluation][{benchmark}] output={output}", flush=True)
    model_identity = checkpoint_identity(args.model)
    manifest = {"complete": False, "benchmark": benchmark, "protocol": spec,
                "model": model_identity, "backend": backend_name,
                "backend_requested": args.backend, "backend_policy": BACKEND_POLICY,
                "result_role": "primary" if backend_name == "hf" else "supplementary",
                "max_length": args.max_length, "dtype": args.dtype, "device": args.device,
                "batch_size": args.batch_size, "limit": args.limit, "smoke_only": args.limit is not None,
                "seed": EVALUATION_SEED, "generation_protocol": GENERATION_PROTOCOL,
                "seeds": {"evaluator": EVALUATION_SEED, "fewshot": EVALUATION_SEED,
                          "engine": EVALUATION_SEED if backend_name == "vllm" else None,
                          "request": EVALUATION_SEED if backend_name == "vllm" else None},
                "bootstrap_iters": 0 if args.limit else 1000,
                "evaluation_mode": args.mode, "apply_chat_template": args.mode == "instruct",
                "fewshot_as_multiturn": args.mode == "instruct", "add_bos_token": False,
                "tensor_parallel_size": args.tensor_parallel_size,
                "overflow_policy": "error; no prompt/few-shot truncation",
                "HF_ENDPOINT": os.getenv("HF_ENDPOINT", "https://hf-mirror.com")}
    if benchmark == "clue":
        manifest["task_protocol"] = clue_identity(profile)
        if profile == "legacy":
            print("[evaluation][clue] legacy nine-task reproduction (custom CMRC scorer); "
                  "use --clue-profile full-v3 for the revised nine-task protocol", flush=True)
    manifest_path = output / "manifest.json"
    write_report(manifest_path, manifest)
    if benchmark == "clue" and profile != "legacy":
        from .tasks.clue_core.cmrc import check_resources
        try:
            manifest['cmrc_metric_runtime'] = check_resources()
            write_report(manifest_path, manifest)
        except RuntimeError as error:
            manifest["error"] = str(error)
            write_report(manifest_path, manifest)
            raise
    started = time.monotonic()
    bundle = build_bundle(output / "tasks", benchmark, profile)
    manager, loaded, inventory = load_tasks(bundle, benchmark, profile)
    manifest["datasets"] = inventory
    write_report(manifest_path, manifest)
    if backend is None:
        if backend_name == "vllm":
            from .backend import build_vllm_backend
            backend = build_vllm_backend(
                args.model, dtype=args.dtype, batch_size=args.batch_size,
                max_length=args.max_length, tensor_parallel_size=args.tensor_parallel_size)
        else:
            from .backend import StrictHFLM
            from ..ppl.metrics import validate_window

            model, tokenizer, _ = load_model(str(args.model.resolve()), args.dtype, args.device, "sdpa")
            validate_window(model, tokenizer, args.max_length, 1)
            backend = StrictHFLM(pretrained=model, tokenizer=tokenizer, backend="causal",
                                 max_length=args.max_length, batch_size=args.batch_size,
                                 device=args.device, add_bos_token=False, softmax_dtype="float32")
            if backend.world_size != 1:
                raise ValueError("this launcher is single-process; do not use torchrun/accelerate launch")
        backend.checkpoint_identity = model_identity
    if args.mode == "instruct":
        from .chat import install_chat, install_native_chat
        manifest["chat_protocol"] = (install_native_chat(backend, output)
            if getattr(args, "chat_template_source", "training") == "native" else install_chat(backend, args.model, output))
    manifest["actual_model"] = {"backend_class": type(backend).__name__,
                                "tokenizer": type(backend.tokenizer).__name__}
    if backend_name == "hf":
        manifest["actual_model"].update(
            class_name=type(backend.model).__name__, dtype=str(backend.model.dtype),
            pgca_enabled=getattr(backend.model.config, "pgca_enabled", None),
            pgca_context_enabled=getattr(backend.model.config, "pgca_context_enabled", None),
            checkpoint_max_new_tokens_ignored=backend.checkpoint_max_new_tokens)
    else:
        manifest["actual_model"]["engine_seed"] = backend.model_args.get("seed")
    write_report(manifest_path, manifest)
    # Pass already loaded root groups/tasks, retaining harness's own group aggregation.
    task_name = spec["task"]
    root = loaded.get("groups", {}).get(task_name) or loaded["tasks"].get(task_name)
    config_log = GenerationConfigLog(output / "generation_config.jsonl", backend_name)
    try:
        with config_log.harness(backend):
            result = evaluator.simple_evaluate(
                model=backend, tasks=[root], task_manager=manager, num_fewshot=spec["shots"],
                limit=args.limit, log_samples=True, apply_chat_template=args.mode == "instruct", fewshot_as_multiturn=args.mode == "instruct",
                random_seed=EVALUATION_SEED, numpy_random_seed=EVALUATION_SEED,
                torch_random_seed=EVALUATION_SEED, fewshot_random_seed=EVALUATION_SEED,
                bootstrap_iters=0 if args.limit else 1000, cache_requests=False,
            )
    finally:
        manifest["generation_trace"] = config_log.summary()
        write_report(manifest_path, manifest)
    if benchmark == "clue" and profile != "legacy" and not manifest["generation_trace"]["all_calls_observed"]:
        raise RuntimeError("revised CLUE generation configuration was not fully observed; inspect generation_config.jsonl")
    if result is None:
        raise RuntimeError("harness returned no results")
    result = json_ready(result)
    samples = result.pop("samples")
    if benchmark == "clue" and profile in CLUE_FULL_PROFILES:
        expected = {f'{spec["task"]}_{task}' for task in CLUE_V2_ROWS}
        if set(samples) != expected:
            raise ValueError(f'{profile} must retain samples for all nine tasks')
        for task, rows in samples.items():
            count = inventory[task]['evaluation_documents']
            if len(rows) != (min(count, args.limit) if args.limit is not None else count):
                raise ValueError(f'incomplete {profile} sample coverage: {task}')
    samples_dir = output / "samples"
    samples_dir.mkdir()
    for name, rows in samples.items():
        with (samples_dir / f"{validate_component(name)}.jsonl").open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_report(output / "results.json", result)
    write_report(output / "table_metrics.json", table_metrics(benchmark, result["results"], profile))
    if benchmark == "clue" and profile == "core-v2":
        from .tasks.clue_core.utils import diagnostics
        write_report(output / "diagnostics.json", {name: diagnostics(rows, name) for name, rows in samples.items()
                     if name != "clue_core_v2_cmrc2018"})
    elif benchmark == "clue" and profile in CLUE_FULL_PROFILES:
        from .tasks.clue_v2.adapters import diagnostics
        from .tasks.clue_v2.chid import prediction
        prefix = spec['task']
        write_report(output / "diagnostics.json", {name: diagnostics(rows, name.replace(prefix + '_', 'clue_v2_', 1))
                     for name, rows in samples.items() if name not in {f"{prefix}_cmrc2018", f"{prefix}_chid"}})
        with (output / 'chid_predictions.jsonl').open('x', encoding='utf-8') as handle:
            for row in samples[f'{prefix}_chid']:
                record = prediction(row['doc'], row['filtered_resps'])
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    manifest.update(complete=True, elapsed_seconds=time.monotonic() - started)
    write_report(manifest_path, manifest)
    return backend, {"benchmark": benchmark, "output": str(output), "smoke_only": args.limit is not None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="all")
    parser.add_argument("--mode", choices=("base", "instruct"), default="instruct")
    parser.add_argument("--clue-profile", choices=("legacy", "core-v2", *CLUE_FULL_PROFILES), default="legacy")
    parser.add_argument("--chat-template-source", choices=("training", "native"), default="training")
    parser.add_argument("--stage", choices=("inspect", "check", "run"), default="run")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-name")
    parser.add_argument("--run-name")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/evaluation")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--batch-size")
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--backend", choices=("auto", "hf", "vllm"), default="hf")
    parser.add_argument("--tensor-parallel-size", type=int, default=4)
    parser.add_argument("--limit", type=int, help="smoke only: examples per leaf task, NOT a corpus-wide limit")
    args = parser.parse_args(argv)
    benchmarks = select_benchmarks(args.benchmark)
    core = args.clue_profile != "legacy"
    if core and (benchmarks != ["clue"] or args.mode != "instruct"):
        parser.error("revised CLUE profiles are instruct-only; use --benchmark clue --mode instruct")
    if core and args.backend == "vllm":
        parser.error("revised CLUE comparison requires HF until P0-06 backend acceptance")
    args.batch_size = args.batch_size or ("1" if core else "32")
    if core and args.batch_size != "1":
        parser.error("revised CLUE acceptance uses --batch-size 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.max_length < 2:
        parser.error("--max-length must be at least two")
    if args.tensor_parallel_size < 1:
        parser.error("--tensor-parallel-size must be positive")
    if args.stage == "run" and (args.model is None or args.model_name is None):
        parser.error("--model and --model-name are required for run")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("run this launcher directly, not via torchrun/accelerate")
    if args.stage == "run":
        validate_component(args.model_name)
        if args.run_name:
            validate_component(args.run_name)
        checkpoint_identity(args.model)
    backend = None
    summaries = []
    for benchmark in benchmarks:
        if args.stage == "run":
            backend, summary = evaluate_one(args, benchmark, backend)
        else:
            with tempfile.TemporaryDirectory(prefix="ccllm-lmeh-") as temporary:
                bundle = build_bundle(Path(temporary) / "tasks", benchmark, args.clue_profile)
                summary = {"benchmark": benchmark, **benchmark_spec(benchmark, args.clue_profile)}
                if args.stage == "check":
                    _, _, summary["datasets"] = load_tasks(bundle, benchmark, args.clue_profile)
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summaries


if __name__ == "__main__":
    main()
