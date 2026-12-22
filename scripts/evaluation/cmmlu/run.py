"""Evaluate the merged INS model on CMMLU with five demonstrations."""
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
from .protocol import build_bundle
from ..generation_config import EVALUATION_SEED


def validate_component(value):
    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError("MODEL_NAME/RUN_NAME must be single directory components")
    return value


def load_tasks(bundle):
    from lm_eval.tasks import TaskManager

    manager = TaskManager(include_defaults=False, include_path=str(bundle))
    loaded = manager.load(["cmmlu"])
    tasks = loaded["tasks"]
    if len(tasks) != 67:
        raise ValueError(f"expected 67 CMMLU subjects, received {len(tasks)}")
    inventory = {}
    for name, task in tasks.items():
        task.set_config("num_fewshot", 5)
        task.set_fewshot_seed(EVALUATION_SEED)
        inventory[name] = len(task.eval_docs)
        if not inventory[name]:
            raise ValueError(f"empty CMMLU subject: {name}")
    return manager, loaded["groups"]["cmmlu"], inventory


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


def run(args):
    from lm_eval import evaluator
    from .backend import StrictHFLM
    from .chat import install_chat
    from ..ppl.metrics import validate_window

    folder = args.output_root / "cmmlu" / validate_component(args.model_name)
    if args.run_name:
        folder /= validate_component(args.run_name)
    if folder.resolve().is_relative_to(args.model.resolve()):
        raise ValueError("evaluation output must be outside the model")
    output = new_run_directory(folder)
    print(f"[cmmlu] output={output}", flush=True)
    started = time.monotonic()
    manager, group, subjects = load_tasks(build_bundle(output / "tasks"))
    manifest = {"complete": False, "model": checkpoint_identity(args.model), "subjects": subjects,
                "limit": args.limit, "smoke_only": args.limit is not None, "num_fewshot": 5,
                "max_length": args.max_length, "batch_size": args.batch_size, "seed": EVALUATION_SEED}
    write_report(output / "manifest.json", manifest)
    model, tokenizer, _ = load_model(str(args.model.resolve()), args.dtype, args.device, "sdpa")
    validate_window(model, tokenizer, args.max_length, 1)
    backend = StrictHFLM(pretrained=model, tokenizer=tokenizer, backend="causal", max_length=args.max_length,
                         batch_size=args.batch_size, device=args.device, add_bos_token=False, softmax_dtype="float32")
    manifest["chat_protocol"] = install_chat(backend, args.model, output)
    # This distribution also runs from ZIP, without a Git checkout.
    evaluator.get_git_commit_hash = lambda: None
    result = json_ready(evaluator.simple_evaluate(
        model=backend, tasks=[group], task_manager=manager, num_fewshot=5, limit=args.limit, log_samples=True,
        apply_chat_template=True, fewshot_as_multiturn=True, random_seed=EVALUATION_SEED,
        numpy_random_seed=EVALUATION_SEED, torch_random_seed=EVALUATION_SEED, fewshot_random_seed=EVALUATION_SEED,
        bootstrap_iters=0 if args.limit else 1000, cache_requests=False,
    ))
    samples = result.pop("samples")
    if set(samples) != set(subjects):
        raise ValueError("incomplete CMMLU subjects")
    for name, records in samples.items():
        expected = min(subjects[name], args.limit) if args.limit else subjects[name]
        if len(records) != expected:
            raise ValueError(f"incomplete coverage for {name}: {len(records)}/{expected}")
    samples_dir = output / "samples"
    samples_dir.mkdir()
    for name, rows in samples.items():
        with (samples_dir / f"{validate_component(name)}.jsonl").open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_report(output / "results.json", result)
    accuracy = result["results"]["cmmlu"]["acc,none"]
    write_report(output / "table_metrics.json", {"score": accuracy, "scale": "0..1", "task": "cmmlu", "metric": "acc"})
    manifest.update(complete=True, elapsed_seconds=time.monotonic() - started)
    write_report(output / "manifest.json", manifest)
    print(f"CMMLU accuracy={accuracy}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("check","run"), default="run")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-name")
    parser.add_argument("--run-name")
    parser.add_argument("--output-root", type=Path, default=ROOT / "output/current/evaluation")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--batch-size", default="1")
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.stage == "check":
        with tempfile.TemporaryDirectory() as tmp:
            _, _, subjects = load_tasks(build_bundle(Path(tmp) / "tasks"))
            print(len(subjects), "subjects,", sum(subjects.values()), "examples")
    else:
        if not args.model or not args.model_name:
            parser.error("set MODEL and MODEL_NAME")
        if args.limit is not None and args.limit <= 0:
            parser.error("limit must be positive")
        run(args)
