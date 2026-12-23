"""One benchmark run per directory. Only fully covered, error-free runs can be scored."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.evaluation.common import (
    ROOT,
    iter_jsonl,
    read_journal,
    write_json,
    write_line,
)

from .data import DATA, PROMPT_POLICY, SETS, WORK, align, dataset, examples, messages, prompt_run, score
from .interventions import MODES, intervene


def model_predictor(config, folder):
    if config["engine"] != "swift":
        from .external import predictor

        return predictor(config)
    from scripts.evaluation.inference import (
        TrainingTemplatePredictor,
        training_contract,
    )

    contract = training_contract(config["model"], config["adapter"])
    if contract["template"] != "cc_llm_correction":
        raise ValueError("internal CSC scoring requires the trained correction template")
    return TrainingTemplatePredictor(
        config["model"],
        config["adapter"],
        contract,
        config["batch"],
        config["tokens"],
        generation_log=folder / "generation.jsonl",
    )


def worker(folder):
    from contextlib import nullcontext

    from tqdm import tqdm

    config = json.loads((folder.parent / "protocol.json").read_text())
    items = list(iter_jsonl(folder / "input.jsonl"))
    journal = folder / "answers.jsonl"
    done = {}
    if journal.exists():
        for r in read_journal(journal):
            done[r["id"]] = r
    pending = [x for x in items if x["id"] not in done or done[x["id"]].get("error")]
    if pending:
        predict = model_predictor(config, folder)
        mode = config["intervention"]
        hook = intervene(predict.engine.model, mode) if config["engine"] == "swift" else nullcontext()
        with (
            hook,
            journal.open("a", encoding="utf8") as f,
            tqdm(total=len(items), initial=len(items) - len(pending)) as bar,
        ):
            if config["engine"] == "swift" and config["cascade"]:
                from .interventions import check_cache

                write_json(
                    folder / "cache_check.json",
                    check_cache(predict.engine.model, predict.engine.tokenizer, mode),
                )
            for start in range(0, len(pending), config["batch"]):
                batch = pending[start : start + config["batch"]]
                t = time.monotonic()
                answers = predict(batch)
                elapsed = time.monotonic() - t
                for row, ans in zip(batch, answers, strict=True):
                    answer = ans.pop("text")
                    if not isinstance(answer, str):
                        raise ValueError(f"non-text answer for {row['id']}")
                    result = dict(row, **ans, predict_raw=answer, elapsed_seconds=elapsed / len(batch))
                    done[row["id"]] = result
                    write_line(f, result)
                f.flush()
                bar.update(len(batch))
        if config["engine"] == "swift":
            import torch

            write_json(
                folder / "resources.json",
                dict(
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    model_parameters=sum(p.numel() for p in predict.engine.model.parameters()),
                ),
            )
    final = [done[r["id"]] for r in items]
    with (folder / "completed.tmp").open("w", encoding="utf8") as f:
        from .data import verify

        for row, ref in zip(final, items, strict=True):
            verify(row, ref)
            write_line(f, row)
    (folder / "completed.tmp").replace(folder / "completed.jsonl")


def main(a):
    if a.worker:
        return worker(a.worker)
    if not a.name or Path(a.name).name != a.name or a.name in (".", ".."):
        raise ValueError("provide a single --name")
    if a.batch < 1 or a.tokens < 1 or a.limit < 0:
        raise ValueError("invalid batch, limit or generation budget")
    if a.limit and a.sets != "dev":
        raise ValueError("use --sets dev for a limited run")
    if a.intervention != "full" and (a.engine != "swift" or not a.adapter):
        raise ValueError("interventions require the Full CSC adapter")
    if (a.archive or a.predictions) and (a.intervention != "full" or a.prompt != "bare" or a.sets == "dev"):
        raise ValueError("archived or imported predictions must not be relabeled as a new intervention")
    if a.engine not in ("swift", "qwen", "api") and a.prompt != "bare":
        raise ValueError("external specialists have their own native prompts")
    if a.engine == "api" and (a.batch != 1 or a.prompt == "bare"):
        raise ValueError("explicitly select --prompt zero or five and --batch 1")
    refs = list(dataset(a.sets))[: a.limit or None]
    demos = examples() if a.prompt == "five" else []
    for row in refs:
        row["task"] = "csc"
        row["messages"] = messages(row["src"], a.prompt, demos)
    target = WORK / ("dev" if a.sets == "dev" else "results") / a.name
    target.mkdir(parents=True, exist_ok=True)
    if (target / "metrics.json").exists():
        prior = json.loads((target / "metrics.json").read_text())["metadata"]
        if prior.get("source") != (a.archive or ("external" if a.predictions else None)):
            raise ValueError("different source already recorded, choose another --name")
    if a.archive or a.predictions:
        if a.archive:
            name = (
                "Qwen3-1.7B-Base-INS-CSC"
                if a.archive == "base"
                else "Qwen3-1.7B-Base-Char-PGCA-Align-CPT-INS-CSC"
            )
            root = ROOT / "output/current/evaluation/csc" / name
            dirs = (
                [root / p / "base-ins-full/v0" for p in ("cscd_ns,extra", "lemon_v2")]
                if a.archive == "base"
                else [root / "all/phase2-60-40/v0"]
            )
            paths = [d / "predictions_character.jsonl" for d in dirs]
            raw = align(refs, [d / "predictions.jsonl" for d in dirs], allow_extra=True)
        else:
            paths = a.predictions
        records = align(refs, paths, allow_extra=True)
        if a.archive and any(r["predict_raw"] != s["predict_raw"] for r, s in zip(records, raw)):
            raise ValueError("archived raw and character views differ")
        metadata = dict(
            name=a.name,
            source=a.archive or "external",
            paths=list(map(str, paths)),
            prompt="bare" if a.archive else "native",
            sets=a.sets,
            resources=a.resources,
        )
    else:
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
        if len(set(devices)) != len(devices) or not all(devices):
            raise ValueError("select distinct GPUs")
        config_path = "FPT/config.json" if a.engine == "scope" else "config.json"
        if a.engine == "api":
            devices = ["cpu"]
        elif not a.model or not (a.model / config_path).is_file():
            raise FileNotFoundError(f"model not ready: {a.model}")
        cascade = (
            a.engine == "swift"
            and json.loads((a.model / "config.json").read_text())["model_type"] == "qwen3_pgca"
        )
        if a.engine == "swift":
            if not a.adapter:
                raise ValueError("CSC adapter required")
            trained = Path(
                json.loads((a.adapter / "adapter_config.json").read_text())["base_model_name_or_path"]
            )
            if trained.resolve() != a.model.resolve() and os.getenv("ALLOW_RELOCATED_MODEL") != "1":
                raise ValueError(
                    f"adapter expects {trained}. For a verified relocated copy set ALLOW_RELOCATED_MODEL=1"
                )
        metadata = dict(
            name=a.name,
            model=str(a.model.resolve()) if a.model else None,
            adapter=str(a.adapter.resolve()) if a.adapter else None,
            engine=a.engine,
            prompt=a.prompt,
            examples=demos,
            intervention=a.intervention,
            batch=a.batch,
            tokens=a.tokens,
            sets=a.sets,
            limit=a.limit,
            world=len(devices),
            cascade=cascade,
            resources=a.resources,
        )
        if a.engine == "api":
            metadata.update(api_model=os.environ["API_MODEL"], api_url=os.environ["API_URL"])
        if a.engine == "c2ec":
            metadata.update(c2ec_config=os.environ["C2EC_CONFIG"])
        if a.engine == "scope":
            metadata.update(cic_passes=2, preserve_unchanged_token_ids=True)
        if a.engine == "relm":
            architectures = json.loads((a.model / "config.json").read_text()).get("architectures") or []
            if "AutoCSCReLM" in architectures and not os.getenv("RELM_STATE"):
                from .relm import SOURCE_LIMIT

                metadata.update(relm_architecture="AutoCSCReLM", source_token_limit=SOURCE_LIMIT)
            else:
                metadata.update(
                    relm_state=os.environ["RELM_STATE"],
                    prompt_length=os.getenv("RELM_PROMPT_LENGTH", "3"),
                    apply_prompt=os.getenv("RELM_APPLY_PROMPT", "false"),
                )
        config = target / "protocol.json"
        if config.exists() and json.loads(config.read_text()) != metadata:
            raise ValueError(f"changed evaluation protocol, choose another --name: {target}")
        if (target / "metrics.json").exists() and (target / "predictions.jsonl").exists():
            records = align(refs, [target / "predictions.jsonl"])
            prior_report = json.loads((target / "metrics.json").read_text())
            if prompt_run(metadata) and prior_report.get("prompt_processing", {}).get("policy") != PROMPT_POLICY:
                score(records, target, prior_report["metadata"])
                print(f"[{a.name}] rescored saved raw answers {target}")
                return
            print(f"[{a.name}] reusing completed run {target}")
            return
        write_json(config, metadata)
        if a.engine == "swift":
            command = [
                sys.executable,
                "-B",
                "-m",
                "scripts.train.downstream.dev_check",
                "--task",
                "csc",
                "--model",
                str(a.model),
                "--output",
                str(target / "dev_check"),
                "--dev",
                str(DATA / "downstream/csc/cscd_dev.jsonl"),
            ]
            command += ["--adapter", str(a.adapter)]
            subprocess.run(
                command,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[0], CC_CSC_INTERVENTION=a.intervention),
                check=True,
            )

        def launch(index):
            folder = target / f"shard-{index}"
            folder.mkdir(exist_ok=True)
            chunk = refs[index :: len(devices)]
            source = folder / "input.jsonl"
            if source.exists() and list(iter_jsonl(source)) != chunk:
                raise ValueError(f"input changed in {folder}")
            if not source.exists():
                with source.with_suffix(".tmp").open("w", encoding="utf8") as handle:
                    for r in chunk:
                        write_line(handle, r)
                source.with_suffix(".tmp").replace(source)
            worker_python = os.getenv(a.engine.upper() + "_PY", sys.executable)
            command = [worker_python, "-B", "-m", "scripts.acl2027.evaluate", "--worker", str(folder)]
            subprocess.run(command, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[index]))
            return folder / "completed.jsonl"

        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            paths = list(pool.map(launch, range(min(len(devices), len(refs)))))
        records = align(refs, paths)
        seconds = time.monotonic() - start
        metadata.update(
            session_seconds=seconds,
            worker_count=len(paths),
            inference_seconds_sum=sum(r["elapsed_seconds"] for r in records),
            generation_tokens=sum(r.get("generation_tokens") or 0 for r in records),
        )
    score(records, target, metadata)
    print(f"[{a.name}] complete {len(records)} rows, {target}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name")
    p.add_argument("--sets", default=SETS)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--prompt", choices=("bare", "zero", "five"), default="bare")
    p.add_argument("--model", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--worker", type=Path)
    p.add_argument("--intervention", choices=MODES, default="full")
    p.add_argument(
        "--engine",
        choices=("swift", "qwen", "csrp", "realise", "api", "cllm", "c2ec", "relm", "scope"),
        default="swift",
    )
    p.add_argument("--resources", default="unspecified")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--archive", choices=("base", "full"))
    group.add_argument("--predictions", nargs="+", type=Path)
    main(p.parse_args())
