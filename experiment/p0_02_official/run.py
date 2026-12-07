"""Run official-reference cells sequentially, archive results even on failure."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile

from experiment.p0_01_generation.worker import read_cases
from experiment.p0_01_generation.records import write_json
from experiment.p0_03_eos.run import source_revision
from scripts.evaluation.runs import new_run_directory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGES = ("prepare", "A", "B")


def tool_signature():
    package = Path(__file__).resolve().parent
    paths = [*package.glob("*.py"), package / "run.sh",
             ROOT / "experiment/p0_01_generation/records.py", ROOT / "experiment/p0_01_generation/worker.py",
             ROOT / "scripts/evaluation/lmeh/backend.py", ROOT / "scripts/evaluation/lmeh/chat.py",
             ROOT / "scripts/evaluation/ppl/evaluate.py", ROOT / "scripts/train/downstream/dev_metrics.py"]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def launch(command, output):
    print(f"[P0-02] log={output / 'worker.log'}", flush=True)
    with (output / "worker.log").open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1, start_new_session=True)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
            if code and not (output / "status.json").exists():
                write_json(output / "status.json", {"state": "failed", "exit_code": code})
            return code
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            except ProcessLookupError:
                pass
            write_json(output / "status.json", {"state": "interrupted"})
            raise


def read_optional(path):
    return read_cases(path) if path.exists() else []


def summarize(run):
    frozen = read_cases(run / "inputs/cases.jsonl")
    expected = [r["id"] for r in frozen if r["kind"] == "generation"]
    expected_labels = [r["id"] for r in frozen if r["kind"] == "label"]
    result = {"cells": [], "generations": {}, "pairs": [], "clue": {}, "all_collected": False,
              "interpretation": "fixed diagnostic subset, not formal benchmark scores or model-quality acceptance"}
    generated = {}
    for stage in STAGES:
        path = run / stage / "status.json"
        status = json.loads(path.read_text()) if path.exists() else {"state": "not_run"}
        result["cells"].append({"stage": stage, **status})
        if stage == "prepare":
            continue
        records = read_optional(run / stage / "generations.jsonl")
        generated[stage] = {r["case_id"]: r for r in records}
        for benchmark in sorted({r["benchmark"] for r in records}):
            rows = [r for r in records if r["benchmark"] == benchmark]
            result["generations"][f"{stage}/{benchmark}"] = {
                "cases": len(rows), "completed": sum(r["completed"] for r in rows),
                "returned_eos": sum(bool(r.get("end_token_positions")) for r in rows),
                "hit_budget": sum(bool(r.get("hit_budget")) for r in rows),
                "repetition": sum(bool(r.get("repetition")) for r in rows),
                "generated_tokens": sum(r.get("generated_length", 0) for r in rows)}
    for key in expected:
        a, b = (generated.get(stage, {}).get(key) for stage in ("A", "B"))
        if a and b and a["completed"] and b["completed"]:
            result["pairs"].append({"case_id": key, "same_input_ids": a["actual_prompt_ids"] == b["actual_prompt_ids"],
                "same_generated_ids": a["generated_ids"] == b["generated_ids"],
                "same_processed_text": a["processed_text"] == b["processed_text"]})
    labels = read_optional(run / "A/labels.jsonl")
    for task in sorted({r["task"] for r in labels}):
        subset = [r for r in labels if r["task"] == task]
        result["clue"][task] = {"cases": len(subset),
            "official_prediction_counts": dict(Counter(r["predicted_label"] for r in subset)),
            "reference_label_counts": dict(Counter(r["choices"][r["target"]] for r in subset)),
            "previous_base_prediction_counts": dict(Counter(r["choices"][r["previous_base"]["choice_index"]] for r in subset)),
            "previous_shared_prediction_counts": dict(Counter(r["choices"][r["previous_shared"]["choice_index"]]
                for r in subset if r["previous_shared"] is not None)),
            "previous_shared_available": sum(r["previous_shared"] is not None for r in subset)}
    result["all_collected"] = (all(c["state"] == "complete" for c in result["cells"]) and
        all(list(generated.get(s, {})) == expected and all(r["completed"] for r in generated[s].values()) for s in ("A", "B")) and
        [r["case_id"] for r in labels] == expected_labels)
    write_json(run / "summary.json", result)
    lines = ["# P0-02 官方模型参考", "", "| 阶段 | 状态 |", "|---|---|"]
    lines += [f"| {c['stage']} | {c['state']} |" for c in result["cells"]]
    lines += ["", "| 组/任务 | 完成/样本 | 返回EOS | 达预算 | 重复 |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {key} | {r['completed']}/{r['cases']} | {r['returned_eos']} | {r['hit_budget']} | {r['repetition']} |"
              for key, r in result["generations"].items()]
    lines += ["", f"配对生成IDs一致：{sum(p['same_generated_ids'] for p in result['pairs'])}/{len(result['pairs'])}。",
              "", "CLUE使用当前候选协议的固定小样本，只看分布；不作为正式CLUE成绩，也不孤立归因PGCA。",
              "完整输出、停止事件、有效配置与标签分布见summary.json和A/B原始记录；语义质量待分析。"]
    (run / "summary.md").write_text("\n".join(lines) + "\n")
    archive = run.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(run, arcname=run.name)
    print(f"[P0-02] download={archive}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local full official Qwen/Qwen3-1.7B directory")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        parser.error("one process/GPU required")
    model = args.model.resolve()
    run = new_run_directory(HERE / "runs")
    (run / "inputs").mkdir()
    shutil.copyfile(HERE / "cases.jsonl", run / "inputs/cases.jsonl")
    write_json(run / "experiment.json", {"task": "P0-02", "expected_repo": "Qwen/Qwen3-1.7B", "model": str(model),
        "source_revision": source_revision(), "python": sys.executable, "gpu": os.getenv("CUDA_VISIBLE_DEVICES"),
        "tool_sha256": tool_signature(), "inputs_sha256": hashlib.sha256((run / "inputs/cases.jsonl").read_bytes()).hexdigest(),
        "seed": 42, "batch_size": 1, "training_steps": 0, "backend": "Harness-HF vs native HF; SDPA/BF16/Cache On",
        "scope": "9 fixed generation questions plus 6 classification tasks x 8 frozen current-protocol CLUE rows"})
    print(f"[P0-02] run={run}", flush=True)
    try:
        for stage in STAGES:
            output = run / stage
            output.mkdir()
            prepared = run / "prepare/status.json"
            if stage != "prepare" and (not prepared.exists() or json.loads(prepared.read_text())["state"] != "complete"):
                write_json(output / "status.json", {"state": "blocked", "reason": "prepare failed"})
                continue
            launch([sys.executable, "-B", "-m", "experiment.p0_02_official.worker", "--run", str(run),
                    "--model", str(model), "--stage", stage, "--device", args.device], output)
    finally:
        result = summarize(run)
    if not result["all_collected"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
