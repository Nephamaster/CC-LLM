"""Exercise the real partner entry points in a separate, small GPU run."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from scripts.evaluation.common import CMMLU_ARCHIVE
from scripts.evaluation.runs import new_run_directory

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / ".venv/train/bin/python"
EVAL = ROOT / ".venv/evaluation/bin/python"


def environment():
    # Do not inherit stage paths, resume pointers or distributed rank from another run.
    allowed = {"PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "LD_LIBRARY_PATH",
               "LIBRARY_PATH", "CPATH", "CUDA_HOME", "CUDA_PATH", "CMMLU_ZIP", "MASTER_PORT",
               "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
               "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "TORCH_EXTENSIONS_DIR", "MAX_JOBS"}
    env = {k: v for k, v in os.environ.items() if k in allowed or
           k.startswith(("HF_", "NCCL_", "PYTORCH_", "TRITON_", "TORCH_NCCL_"))}
    # Smoke executes from a separate working directory with only sampled data.
    if not env.get("CMMLU_ZIP") and CMMLU_ARCHIVE.is_file():
        env["CMMLU_ZIP"] = str(CMMLU_ARCHIVE)
    if env.get("CMMLU_ZIP"):
        env["CMMLU_ZIP"] = str(Path(env["CMMLU_ZIP"]).resolve(strict=True))
    if not os.getenv("BASE_MODEL") or not os.getenv("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Set BASE_MODEL and CUDA_VISIBLE_DEVICES before smoke")
    model = Path(os.environ["BASE_MODEL"]).resolve(strict=True)
    if not (model / "config.json").is_file():
        raise ValueError(f"Missing Base config.json in {model}")
    cards = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(set(cards)) != len(cards) or not all(c.isdecimal() for c in cards):
        raise ValueError("Use distinct GPU indices, e.g. CUDA_VISIBLE_DEVICES=0,1")
    return dict(env, BASE_MODEL=str(model), BASE_MODEL_NAME=os.getenv("BASE_MODEL_NAME") or model.name,
                CUDA_VISIBLE_DEVICES=",".join(cards), SHARDING=os.getenv("SHARDING") or "zero2",
                PYTHON_CMD=str(TRAIN), PYTHON=str(EVAL), PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                TRAIN_BATCH_SIZE="1", EVAL_BATCH_SIZE="1", GRAD_ACCUMULATION="1", DATASET_NUM_PROC="1",
                WARMUP_RATIO="0", LOGGING_STEPS="1", EVAL_STEPS="1", SAVE_STEPS="1", SAVE_TOTAL_LIMIT="2",
                DEV_CHECK_MODE="report", DEV_CHECK_SAMPLES="1", DEV_CHECK_MAX_NEW_TOKENS="32",
                DEV_CHECK_CACHE_STEPS="4", BATCH_SIZE="1", MAX_NEW_TOKENS="32", LIMIT="1")


def check_gpu(expected, sharding):
    import torch
    from importlib.metadata import version
    print(sys.executable, sys.version, "torch", torch.__version__, "cuda", torch.version.cuda)
    print("transformers", version("transformers"), "swift", version("ms-swift"))
    if sharding in ("zero2", "zero3"):
        import deepspeed
        print("deepspeed", deepspeed.__version__)
    if torch.cuda.device_count() != expected:
        raise RuntimeError(f"Expected {expected} GPUs, found {torch.cuda.device_count()}")
    for i in range(expected):
        with torch.cuda.device(i):
            print(i, torch.cuda.get_device_name(), "free/total bytes", torch.cuda.mem_get_info())
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError(f"GPU {i} lacks BF16 support")
            x = torch.ones((64, 64), device=f"cuda:{i}", dtype=torch.bfloat16)
            if (x @ x)[0, 0].item() != 64:
                raise RuntimeError("BF16 matrix test failed")


def verify(work):
    out = work / "output"
    train = out / "models/train"
    selections = sorted(train.rglob("checkpoint_selection.json"))
    if len(selections) != 5:
        raise RuntimeError(f"Expected five training reports, got {len(selections)}")
    training = []
    for path in selections:
        report = json.loads(path.read_text())
        training.append({"report": str(path.relative_to(work)), "steps": report["global_step"],
                         "metric": report["metric"], "best": report["best_metric"]})
        if not report["valid_evaluations"] or report["global_step"] < 1:
            raise RuntimeError(f"Missing update or finite validation: {path}")
    evaluation = out / "current/evaluation"
    coverage = {}
    for task, count in (("ppl", 3), ("cmmlu", 1), ("gaokao", 1), ("csc", 1)):
        files = list((evaluation / task).rglob("table_metrics.json" if task == "cmmlu" else "metrics.json"))
        if len(files) != count:
            raise RuntimeError(f"{task}: expected {count} reports, got {len(files)}")
        for file in files:
            result = json.loads(file.read_text())
            if task == "ppl" and (not result["complete"] or len(result["domains"]) != 6):
                raise RuntimeError(f"Incomplete PPL: {file}")
            if task == "cmmlu":
                if len(list((file.parent / "samples").glob("*.jsonl"))) != 67:
                    raise RuntimeError("Incomplete CMMLU subject coverage")
            elif task in ("csc", "gaokao"):
                expected = (len(list((work / "data/evaluation/csc").glob("*.jsonl"))) if task == "csc"
                            else len(list((work / "data/evaluation/gaokao/Data/Objective_Questions").glob("*.json"))))
                actual = result["sample_count"] if task == "csc" else result["objective"]["rows"]
                if actual != expected:
                    raise RuntimeError(f"{task}: expected {expected} samples, got {actual}")
            coverage.setdefault(task, []).append(str(file.relative_to(work)))
    checks = [*train.glob("*/v*/merged_check/v*/report.json"), *evaluation.glob("csc/**/dev_check/v*/report.json")]
    if len(checks) != 2:
        raise RuntimeError("Expected merged INS and CSC generation checks")
    warnings = [str(p.relative_to(work)) for p in checks if not json.loads(p.read_text())["passed"]]
    return training, coverage, warnings


def main():
    work = new_run_directory(ROOT / "output/smoke")
    (work / "logs").mkdir()
    summary = work / "summary.json"
    print(f"[smoke] {summary}", flush=True)
    report = {"smoke_only": True, "status": "running", "steps": [], "quality_warnings": []}

    def save():
        temp = summary.with_suffix(".tmp")
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        temp.replace(summary)

    def step(name, command, **options):
        log = work / "logs" / (name + ".log")
        row = {"name": name, "log": str(log.relative_to(work)), "status": "running"}
        report["steps"].append(row)
        save()
        print(f"[smoke] {name} → {log}", flush=True)
        start = time.monotonic()
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=work, env={**env, **options}, stdout=stream,
                                    stderr=subprocess.STDOUT)
        row.update(seconds=round(time.monotonic() - start, 1), exit_code=result.returncode)
        if result.returncode:
            subprocess.run(["tail", "-n", "25", str(log)])
            raise RuntimeError(f"{name} exited {result.returncode}, see {log}")
        row["status"] = "passed"
        save()

    try:
        env = environment()
        report.update({k: env[k] for k in ("BASE_MODEL", "BASE_MODEL_NAME", "CUDA_VISIBLE_DEVICES", "SHARDING")})
        cards = env["CUDA_VISIBLE_DEVICES"].split(",")
        # Copy the small code tree so every hard-coded data/output path stays inside this run.
        for directory in ("src", "scripts"):
            shutil.copytree(ROOT / directory, work / directory, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copyfile(ROOT / "run.sh", work / "run.sh")
        step("hardware", ["nvidia-smi"])
        for python in (TRAIN, EVAL):
            if not python.is_file():
                raise FileNotFoundError(f"Missing {python}. Run bash run.sh env first.")
        for name, python, sharding in (("train", TRAIN, env["SHARDING"]), ("evaluation", EVAL, "none")):
            step(name + "_gpu", [python, "-B", "-m", "scripts.smoke.run", "gpu", str(len(cards)), sharding])
        step("sample", [TRAIN, "-B", "-m", "scripts.smoke.sample", ROOT / "data", work / "data", str(len(cards))])
        step("cmmlu_data", ["bash", "scripts/evaluation/cmmlu/run.sh"], STAGE="check")
        run = ["bash", "run.sh"]
        step("build", run + ["build"])
        train = run + ["train"]
        step("phase1", train, STAGES="phase1", MAX_STEPS="1")
        align = work / "output/models/train" / (env["BASE_MODEL_NAME"] + "-Char-PGCA-Align")
        first = Path((align / "next_stage_model.txt").read_text().strip())
        step("resume", train, STAGES="phase1", MAX_STEPS="2", RESUME_FROM_CHECKPOINT=str(first))
        if json.loads((first.parent / "checkpoint-2/trainer_state.json").read_text())["global_step"] != 2:
            raise RuntimeError("Phase1 did not resume to step 2")
        for stage in ("phase2_a", "phase2_b"):
            step(stage, train, STAGES=stage, PHASE2_TOKENS="0")
        for stage in ("instruction", "csc"):
            step(stage, train, STAGES=stage, MAX_STEPS="1")
        for task in ("ppl", "cmmlu", "gaokao", "csc"):
            step("eval_" + task, run + ["eval"], CUDA_VISIBLE_DEVICES=cards[0], BENCHMARKS=task, DEVICE="cuda:0")
        report["training"], report["metrics"], report["quality_warnings"] = verify(work)
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=str(exc), traceback="logs/error.log")
        if report["steps"] and report["steps"][-1]["status"] == "running":
            report["steps"][-1]["status"] = "failed"
        (work / "logs/error.log").write_text(traceback.format_exc())
        raise
    finally:
        save()
        print(f"[smoke] {report['status']} warnings={report['quality_warnings']} {summary}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] == "gpu":
        check_gpu(int(sys.argv[2]), sys.argv[3])
    else:
        main()
