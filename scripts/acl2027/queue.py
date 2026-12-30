"""Dependency-based launchers. No model downloads, wall-clock scheduling or API requests."""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data import CONTROL_RUNS, ROOT, SETS, WORK, write_json
from .train import CHAR, FULL_CSC, FULL_INS, read

TRAIN_PY = os.getenv("TRAIN_PY", str(ROOT / ".venv/train/bin/python"))
EVAL_PY = os.getenv("EVAL_PY", str(ROOT / ".venv/evaluation/bin/python"))
SCHOOL = os.getenv("CUDA_VISIBLE_DEVICES", "0")
FULL = Path(os.getenv("FULL_INS", FULL_INS))
ADAPTER = Path(os.getenv("FULL_CSC", FULL_CSC))
SECOND = int(os.getenv("SECOND_SEED", "43"))
EVENTS = WORK / "jobs"


def launch(job, command, devices, **opts):
    EVENTS.mkdir(parents=True, exist_ok=True)
    logfile = EVENTS / (job + ".log")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices, PYTHONUNBUFFERED="1", **opts)
    for name in ("MASTER_PORT", "RANK", "LOCAL_RANK", "WORLD_SIZE", "NPROC_PER_NODE"):
        env.pop(name, None)
    status = dict(
        job=job, devices=devices, command=list(map(str, command)), started=time.time(), state="running"
    )
    write_json(EVENTS / (job + ".json"), status)
    print(job, devices, logfile, flush=True)
    with logfile.open("a") as log:
        try:
            proc = subprocess.run(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
            )
            status.update(state="done" if proc.returncode == 0 else "failed", code=proc.returncode)
        except OSError as exc:
            status.update(state="failed", error=str(exc))
    status["elapsed"] = time.time() - status["started"]
    write_json(EVENTS / (job + ".json"), status)
    print(job, status["state"], flush=True)
    return status["state"] == "done"


def evaluate(name, gpus, options, dev=False, **env):
    cmd = [EVAL_PY, "-B", "-m", "scripts.acl2027.evaluate", "--name", name, *options]
    if dev:
        cmd += ["--sets", "dev", "--limit", os.getenv("DEV_LIMIT", "256")]
    else:
        cmd += ["--sets", os.getenv("CSC_DATASETS", SETS)]
    return launch(("dev-" if dev else "eval-") + name, cmd, gpus, **env)


def control(route, seed, gpus, smoke=False):
    name = f"{route}-s{seed}"
    cmd = [TRAIN_PY, "-B", "-m", "scripts.acl2027.train", route, "--seed", str(seed)]
    if smoke:
        cmd += ["--smoke"]
    return launch(("smoke-" if smoke else "train-") + name, cmd, gpus)


def downstream(route, seed, gpus, smoke=False):
    parent = (WORK / "smoke" if smoke else CONTROL_RUNS) / route / f"seed-{seed}" / "complete.json"
    if not parent.exists():
        print("blocked by unfinished post-training", parent)
        return False
    cfg = read(parent)
    name = route if seed == 42 else f"{route}-s{seed}"
    return evaluate(
        ("smoke-" if smoke else "") + name,
        gpus,
        [
            "--model",
            cfg["model"],
            "--adapter",
            cfg["adapter"],
            "--batch",
            os.getenv("CSC_BATCH", "16"),
            "--resources",
            str(parent),
        ],
        dev=smoke,
    )


def baai(command):
    gpus = os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    cards = gpus.split(",")
    if command == "smoke":
        return control("full-0", 42, gpus, True) and downstream("full-0", 42, gpus, True)
    if len(cards) != 8 or len(set(cards)) != 8:
        raise ValueError("BAAI automatic matrix requires eight distinct visible GPUs")
    jobs = []
    if command == "baai":
        wait = int(os.getenv("WAIT_CHAR_HOURS", "0"))
        deadline = time.monotonic() + wait * 3600
        report = Path(os.getenv("CHAR_RUN", CHAR)) / "checkpoint_selection.json"
        while not report.exists() and time.monotonic() < deadline:
            print("waiting for Char CPT v2 endpoint", report, flush=True)
            time.sleep(min(120, max(0, deadline - time.monotonic())))
        if not report.exists():
            raise SystemExit("Char has no completion record. Check A01 before reusing the same GPUs.")
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(control, "char-cpt", 42, ",".join(cards[:4]))
            b = pool.submit(control, "char-align", 42, ",".join(cards[4:]))
            jobs.extend([a.result(), b.result()])
        for r in ("full-0", "full-6b"):
            jobs.append(control(r, 42, gpus))
    if command in ("baai", "baai-eval"):
        for r in ("char-cpt", "char-align", "full-0", "full-6b"):
            jobs.append(downstream(r, 42, gpus))
    if command == "seed2":
        if SECOND == 42:
            raise ValueError("choose another post-training seed")
        for r in ("full-10b", "char-cpt"):
            jobs.append(control(r, SECOND, gpus) and downstream(r, SECOND, gpus))
    return all(jobs)


def school(command):
    if "," in SCHOOL:
        raise ValueError("school queue uses one GPU")
    batch = os.getenv("CSC_BATCH", "8")
    common = ["--model", FULL, "--adapter", ADAPTER, "--batch", batch]
    if command == "bench":
        return evaluate("full-bare", SCHOOL, common, True)
    tasks = []

    def external(name, engine, variable, options=()):
        model = os.getenv(variable)
        path = os.getenv(variable + "_PREDICTIONS")
        if path:
            tasks.append((name, ["--predictions", path, "--resources", os.getenv(variable + "_INFO", name)]))
        elif model and engine:
            tasks.append((name, ["--engine", engine, "--model", model, "--batch", batch, *options]))
        else:
            write_json(
                EVENTS / (name + ".json"),
                dict(state="unavailable", needs=variable + "_PREDICTIONS or " + variable),
            )
            print("unavailable", name)

    if command in ("school", "external"):
        external("plome", "plome", "PLOME")
        external("scope", "scope", "SCOPE")
        external("relm", "relm", "RELM")
        external("cllm-4b", "cllm", "CLLM4")
        external("cllm-1.7b", "cllm", "CLLM17")
        external("csrp", "csrp", "CSRP", ["--tokens", "512"])
        external("realise", "realise", "REALISE")
    if command in ("school", "diagnose"):
        tasks.append(("full-bare", common))
        for mode in ("no_glyph", "no_phonetic", "off", "static"):
            tasks.append((mode, common + ["--intervention", mode]))
    if command in ("school", "fewshot"):
        for mode in ("zero", "five"):
            tasks.append(("full-" + mode, common + ["--prompt", mode]))
        if os.getenv("QWEN_INS"):
            for mode in ("zero", "five"):
                tasks.append(
                    (
                        "qwen-" + mode,
                        [
                            "--engine",
                            "qwen",
                            "--model",
                            os.environ["QWEN_INS"],
                            "--batch",
                            batch,
                            "--prompt",
                            mode,
                        ],
                    )
                )
        else:
            print("unavailable QWEN_INS")
    if command == "layers":
        for mode in ("early", "middle", "late"):
            tasks.append((mode, common + ["--intervention", mode]))
    if command == "c2ec":
        external("c2ec", "c2ec", "C2EC_MODEL")
    results = []
    baseline_ok = True
    for name, opts in tasks:
        if not baseline_ok and "--intervention" in opts:
            print("blocked by failed Full reference", name)
            results.append(False)
            continue
        ok = evaluate(name, SCHOOL, opts)
        if name == "full-bare":
            baseline_ok = ok
        results.append(ok)
    return bool(tasks) and all(results)


if __name__ == "__main__":
    cmd = sys.argv[1]
    ok = baai(cmd) if cmd in ("baai", "baai-eval", "smoke", "seed2") else school(cmd)
    raise SystemExit(0 if ok else 1)
