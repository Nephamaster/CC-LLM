"""Independent post-training from the four Phase 1/2 control checkpoints."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from scripts.evaluation.common import ROOT, write_json

from .data import DATA, WORK

TRAIN = Path(os.environ.get("TRAIN_ROOT", ROOT / "outputs/train")).resolve()
NAME = "Qwen3-1.7B-Base"
ALIGN = TRAIN / f"{NAME}-Char-PGCA-Align"
CPT = TRAIN / f"{NAME}-Char-PGCA-Align-CPT/phase2_60_40"
CHAR = TRAIN / f"{NAME}-Char-Align-CPT/v2-20261220-194255"
PARENTS = {
    "char-align": TRAIN / f"{NAME}-Char-Align/v0-20261209-155014/checkpoint-3000",
    "full-0": ALIGN / "v0-20261126-185535/checkpoint-1572",
    "full-6b": CPT / "adaptation/v0-20261211-162718/checkpoint-30867",
    "full-10b": CPT / "joint/v3-20261216-213858/checkpoint-20578",
}
FULL_INS = TRAIN / f"{NAME}-Char-PGCA-Align-CPT-INS/phase2_60_40/v0/merged"
FULL_CSC = TRAIN / f"{NAME}-Char-PGCA-Align-CPT-INS-CSC/phase2_60_40/v0-20261219-135416/checkpoint-11000"


def read(path):
    return json.loads(path.read_text())


def weights(path):
    if not (path / "config.json").is_file():
        raise FileNotFoundError(path / "config.json")
    index = path / "model.safetensors.index.json"
    names = set(read(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not names or any(not (path / n).is_file() or not (path / n).stat().st_size for n in names):
        raise FileNotFoundError(f"missing weights in {path}")
    if not (path / "tokenizer.json").is_file():
        raise FileNotFoundError(path / "tokenizer.json")
    return read(path / "config.json")


def parent(route):
    if route == "char-cpt":
        run = Path(os.getenv("CHAR_RUN", CHAR)).resolve()
        report = read(run / "checkpoint_selection.json")
        step = int(report["global_step"])
        path = run / f"checkpoint-{step}"
        state = read(path / "trainer_state.json")
        # Never pick the old 14,500-step checkpoint or the dev optimum of a shorter run.
        start = Path(report["input_model"])
        resumed_here = start.parent.resolve() == run and start.name.startswith("checkpoint-")
        if (
            step != state["global_step"]
            or step != state["max_steps"]
            or state["epoch"] < 0.9999
            or (not resumed_here and start.name != "checkpoint-3000")
            or read(run / "args.json")["max_steps"] > 0
        ):
            raise ValueError("Char-CPT requires a completed full epoch from Char-Align step 3000")
        source = Path(read(run / "args.json")["cached_dataset"][0]).parent
        cache = Path(os.getenv("CHAR_REPORT", source / "preparation_report.json"))
        if read(cache)["splits"]["train"]["targets"] != 10_000_000_000:
            raise ValueError("Char-CPT does not have the 10B target budget")
    else:
        path = Path(os.getenv(route.upper().replace("-", "_") + "_MODEL", PARENTS[route])).resolve()
        if path.name != PARENTS[route].name:
            raise ValueError(f"{route} expects {PARENTS[route].name}")
    cfg = weights(path)
    if cfg["hidden_size"] != 2048 or cfg["num_hidden_layers"] != 28:
        raise ValueError(f"wrong Qwen3 size at {path}")
    if route.startswith("full"):
        if (
            cfg["model_type"] != "qwen3_pgca"
            or cfg["pgca_layers"] != list(range(9, 18))
            or cfg["pgca_context_stage_starts"] != [9, 13, 17]
            or cfg["pgca_context_mode"] != "hierarchical"
        ):
            raise ValueError(f"unexpected Full architecture at {path}")
        if route != "full-0":
            record = read(path / "cc_llm_state.json")
            if (
                not record["stage_complete"]
                or record["auxiliary_tasks_enabled"]
                or record["cumulative_phase2_targets"]
                != {"full-6b": 6_000_000_000, "full-10b": 10_000_000_000}[route]
            ):
                raise ValueError("unexpected supervision endpoint")
    elif cfg["model_type"] != "qwen3":
        raise ValueError("Char must be a plain Qwen3 model")
    return path


def preflight(compare=False):
    found = {}
    for name in [*PARENTS, "char-cpt"]:
        try:
            found[name] = parent(name)
            print(name, "ready", found[name])
        except (OSError, ValueError, KeyError) as exc:
            print(name, "unavailable", exc)
    if compare:
        import torch
        from safetensors import safe_open

        def tensors(model):
            for path in sorted(model.glob("model*.safetensors")):
                with safe_open(path, framework="pt", device="cpu") as fd:
                    for k in fd.keys():
                        if (
                            k.startswith(("model.layers.", "model.embed_tokens.", "model.norm.", "lm_head."))
                            and ".pgca_attn." not in k
                        ):
                            yield k, path

        if not {"full-0", "full-6b"} <= found.keys():
            raise ValueError("both Full-0 and Full-6B weights are required for --compare")
        left, right = [dict(tensors(found[name])) for name in ("full-0", "full-6b")]
        if not left or left.keys() != right.keys() or "model.embed_tokens.weight" not in left:
            raise ValueError("backbone tensor names differ or embeddings absent")
        for key in left:
            with safe_open(left[key], framework="pt") as a, safe_open(right[key], framework="pt") as b:
                x, y = a.get_tensor(key), b.get_tensor(key)
                if x.dtype != y.dtype or not torch.equal(x, y):
                    raise ValueError(f"frozen parameter changed: {key}")
        write_json(
            WORK / "backbone_comparison.json",
            dict(equal=True, tensors=len(left), checkpoints=[str(found[k]) for k in ("full-0", "full-6b")]),
        )
        print(len(left), "identical stored backbone tensors")


def endpoint(root):
    pointer = root / "next_stage_model.txt"
    if not pointer.exists():
        return None
    ckpt = Path(pointer.read_text().strip()).resolve()
    if not ckpt.is_relative_to(root.resolve()) or not (ckpt / "adapter_model.safetensors").is_file():
        raise ValueError(f"invalid adapter pointer {pointer}")
    info = read(ckpt.parent / "checkpoint_selection.json")
    if info["selection"] != "best" or Path(info["checkpoint"]).resolve() != ckpt:
        raise ValueError(f"no finite dev-selected adapter at {root}")
    if info["global_step"] != read(ckpt / "trainer_state.json")["max_steps"]:
        raise ValueError(f"incomplete training at {root}")
    return ckpt


def resume(root):
    candidates = []
    for p in root.glob("v*/checkpoint-*/trainer_state.json"):
        if all(
            (p.parent / k).is_file() for k in ("optimizer.pt", "scheduler.pt", "adapter_model.safetensors")
        ):
            candidates.append(p.parent)
    return str(max(candidates, key=lambda p: int(p.name.split("-")[-1]))) if candidates else ""


def run(route, seed, tiny):
    model = parent(route)
    folder = WORK / ("smoke" if tiny else "training") / route / f"seed-{seed}"
    ins = folder / "ins"
    csc = folder / "csc"
    cards = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")
    n = len(cards)
    if n not in (1, 2, 4, 8) or len(set(cards)) != n:
        raise ValueError("select 1, 2, 4 or 8 distinct GPUs")
    config = dict(parent=str(model), route=route, seed=seed, world=n, smoke=tiny)
    if (folder / "run.json").exists() and read(folder / "run.json") != config:
        raise ValueError(f"changed run configuration in {folder}")
    write_json(folder / "run.json", config)
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in {
            "HOME",
            "PATH",
            "USER",
            "LANG",
            "LD_LIBRARY_PATH",
            "CUDA_HOME",
            "HF_HOME",
            "HF_ENDPOINT",
            "CUDA_VISIBLE_DEVICES",
            "PYTORCH_CUDA_ALLOC_CONF",
            "PYTORCH_ALLOC_CONF",
            "TMPDIR",
            "MASTER_PORT",
            "NCCL_IB_DISABLE",
            "NCCL_P2P_DISABLE",
            "OMP_NUM_THREADS",
        }
    }
    env.update(
        PYTHON_CMD=sys.executable,
        NPROC_PER_NODE=str(n),
        MODEL_NAME=route,
        MODEL=str(model),
        SEED=str(seed),
        DATA_SEED=str(seed),
        DATASET_NUM_PROC="1",
        EVAL_BATCH_SIZE="1",
        INS_OUT=str(ins),
        TRAIN_BATCH_SIZE="2" if n == 4 else "1",
        GRAD_ACCUMULATION=str(128 // n // (2 if n == 4 else 1)),
        ENABLE_AUXILIARY_TASKS="false",
        CC_VERIFY_FULL_ZERO=str(int(route == "full-0")),
        PGCA_ENABLED="true" if route.startswith("full") else "false",
        PYTHONUNBUFFERED="1",
        DEV_CHECK_MODE=os.getenv("INS_QUALITY", "required"),
    )
    if tiny:
        env.update(
            DEV_CHECK_MODE="report",
            MAX_STEPS="10",
            SAVE_STEPS="10",
            EVAL_STEPS="10",
            LOGGING_STEPS="1",
            TRAIN_BATCH_SIZE="1",
            GRAD_ACCUMULATION="1",
            DATASET_NUM_PROC="1",
        )

    def files(stage, train, dev):
        for name, path in (("TRAIN", train), ("DEV", dev)):
            if tiny:
                from itertools import islice

                dst = folder / (stage + "-" + name + ".jsonl")
                with path.open() as src, dst.open("w") as out:
                    out.writelines(islice(src, 128 if name == "TRAIN" else 24))
                path = dst
            env[name] = str(path)

    def launch(command):
        print(route, seed, command, flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)

    files("ins", DATA / "instruction/train.jsonl", DATA / "instruction/dev.jsonl")
    if not endpoint(ins / "adapters"):
        env["RESUME_FROM_CHECKPOINT"] = resume(ins / "adapters")
        launch(["bash", "scripts/train/instruction/run.sh"])
    selected = endpoint(ins / "adapters")
    if route == "full-0" and not read(selected.parent / "branch_learning.json")["passed"]:
        raise ValueError("Full-0 branch update verification failed")
    if not (ins / "next_stage_model.txt").is_file():
        source = Path(read(selected.parent / "sft_report.json")["dev_file"])
        launch(
            [
                sys.executable,
                "-B",
                "-m",
                "scripts.train.instruction.finish",
                "--model",
                str(model),
                "--adapter-root",
                str(ins / "adapters"),
                "--dev",
                str(source),
                "--output",
                str(ins),
            ]
        )
    merged = Path((ins / "next_stage_model.txt").read_text().strip()).resolve()
    cfg = weights(merged)
    record = read(merged.parent / "instruction_selection.json")
    acceptance = read(Path(record["merged_check"]))
    if not acceptance["integrity_passed"] or (
        not acceptance["quality_passed"] and env["DEV_CHECK_MODE"] != "report"
    ):
        raise ValueError("merged INS did not meet the selected acceptance policy")
    if (
        not record["complete"]
        or Path(record["selected_adapter"]).resolve() != selected
        or not merged.is_relative_to(ins)
        or (route.startswith("full") and not cfg["pgca_enabled"])
    ):
        raise ValueError("invalid merged model")
    if not endpoint(csc):
        files("csc", DATA / "downstream/csc/csc_mix_dedup.jsonl", DATA / "downstream/csc/cscd_dev.jsonl")
        env.update(
            OUT=str(csc),
            MODEL=str(merged),
            MODEL_NAME=route + "-INS",
            RESUME_FROM_CHECKPOINT=resume(csc),
            CC_VERIFY_FULL_ZERO="0",
        )
        if not tiny:
            env.update(TRAIN_BATCH_SIZE="8", GRAD_ACCUMULATION=str(8 // n))
        launch(["bash", "scripts/train/downstream/csc.sh"])
    adapter = endpoint(csc)
    if Path(read(adapter / "adapter_config.json")["base_model_name_or_path"]).resolve() != merged:
        raise ValueError("CSC adapter belongs to a different INS")
    write_json(
        folder / "complete.json",
        dict(
            **config,
            model=str(merged),
            adapter=str(adapter),
            ins_adapter=str(selected),
            ins_checks=record["checks"],
            ins_quality=record["groups"],
            quality_passed=acceptance["quality_passed"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("route", choices=[*PARENTS, "char-cpt", "check"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.route == "check":
        preflight(args.compare)
    else:
        run(args.route, args.seed, args.smoke)
