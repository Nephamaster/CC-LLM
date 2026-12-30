"""Validation-based stage transitions for independently trained structural ablations."""

import json
import math
import os
import time
from decimal import Decimal
from pathlib import Path

from scripts.train.runtime import atomic_write

MIN_DROP = Decimal("0.005")
# Allow time for the last validation pass and save on the two respective machines.
SAVE_MARGIN = {110: 300, 180: 300, 600: 1200}  # limit in minutes, margin in seconds


def stage_minutes():
    value = os.getenv("CC_ABLATION_MINUTES")
    minutes = int(value) if value else 60 * int(os.getenv("CC_ABLATION_HOURS") or 0)
    if minutes and minutes not in SAVE_MARGIN:
        raise ValueError("Expected an ablation limit of 110, 180 or 600 minutes")
    return minutes


def arm_clock(folder):
    """Use one wall-clock budget per formal stage, including restarts."""
    minutes = stage_minutes()
    if not minutes:
        return ""
    limit = minutes * 60
    path = Path(folder) / "stage_clock.json"
    if not path.exists():
        start = int(time.time())
        atomic_write(path, json.dumps(dict(start=start, deadline=start + limit)) + "\n")
    clock = json.loads(path.read_text())
    if clock["deadline"] - clock["start"] != limit or time.time() >= clock["deadline"]:
        raise RuntimeError(f"No remaining time under {path}")
    return str(clock["deadline"])


def timed_step(callback, state, control, *, sft):
    """Reserve time for validation and saving. Agree on one decision on all ranks."""
    deadline = os.getenv("CC_ABLATION_DEADLINE")
    if not deadline or state.global_step >= state.max_steps:
        return
    import torch
    import torch.distributed as dist

    deadline = int(deadline)
    minutes = stage_minutes()
    now = int(time.time())
    if dist.is_initialized():
        stamp = torch.tensor(now, device=callback.trainer.accelerator.device)
        dist.broadcast(stamp, src=0)
        now = int(stamp.item())
    remaining = deadline - now
    elapsed = minutes * 60 - remaining
    if not getattr(callback, "safety_save", False) and (state.global_step >= 100 or elapsed >= 3600):
        callback.safety_save = True
        control.should_save = True
        if sft:
            control.should_evaluate = True
    if remaining <= SAVE_MARGIN[minutes]:
        callback.early_stop = dict(reason="time_limit", step=state.global_step, deadline=deadline,
                                   limit_minutes=minutes, elapsed_seconds=elapsed)
        control.should_save = control.should_evaluate = control.should_training_stop = True
        if state.is_world_process_zero:
            print(f"[ablation] stopping for validation and save at step {state.global_step}, {remaining}s left",
                  flush=True)


def stop_decision(history, step, metrics, expected_tokens):
    """Use successive finite CLM losses on the same validation set, including step zero."""
    def valid(row):
        value = row.get("eval_clm_loss")
        return (value is not None and math.isfinite(float(value))
                and row.get("eval_clm_tokens") == expected_tokens and expected_tokens > 0)

    if step <= 0 or not valid(metrics):
        return None
    previous = next((r for r in reversed(history) if 0 <= r.get("step", -1) < step and valid(r)), None)
    if previous is None:
        return None
    before, current = float(previous["eval_clm_loss"]), float(metrics["eval_clm_loss"])
    drop = Decimal(str(before)) - Decimal(str(current))
    if drop >= MIN_DROP:
        return None
    return dict(previous_step=previous["step"], step=step, previous_loss=before, loss=current,
                drop=float(drop), threshold=float(MIN_DROP), validation_targets=expected_tokens)


def timed_out(decision):
    minutes = decision.get("limit_minutes") or (decision.get("limit_hours") or 0) * 60
    return (decision.get("reason") == "time_limit" and minutes in SAVE_MARGIN
            and decision.get("elapsed_seconds", 0) >= minutes * 60 - SAVE_MARGIN[minutes])


def is_early_endpoint(checkpoint, state):
    decision = state.get("early_stop") or {}
    # A previously stricter threshold can already have stopped a live worker.
    recorded = decision.get("threshold", 0)
    plateau = 0 < recorded <= float(MIN_DROP) and decision.get("drop", math.inf) < recorded
    return (decision.get("step") == state.get("global_step") and (timed_out(decision) or plateau)
            and 0 < state["supervised_targets"] < state["planned_stage_targets"]
            and not state["stage_complete"] and checkpoint.name == f"checkpoint-{decision['step']}")


def publish_early_endpoint(run, root, report):
    step = report["optimizer_steps"]
    checkpoint = (run / f"checkpoint-{step}").resolve()
    saved = json.loads((checkpoint / "cc_llm_state.json").read_text())
    if (not is_early_endpoint(checkpoint, saved) or saved["early_stop"] != report["early_stop"]
            or saved["supervised_targets"] != report["supervised_targets"]
            or not (checkpoint / "model.safetensors").is_file()):
        raise RuntimeError("Ablation early-stop checkpoint missing or inconsistent")
    report.update(status="early_stopped", selected_checkpoint=str(checkpoint))
    atomic_write(run / "phase2_training_report.json", json.dumps(report, indent=2) + "\n")
    atomic_write(root / "early_stop_model.txt", str(checkpoint) + "\n")
    print(f"[ablation] early stop at {checkpoint}, actual targets={saved['supervised_targets']}", flush=True)
