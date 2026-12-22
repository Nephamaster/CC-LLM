"""Token-weighted CLM and stage-specific freezing for ms-swift."""

from __future__ import annotations

import os
import json
import math
import sys
import time
from copy import deepcopy
from functools import wraps
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import Trainer as HFTrainer

from swift.callbacks import TrainerCallback, callbacks_map
from swift.dataset import EncodePreprocessor
from swift.loss import BaseLoss, loss_map
from swift.optimizers import OptimizerCallback, optimizers_map
from swift.template import Template, register_template
from swift.template.register import TEMPLATE_MAPPING

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.train.runtime import atomic_write, publish_checkpoint, report_validation
from scripts.train.cpt.protocol import phase2_plan


def _encoding_preprocessor(preprocess):
    @wraps(preprocess)
    def encode(self, dataset, *, num_proc=1, **kwargs):
        batch_size = int(os.environ.get("ENCODING_BATCH_SIZE", "32"))
        if batch_size < 1:
            raise ValueError("ENCODING_BATCH_SIZE must be positive")
        kwargs["batch_size"] = batch_size
        print(f"[cpt/encode] processes={num_proc or 1}, encoding_batch_size={batch_size}", flush=True)
        return preprocess(self, dataset, num_proc=None if num_proc == 1 else num_proc, **kwargs)

    return encode


# Split expands long documents; limit each map batch before collecting its output.
# Pool(1) still serializes inputs, so encode in the calling process instead.
EncodePreprocessor.__call__ = _encoding_preprocessor(EncodePreprocessor.__call__)


def stage():
    value = os.environ.get("CC_LLM_STAGE", "phase1")
    if value not in {"phase1", "phase2a", "phase2b"}:
        raise ValueError(f"invalid CC_LLM_STAGE: {value}")
    return value


def is_branch_parameter(name):
    return ".pgca_attn." in name or name.startswith(("model.feature_memory_builder.", "auxiliary_heads."))


def expected_trainable(name):
    if name.startswith("auxiliary_heads."):
        return False
    return (not is_branch_parameter(name) if stage() == "phase1"
            else is_branch_parameter(name) if stage() == "phase2a" else True)


class RatioMetric:
    def __init__(self, *, synchronize=True, total=False):
        self.values = None
        self.device = None
        self.synchronize = synchronize
        self.total = total

    def update(self, numerator, denominator):
        values = torch.stack((numerator.detach().double(), torch.as_tensor(denominator, device=numerator.device).double()))
        self.device = values.device
        self.values = values if self.values is None else self.values + values

    def compute(self):
        values = self.values.clone() if self.values is not None else torch.zeros(2, device=self.device, dtype=torch.float64)
        if self.synchronize and dist.is_initialized():
            dist.all_reduce(values)
        if self.total:
            return values[0].item()
        return (values[0] / values[1]).item() if values[1] > 0 else None

    def reset(self):
        self.values = None


def record(trainer, mode, name, numerator, denominator):
    metrics = trainer.custom_metrics[mode]
    if name not in metrics:
        metrics[name] = RatioMetric(synchronize=mode == "train")
    metrics[name].update(numerator, denominator)


def record_count(trainer, mode, name, count):
    metrics = trainer.custom_metrics[mode]
    if name not in metrics:
        metrics[name] = RatioMetric(synchronize=mode == "train", total=True)
    metrics[name].update(count, 1)


class CCLLMTemplate(Template):
    def _encode_truncated(self, inputs):
        encoded = super()._encode_truncated(inputs)
        rows = encoded if isinstance(encoded, list) else [encoded]
        kept = []
        for row in rows:
            labels = row.get("labels")
            if labels is not None:
                labels = list(labels)
                if labels:
                    labels[0] = -100
                if not any(label != -100 for label in labels[1:]):
                    continue
                row["labels"] = labels
            kept.append(row)
        return kept if isinstance(encoded, list) or not kept else kept[0]

    def _data_collator(self, batch, *, padding_to=None):
        padding_dummy = torch.tensor([row.get("is_padding_dummy", False) for row in batch], dtype=torch.bool)
        batch = [{key: value for key, value in row.items() if key != "is_padding_dummy"} for row in batch]
        result = super()._data_collator(batch, padding_to=padding_to)
        labels = result.get("labels")
        if labels is not None:
            labels[:, 0] = -100
            has_targets = labels[:, 1:].ne(-100).any(dim=-1)
            if not (has_targets | padding_dummy.to(labels.device)).all():
                raise ValueError("cached dataset contains zero-target rows; run prepare_data.py first")
        return result

    def compute_sft_loss(self, model, inputs, num_items_in_batch=None, trainer=None):
        inputs = dict(inputs)
        inputs["return_aux_logits"] = False
        inputs["use_cache"] = False
        return model(**inputs)


class CCLLMLoss(BaseLoss):
    def __call__(self, outputs, labels, *, num_items_in_batch=None, loss_scale=None, **kwargs):
        if loss_scale is not None and not torch.all(loss_scale[labels != -100] == 1):
            raise ValueError("CC-LLM pretraining requires uniform loss_scale=all")
        trainer = self.trainer
        model = trainer.accelerator.unwrap_model(trainer.model)
        mode = "train" if model.training else "eval"
        sums = model.multitask_loss_sums(outputs, labels, per_example=mode == "eval")
        if mode == "eval":
            keys = list(sums)
            # Remove Accelerate's repeated tail examples before accumulating token-level metrics.
            per_example = torch.stack([sums[key].detach().double() for key in keys], dim=-1)
            gathered = trainer.accelerator.gather_for_metrics(per_example)
            sums = dict(zip(keys, gathered.sum(0).unbind()))
        denominator = num_items_in_batch if num_items_in_batch is not None else sums["token_count"]
        denominator = torch.as_tensor(denominator, device=outputs.logits.device).clamp_min(1)
        count = sums["token_count"]
        total = sums["clm_sum"]
        record(trainer, mode, "clm_loss", total, count)
        record_count(trainer, mode, "clm_tokens", count)
        if mode == "train" and stage() in {"phase2a", "phase2b"}:
            consumed = torch.stack((count.detach().long(), labels[:, 1:].ne(-100).any(-1).sum().long()))
            pending = getattr(trainer, "cc_llm_pending_clm", None)
            trainer.cc_llm_pending_clm = consumed if pending is None else pending + consumed
        record(trainer, mode, "total_loss", total, count)
        if mode == "eval":
            # Swift.log merges this token-weighted metric into eval_loss before logging/selection.
            record(trainer, mode, "loss", total, count)
        # Swift alone applies world_size; its Trainer supplies the accumulation-window denominator.
        return total / denominator


class CCLLMOptimizer(OptimizerCallback):
    def create_optimizer(self, model=None):
        model = model if model is not None else self.trainer.model
        lr = self.args.learning_rate
        if stage() in {"phase2a", "phase2b"} and (not math.isfinite(lr) or lr <= 0):
            raise ValueError("Phase2 learning rates must be finite and positive")
        decay_names = set(self.trainer.get_decay_parameter_names(model))
        groups = {}
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            decay = self.args.weight_decay if name in decay_names else 0.0
            scope = "branch" if is_branch_parameter(name) else "backbone"
            groups.setdefault((scope, decay), []).append((name, parameter))
        optimizer_cls, kwargs = HFTrainer.get_optimizer_cls_and_kwargs(self.args, model)
        optimizer = optimizer_cls([{"params": [p for _, p in parameters], "parameter_names": [n for n, _ in parameters],
                               "scope": scope, "lr": lr, "weight_decay": decay}
                              for (scope, decay), parameters in groups.items()], **kwargs)
        # DeepSpeed replaces model parameters with flattened partitions. Check
        # original membership while both the names and the tensors are available.
        self.trainer.cc_llm_original_groups = [
            {**group, "params": list(group["params"])} for group in optimizer.param_groups
        ]
        return optimizer


class CCLLMCallback(TrainerCallback):
    def on_init_end(self, args, state, control, model=None, **kwargs):
        # Freeze before optimizer/DDP setup; a zero-weight trainable head could still get weight decay.
        if stage() in {"phase2a", "phase2b"}:
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(expected_trainable(name))
        else:
            for name, parameter in model.named_parameters():
                if "auxiliary_heads" in name.split("."):
                    parameter.requires_grad_(False)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs and "eval_loss" in logs:
            report_validation(args, logs)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        model = self.trainer.accelerator.unwrap_model(model)
        if bool(model.config.pgca_enabled) != (stage() in {"phase2a", "phase2b"}):
            raise ValueError("PGCA_ENABLED disagrees with CC_LLM_STAGE")
        unsupported = (args.use_liger_kernel or self.trainer.template.padding_free
                       or self.trainer.template.sequence_parallel_size != 1
                       or getattr(args, "packing", False))
        if unsupported or not args.average_tokens_across_devices:
            raise ValueError("requires unpacked full logits and average_tokens_across_devices=true")
        size = len(self.trainer.train_dataset)
        if size % (self.trainer.accelerator.num_processes * args.per_device_train_batch_size):
            raise ValueError("prepare cache with the actual world size and batch size to avoid duplicated training targets")
        for name, parameter in model.named_parameters():
            if parameter.requires_grad != expected_trainable(name):
                raise ValueError(f"incorrect trainable state for {name}")
        self.validate_optimizer(args, model)
        if stage() in {"phase2a", "phase2b"}:
            self.begin_phase2(args, state)

    def validate_optimizer(self, args, model):
        named = {id(p): (name, p) for name, p in model.named_parameters() if p.requires_grad}
        seen, groups = set(), []
        original = getattr(self.trainer, "cc_llm_original_groups", None)
        if not original:
            raise ValueError("custom optimizer was not initialized")
        for group in original:
            parameters = group["params"]
            if any(id(p) not in named or id(p) in seen for p in parameters):
                raise ValueError("optimizer contains a frozen, duplicate or unexpected parameter")
            scopes = {"branch" if is_branch_parameter(named[id(p)][0]) else "backbone" for p in parameters}
            if len(scopes) != 1:
                raise ValueError("optimizer mixes backbone and branch parameters")
            scope = next(iter(scopes))
            expected_lr = args.learning_rate
            initial = group.get("initial_lr", group["lr"])
            if not math.isclose(initial, expected_lr, rel_tol=1e-9):
                raise ValueError(f"incorrect optimizer learning rate for {scope}: {initial}")
            seen.update(id(p) for p in parameters)
            groups.append({"scope": scope, "initial_lr": initial, "current_lr": group["lr"],
                           "weight_decay": group["weight_decay"], "parameter_count": sum(getattr(p, "ds_numel", p.numel()) for p in parameters),
                           "names": [named[id(p)][0] for p in parameters]})
        if seen != set(named):
            raise ValueError("optimizer does not cover all trainable parameters")
        self.trainer.cc_llm_optimizer_groups = groups
        self.trainer.cc_llm_parameter_counts = {
            "total": sum(getattr(p, "ds_numel", p.numel()) for p in model.parameters()),
            "trainable": sum(getattr(p, "ds_numel", p.numel()) for p in model.parameters() if p.requires_grad),
            "trainable_backbone": sum(g["parameter_count"] for g in groups if g["scope"] == "backbone"),
            "trainable_branch": sum(g["parameter_count"] for g in groups if g["scope"] == "branch")}
        if self.trainer.state.is_world_process_zero:
            atomic_write(Path(args.output_dir) / "optimizer_groups.json", json.dumps(groups, indent=2) + "\n")

    def begin_phase2(self, args, state):
        path = os.getenv("CC_LLM_PREPARATION_REPORT")
        if not path:
            raise ValueError("Phase2 requires CC_LLM_PREPARATION_REPORT")
        report, contract, split = phase2_plan(path, stage())
        self.phase2_contract, self.phase2_split = contract, split
        self.phase2_started = time.monotonic()
        self.phase2_runtime_contract = {
            "world_size": self.trainer.accelerator.num_processes, "batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps, "seed": args.seed,
            "ignore_data_skip": getattr(args, "ignore_data_skip", False),
            "data_seed": args.data_seed, "learning_rate": args.learning_rate,
            "auxiliary_tasks": False, "sharding": os.getenv("SHARDING", "zero2")}
        self.trainer.cc_llm_consumed_targets = 0
        self.trainer.cc_llm_consumed_samples = 0
        self.trainer.cc_llm_pending_clm = None
        resume = os.getenv("CC_LLM_RESUME_CHECKPOINT")
        parent = Path(resume or os.getenv("CC_LLM_INPUT_MODEL", "")) / "cc_llm_state.json"
        saved = json.loads(parent.read_text()) if parent.is_file() else {}
        self.phase2_parent_model = saved.get("parent_model") if resume else os.getenv("CC_LLM_INPUT_MODEL")
        if resume:
            if self.phase2_runtime_contract["ignore_data_skip"]:
                raise ValueError("Phase2 resume requires ignore_data_skip=false to avoid replaying supervision")
            checkpoint = Path(resume)
            if self.phase2_runtime_contract["sharding"] == "ddp":
                resumable = (checkpoint / "optimizer.pt").is_file() and (checkpoint / "scheduler.pt").is_file()
            else:
                resumable = any(checkpoint.glob("global_step*/*optim_states.pt"))
            if not resumable or not list(checkpoint.glob("rng_state*.pth")):
                raise ValueError("resume needs optimizer shards and RNG state from the same run")
            if (saved.get("stage") != stage() or saved.get("partition_contract") != contract
                    or saved.get("global_step") != state.global_step):
                raise ValueError("resume checkpoint stage/partition/training configuration mismatch")
            if saved.get("runtime_contract") != self.phase2_runtime_contract:
                raise ValueError("resume requires the original training geometry, learning rate and sharding")
            state.compute_steps(args, state.max_steps)
            self.trainer.cc_llm_consumed_targets = saved["supervised_targets"]
            self.trainer.cc_llm_consumed_samples = saved["supervised_samples"]
        elif stage() == "phase2b":
            if (saved.get("stage") != "phase2a" or saved.get("partition_contract") != contract
                    or saved.get("supervised_targets") != split["range"][0]):
                raise ValueError("Phase2-B must start from the actual completed 60% Phase2-A checkpoint")
            if state.global_step != 0:
                raise ValueError("A to B must start a new optimizer/scheduler lifecycle")
        elif saved.get("stage") in {"phase2a", "phase2b"}:
            raise ValueError("Phase2-A starts from Align; resume an A checkpoint with RESUME_FROM_CHECKPOINT")
        if len(self.trainer.train_dataset) != split["rows"]:
            raise ValueError("Phase2 cache row count changed")
        if self.phase2_runtime_contract["world_size"] != report["world_size"] or args.per_device_train_batch_size != report["batch_size"]:
            raise ValueError("Phase2 cache geometry does not match the trainer")

    def on_step_end(self, args, state, control, model=None, **kwargs):
        consumed = getattr(self.trainer, "cc_llm_pending_clm", None)
        if consumed is not None:
            if dist.is_initialized():
                dist.all_reduce(consumed)
            self.trainer.cc_llm_consumed_targets += int(consumed[0].item())
            self.trainer.cc_llm_consumed_samples += int(consumed[1].item())
            self.trainer.cc_llm_pending_clm = None
            if self.trainer.cc_llm_consumed_targets > self.phase2_split["targets"]:
                raise ValueError("Phase2 consumed more targets than its assigned range")
            if self.trainer.cc_llm_consumed_targets == self.phase2_split["targets"]:
                control.should_save = True

    def on_train_end(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        phase2_report = None
        if stage() in {"phase2a", "phase2b"}:
            consumed = self.trainer.cc_llm_consumed_targets
            complete = consumed == self.phase2_split["targets"]
            elapsed = time.monotonic() - self.phase2_started
            device = torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
            report = {**self.phase2_state(), "complete": False, "budget_complete": complete,
                      "status": "awaiting_publication" if complete else "partial", "optimizer_steps": state.global_step,
                      "elapsed_seconds_this_session": elapsed, "device": device,
                      "gpu_hours_this_session": elapsed * self.trainer.accelerator.num_processes / 3600 if device != "cpu" else None,
                      "optimizer_groups": self.trainer.cc_llm_optimizer_groups,
                      "parameters": self.trainer.cc_llm_parameter_counts,
                      "flops_estimate": getattr(state, "total_flos", None) or None,
                      "flops_method": "HF model estimator; frozen paths and PGCA costs are not independently validated",
                      "domain_audit": {key: self.phase2_split.get(key) for key in ("domain_field", "domains", "domain_note")}}
            atomic_write(Path(args.output_dir) / "phase2_training_report.json", json.dumps(report, indent=2) + "\n")
            if not complete:
                raise RuntimeError("Phase2 supervision budget incomplete; checkpoint retained, completion pointer not published")
            phase2_report = report
        selection = publish_checkpoint(args, state, os.environ.get("CC_LLM_OUTPUT_ROOT"), prefer_last=stage() == "phase2a")
        if phase2_report is not None:
            phase2_report.update(complete=True, status="complete", selected_checkpoint=selection["checkpoint"],
                                 budget_endpoint_checkpoint=selection["budget_endpoint_checkpoint"])
            atomic_write(Path(args.output_dir) / "phase2_training_report.json", json.dumps(phase2_report, indent=2) + "\n")

    def phase2_state(self):
        consumed = self.trainer.cc_llm_consumed_targets
        return {"stage": stage(), "parent_model": self.phase2_parent_model,
                "prepared_rows": self.phase2_split["rows"],
                "partition_contract": self.phase2_contract, "runtime_contract": self.phase2_runtime_contract,
                "supervised_targets": consumed, "supervised_samples": self.trainer.cc_llm_consumed_samples,
                "planned_stage_targets": self.phase2_split["targets"],
                "cumulative_phase2_targets": self.phase2_split["range"][0] + consumed,
                "stage_complete": consumed == self.phase2_split["targets"]}

    def on_save(self, args, state, control, model=None, **kwargs):
        if state.is_world_process_zero:
            model = self.trainer.accelerator.unwrap_model(model)
            report = {"stage": stage(), "global_step": state.global_step,
                      "auxiliary_tasks_enabled": False}
            if stage() in {"phase2a", "phase2b"}:
                report.update(self.phase2_state())
            if hasattr(model, "auxiliary_trained_tokens"):
                report.update(auxiliary_trained_tokens=int(model.auxiliary_trained_tokens.item()),
                              feature_schema_version=getattr(model.config, "pgca_feature_schema_version", None))
            path = Path(args.output_dir) / f"checkpoint-{state.global_step}" / "cc_llm_state.json"
            path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


meta = deepcopy(TEMPLATE_MAPPING["qwen3"])
meta.template_type = "cc_llm_multitask"
meta.template_cls = CCLLMTemplate
register_template(meta, exist_ok=True)
loss_map["cc_llm_multitask"] = CCLLMLoss
optimizers_map["cc_llm_multitask"] = CCLLMOptimizer
callbacks_map["cc_llm_multitask"] = CCLLMCallback
