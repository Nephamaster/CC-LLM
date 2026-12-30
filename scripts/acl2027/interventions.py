"""Inference-only interventions on the loaded checkpoint, including PEFT-wrapped exports."""

from contextlib import ExitStack, contextmanager

GROUPS = {"off": range(9, 18), "early": range(9, 12), "middle": range(12, 15), "late": range(15, 18)}
MODES = ("full", "no_glyph", "no_phonetic", "static", *GROUPS)


def backbone(model, *, allow_trained_variant=False):
    cores = [m for m in model.modules() if "feature_memory_builder" in m._modules and "layers" in m._modules]
    if len(cores) != 1:
        raise ValueError("expected one PGCA decoder")
    (core,) = cores
    active = [i for i, layer in enumerate(core.layers) if layer.pgca_attn is not None]
    variant = getattr(core.config, "cc_ablation", None)
    if variant is not None:
        if not allow_trained_variant or variant not in {"A02", "A03", "M02", "M03", "L01", "L03"}:
            raise ValueError("Fixed-weight interventions require the original Full model")
        first = {"L01": 0, "L03": 19}.get(variant, 9)
        context = variant != "A02"
        starts = [first, first + 4, first + 8] if context else []
        if (not core.config.pgca_enabled or active != list(range(first, first + 9))
                or core.config.pgca_context_enabled != context
                or list(core.config.pgca_context_stage_starts) != starts
                or len(core.feature_memory_builder.context_encoders) != len(starts)):
            raise ValueError(f"Invalid trained architecture for {variant}")
        return core
    if (
        active != list(range(9, 18))
        or not core.config.pgca_enabled
        or not core.config.pgca_context_enabled
        or core.config.pgca_context_mode != "hierarchical"
        or list(core.config.pgca_context_stage_starts) != [9, 13, 17]
    ):
        raise ValueError("expected enabled 9-layer PGCA cascade with stages 9/13/17")
    return core


@contextmanager
def intervene(model, mode):
    import torch

    if mode not in MODES:
        raise ValueError(mode)
    if mode == "full":
        yield
        return
    core = backbone(model)
    builder = core.feature_memory_builder
    with ExitStack() as stack:

        def zero(_module, _args, output):
            return torch.zeros_like(output)

        if mode in GROUPS:
            for i in GROUPS[mode]:
                stack.callback(core.layers[i].pgca_attn.register_forward_hook(zero).remove)
        elif mode == "static":
            # M0 is shared. Turn off the composite cache as well as the three encoder calls.
            stack.callback(setattr, builder, "context_encoder", builder.context_encoder)
            stack.callback(setattr, core.config, "pgca_context_enabled", True)
            builder.context_encoder = None
            core.config.pgca_context_enabled = False
        else:
            phonetic = mode == "no_phonetic"
            fields = (
                ("pinyin_ids", "pinyin_mask", "shengmu_ids", "yunmu_ids", "tone_ids")
                if phonetic
                else ("stroke_count_ids", "radical_stroke_ids", "structure_ids")
            )

            def mask_inputs(_module, args):
                # The existing embedding masks invalid IDs and zeros their projected vectors.
                (features,) = args
                return ({**features, **{k: torch.zeros_like(features[k]) for k in fields}},)

            stack.callback(builder.feature_embedding.register_forward_pre_hook(mask_inputs).remove)
            if phonetic:
                for encoder in builder.context_encoders:
                    stack.callback(encoder.missing_pinyin_embedding.register_forward_hook(zero).remove)
        yield


class BranchMonitor:
    """Check that initially zero Full-0 output projections learn during real INS updates."""

    def __init__(self, model):
        import torch

        self.core = backbone(model)
        self.projections = {
            k: p for k, p in model.named_parameters() if ".pgca_attn.o_proj.lora_B." in k and p.requires_grad
        }
        if len(self.projections) != 9:
            raise RuntimeError("Full-0 requires trainable output LoRA at all nine injection layers")
        self.initial = {k: p.detach().clone() for k, p in self.projections.items()}
        self.peaks = torch.zeros(9, device=next(iter(self.projections.values())).device)
        self.handles = []
        for i in range(9, 18):

            def observe(module, inputs, result, index=i - 9):
                if module.training:
                    with torch.no_grad():
                        self.peaks[index] = torch.maximum(self.peaks[index], result.detach().abs().amax())

            self.handles.append(self.core.layers[i].pgca_attn.register_forward_hook(observe))

    def finish(self, step, output):
        import torch

        from scripts.evaluation.common import write_json

        for hook in self.handles:
            hook.remove()
        with torch.no_grad():
            delta = {k: (p - self.initial[k]).float().norm().item() for k, p in self.projections.items()}
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(self.peaks, op=torch.distributed.ReduceOp.MAX)
        import math

        passed = all(math.isfinite(x) and x > 0 for x in [*delta.values(), *self.peaks.tolist()])
        if output:
            write_json(
                output,
                dict(
                    step=step,
                    passed=passed,
                    lora_B_delta=delta,
                    residual_abs_max_layers_9_to_17=self.peaks.tolist(),
                ),
            )
        if not passed:
            raise RuntimeError("Full-0 output LoRA or residual stayed inactive, see branch_learning.json")


def check_cache(model, tokenizer, mode):
    """Check actual intervention outputs and cached decoding on a fixed Chinese prefix."""
    import torch

    from scripts.train.downstream.dev_check import DevPolicy, cache_probe

    core = (
        backbone(model, allow_trained_variant=mode == "full")
        if mode != "static"
        else next(m for m in model.modules() if "feature_memory_builder" in m._modules)
    )
    seen = set()
    masked = set()
    with ExitStack() as stack, torch.inference_mode():

        def inspect(index):
            def check(module, args, output):
                seen.add(index)
                if index in GROUPS.get(mode, ()) and output.count_nonzero():
                    raise ValueError(f"PGCA residual not zero at layer {index}")
                if mode in ("no_phonetic", "no_glyph"):
                    view = slice(None, -1) if mode == "no_phonetic" else slice(-1, None)
                    if args[2][..., view].any() or args[1][:, :, view].count_nonzero():
                        raise ValueError(f"unmasked {mode} feature at {index}")
                    masked.add(index)

            return check

        layers = set(core.config.pgca_layers)
        for i in sorted(layers):
            stack.callback(core.layers[i].pgca_attn.register_forward_hook(inspect(i)).remove)
        prefix = tokenizer.encode("在银行办", add_special_tokens=False)
        tail = tokenizer.encode("理业务。", add_special_tokens=False)
        report = cache_probe(model, prefix, tail, DevPolicy.from_env())
        if seen != layers or (mode in ("no_phonetic", "no_glyph") and seen != masked):
            raise ValueError("expected all nine PGCA layers")
        if not core.config.pgca_context_enabled and any(r["feature_stages"] for r in report["cache_lengths"]):
            raise ValueError("static memory unexpectedly created feature KV caches")
        return dict(mode=mode, layers=sorted(seen), deployment_cache=report)
