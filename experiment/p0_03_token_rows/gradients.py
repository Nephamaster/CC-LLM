"""Actual Swift backward on one frozen Train example; no optimizer or save."""
import json
from pathlib import Path

from experiment.p0_03_closeout.core import batch_for
from experiment.p0_03_eos.common import template_from
from experiment.p0_03_merge.run import artifact_path
from experiment.p0_03_merge.worker import guard_pgca
from scripts.evaluation.ppl.evaluate import load_model
from scripts.train.downstream.dev_check import forward


def raw_layer(module):
    return module.token_adapter.base_layer if hasattr(module, 'token_adapter') else module


def load_probe_model(spec, variant, device):
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

    adapter = Path(spec['adapter'])
    config = LoraConfig.from_pretrained(adapter)
    if artifact_path(config.base_model_name_or_path) != Path(spec['source_model']).resolve():
        raise ValueError('original adapter declares a different source')
    if config.trainable_token_indices or config.modules_to_save:
        raise ValueError('expected the original LoRA-only adapter, without saved token rows')
    if variant == 'eos_row':
        config.trainable_token_indices = [spec['eos_id']]
        config.ensure_weight_tying = True
    config.inference_mode = False
    model, tokenizer, info = load_model(spec['source_model'], 'bfloat16', device, 'sdpa')
    if not isinstance(model.get_output_embeddings(), torch.nn.Linear) or model.get_output_embeddings().bias is not None:
        raise ValueError('this probe requires the recorded bias-free linear output head')
    model = get_peft_model(model, config)
    guard_pgca(model, Path(spec['published_model']))
    expected = load_peft_weights(str(adapter), device='cpu', local_files_only=True)
    actual = get_peft_model_state_dict(model, save_embedding_layers=False)
    extras = set(actual) - set(expected)
    if set(expected) - set(actual) or any('trainable_tokens_delta' not in key for key in extras):
        raise ValueError('original adapter state keys were not preserved')
    # Old adapters contain no token-row entry. Keep its explicitly initialized
    # original-row value, then load every original LoRA tensor without omission.
    state = {**{key: actual[key] for key in extras}, **expected}
    set_peft_model_state_dict(model, state, adapter_name='default')
    actual = get_peft_model_state_dict(model, save_embedding_layers=False)
    for key, value in expected.items():
        got = actual[key].detach().cpu()
        if got.shape != value.shape or not torch.equal(got.to(value.dtype), value):
            raise ValueError(f'original adapter value differs: {key}')
    trainable_names = json.loads(Path(spec['sft_report']).read_text())['trainable_names']
    parameters = dict(model.named_parameters())
    missing = set(trainable_names) - set(parameters)
    if missing:
        raise ValueError(f'original trainable parameter names absent: {sorted(missing)[:5]}')
    row_names = [name for name in parameters if '.trainable_tokens_delta.' in name]
    if len(row_names) != (1 if variant == 'eos_row' else 0):
        raise ValueError('expected exactly one shared EOS-row parameter in the intervention')
    for name, parameter in parameters.items():
        parameter.requires_grad_(name in trainable_names or name in row_names)
    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    tied = raw_layer(embedding).weight.data_ptr() == raw_layer(head).weight.data_ptr()
    if not tied:
        raise ValueError('runtime base embedding/head weights are not tied as recorded')
    shared_row = None
    if row_names:
        if not hasattr(embedding, 'token_adapter') or not hasattr(head, 'token_adapter'):
            raise ValueError('PEFT did not wrap both tied input/output modules')
        inp = embedding.token_adapter.trainable_tokens_delta['default']
        out = head.token_adapter.trainable_tokens_delta['default']
        shared_row = inp is out
        if not shared_row or tuple(inp.shape) != (1, raw_layer(head).weight.shape[1]):
            raise ValueError('EOS parameter is not shared or has unexpected shape')
        if not torch.equal(inp.detach().to(raw_layer(head).weight.dtype), raw_layer(head).weight[[spec['eos_id']]]):
            raise ValueError('new EOS parameter was not initialized from original values')
    return model, tokenizer, {'loading': info, 'original_adapter_keys_verified': len(expected),
        'new_state_keys': sorted(extras), 'original_trainable_names': trainable_names,
        'row_parameter_names': row_names, 'base_weights_tied': tied, 'row_parameter_shared': shared_row,
        'base_output_head_class': type(raw_layer(head)).__name__, 'base_output_bias': False,
        'trainable_dtypes': sorted({str(p.dtype) for p in model.parameters() if p.requires_grad}),
        'trainable_elements': sum(p.numel() for p in model.parameters() if p.requires_grad)}


def gradient_summary(model):
    import torch
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        kind = 'eos_row' if 'trainable_tokens_delta' in name else 'lora_A' if 'lora_A' in name else 'lora_B'
        group = groups.setdefault(kind, {'parameters': 0, 'grad_present': 0, 'grad_nonzero': 0,
                                        'sum_squares': 0., 'max_abs': 0., 'nonfinite': []})
        group['parameters'] += 1
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach()
        group['grad_present'] += 1
        if not torch.isfinite(grad).all():
            group['nonfinite'].append(name)
            continue
        group['grad_nonzero'] += bool(grad.ne(0).any())
        group['sum_squares'] += float(grad.double().square().sum())
        group['max_abs'] = max(group['max_abs'], float(grad.abs().max()))
    for group in groups.values():
        group['l2_norm'] = group.pop('sum_squares') ** .5
    return groups


def probe(model, template, points, spec, output, device, saved):
    import torch
    from swift.trainers import Seq2SeqTrainer, Seq2SeqTrainingArguments

    if any(saved.get(key) for key in ('loss_type', 'label_smoothing_factor', 'enable_dft_loss',
                                      'enable_channel_loss', 'use_logits_to_keep', 'use_liger_kernel')):
        raise ValueError('original loss settings do not match supported default-loss probe')
    before = {name: value.detach().cpu().clone() for name, value in model.named_parameters() if value.requires_grad}
    ids = [spec['im_start_id'], spec['eos_id'], spec['endoftext_id']]
    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    fixed_before = {kind: raw_layer(layer).weight[ids].detach().cpu().clone()
                    for kind, layer in (('embedding', embedding), ('head', head))}
    model.eval()
    initial = {}
    with torch.inference_mode():
        for point in points:
            value = forward(model, point['input_ids'][:point['eos_position']], cache=False).logits[0, -1]
            initial[point['id']] = value.float().detach().cpu()
    torch.save(initial, output / 'initial_logits.pt')
    model.model_meta, model.model_info = template.model_meta, template.model_info
    args = Seq2SeqTrainingArguments(output_dir=str(output / 'trainer'), use_cpu=device == 'cpu',
        report_to=[], callbacks=[], check_model=False, use_logits_to_keep=False,
        bf16=bool(saved.get('bf16')), fp16=bool(saved.get('fp16')), dataloader_num_workers=0,
        remove_unused_columns=False, average_tokens_across_devices=bool(saved.get('average_tokens_across_devices')),
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
    trainer = Seq2SeqTrainer(model=model, args=args, template=template, train_dataset=[])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.train()
    if {name for name, p in model.named_parameters() if p.requires_grad} != set(before):
        raise ValueError('Trainer setup changed the verified trainable parameter mask')
    train_points = [point for point in points if point['group'] == 'train']
    if len(train_points) != 1:
        raise ValueError('exactly one frozen Train example is used for backward')
    batch = batch_for(template, train_points, raw_layer(embedding).weight.device)
    results = []
    for mode in ('full_sft', 'eos_only'):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        inputs = {key: value.clone() if torch.is_tensor(value) else value for key, value in batch.items()}
        if mode == 'eos_only':
            inputs['labels'][inputs['labels'] != spec['eos_id']] = -100
        labels = inputs['labels'].clone()
        positions = labels[:, 1:].eq(spec['eos_id']).nonzero()
        if not len(positions):
            raise ValueError('no shifted EOS targets')
        capture = {}

        def head_hook(module, arguments, logits):
            hidden = arguments[0]
            if hidden.shape[:2] != labels.shape:
                raise ValueError('head uses a different position layout from labels')
            b, t = positions[:, 0], positions[:, 1]
            capture['hidden'] = hidden[b, t].detach().float().cpu()

            def logits_hook(grad):
                capture['eos_grad'] = grad[b, t, spec['eos_id']].detach().float().cpu()
                capture['start_grad'] = grad[b, t, spec['im_start_id']].detach().float().cpu()
            logits.register_hook(logits_hook)
        handle = head.register_forward_hook(head_hook)
        try:
            prepared = trainer._prepare_inputs(inputs)
            with trainer.compute_loss_context_manager(), template.forward_context(model, prepared):
                loss = trainer.compute_loss(model, prepared)
            if not torch.isfinite(loss):
                raise ValueError('non-finite probe loss')
            loss.backward()
        finally:
            handle.remove()
        eos_out = (capture['hidden'].double() * capture['eos_grad'].double()[:, None]).sum(0)
        start_out = (capture['hidden'].double() * capture['start_grad'].double()[:, None]).sum(0)
        grads = gradient_summary(model)
        branch_finite = bool(torch.isfinite(eos_out).all() and torch.isfinite(start_out).all())
        results.append({'mode': mode, 'loss': float(loss.detach()), 'valid_targets': int(labels[:, 1:].ne(-100).sum()),
            'eos_targets': len(positions), 'gradients': grads,
            'gradients_finite': branch_finite and all(not group['nonfinite'] for group in grads.values()),
            'eos_target_output_branch': {'eos_row_chain_rule_l2': float(eos_out.norm()) if branch_finite else None,
                'im_start_row_chain_rule_l2': float(start_out.norm()) if branch_finite else None,
                'row_gradient_difference_l2': float((eos_out - start_out).norm()) if branch_finite else None,
                'finite': branch_finite,
                'scope': 'head output contribution at EOS-supervised positions; eos_only covers all loss positions'},
            'frozen_base_embedding_grad_is_none': raw_layer(embedding).weight.grad is None,
            'frozen_base_head_grad_is_none': raw_layer(head).weight.grad is None})
        del loss, prepared
    unchanged = all(torch.equal(value, dict(model.named_parameters())[name].detach().cpu()) for name, value in before.items())
    fixed_unchanged = all(torch.equal(fixed_before[kind], raw_layer(layer).weight[ids].detach().cpu())
                          for kind, layer in (('embedding', embedding), ('head', head)))
    if not unchanged or not fixed_unchanged:
        raise ValueError('parameters changed during a no-update gradient probe')
    return {'backward_passes': results, 'optimizer_steps': 0, 'model_saved': False,
            'trainable_parameters_unchanged': unchanged, 'selected_base_rows_unchanged': fixed_unchanged,
            'trainable_mask_preserved': True,
            'row_gradient_scope': 'trainable tied EOS row includes both input-embedding and output-head paths',
            'probe_train_example': train_points[0]['id'], 'initial_eval_examples': list(initial),
            'scope': 'current training-mode forward/backward, fixed seed; no historical DDP/optimizer replay'}
