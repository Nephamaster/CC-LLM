"""Two controlled continuations with actual Swift Trainer and exact data traces."""
from copy import deepcopy
import json
from pathlib import Path

from experiment.p0_01_generation.worker import runtime
from experiment.p0_03_eos.common import append_jsonl, template_from, write_json
from experiment.p0_03_merge.compare import metric
from experiment.p0_03_token_rows.gradients import load_probe_model, raw_layer
from .evaluate import anchor_generations, anchors, bare_eval, evaluate, geometry, precision_state


def check_saved_state(model, path):
    import torch
    from peft import get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    expected = get_peft_model_state_dict(model, save_embedding_layers=False)
    saved = load_peft_weights(str(path), device='cpu', local_files_only=True)
    if expected.keys() != saved.keys():
        raise ValueError('saved adapter state keys differ from trained model')
    for key, value in expected.items():
        if value.shape != saved[key].shape or not torch.equal(value.detach().cpu().to(saved[key].dtype), saved[key]):
            raise ValueError(f'saved adapter value differs: {key}')
    return {'keys': len(saved), 'all_values_equal': True,
            'token_row_keys': [key for key in saved if 'trainable_tokens_delta' in key]}


def collect(data, arm, output, device):
    import torch
    from importlib.metadata import version
    from transformers import TrainerCallback, set_seed
    from swift.trainers import Seq2SeqTrainer, Seq2SeqTrainingArguments

    settings, spec = data['settings'], data['spec']
    variant = 'original' if arm == 'A' else 'eos_row'
    set_seed(settings['seed'])
    model, tokenizer, info = load_probe_model(spec, variant, device)
    template, contract = template_from(Path(spec['source_model']), Path(spec['training_args']), train=True)
    if template.tokenizer.get_vocab() != tokenizer.get_vocab():
        raise ValueError('runtime and saved template vocabularies differ')
    write_json(output / 'model.json', {**info, 'arm': arm, 'variant': variant,
        'runtime': {**runtime(), 'peft': version('peft')}, 'contract': contract,
        'initial_geometry': geometry(model, spec), 'optimizer_state': 'fresh; original optimizer not resumed'})
    model.eval()
    initial = anchors(model, data['anchors'])
    prior = torch.load(data['prior_initial_logits'], map_location='cpu', weights_only=True)
    if initial.keys() != prior.keys():
        raise ValueError('initial reference point sets differ')
    checks = {key: metric(prior[key], value, 'bfloat16') for key, value in initial.items()}
    write_json(output / 'initial_check.json', checks)
    if any(not value['numeric_close'] or not value['argmax_same'] for value in checks.values()):
        raise ValueError('starting function differs from the verified mechanism checkpoint')
    if not geometry(model, spec)['effective_eos_equals_im_start']:
        raise ValueError('starting EOS row no longer matches the diagnosed starting point')
    torch.save(initial, output / 'initial_logits.pt')
    if arm == 'A':
        evaluate(model, tokenizer, template, data, output / 'before')
    frozen_names = {name for name, p in model.named_parameters() if p.requires_grad}
    core_ids = [spec['im_start_id'], spec['eos_id'], spec['endoftext_id']]
    base_before = raw_layer(model.get_input_embeddings()).weight[core_ids].detach().cpu().clone()
    planned = [data['train'][i] for i in data['schedule']]
    dataset = [row['encoded'] for row in planned]
    args = Seq2SeqTrainingArguments(output_dir=str(output / 'trainer'), use_cpu=device == 'cpu',
        report_to=[], callbacks=[], check_model=False, use_logits_to_keep=False,
        bf16=True, fp16=False, gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        per_device_train_batch_size=1, gradient_accumulation_steps=settings['accumulation'], max_steps=settings['steps'],
        learning_rate=settings['learning_rate'], warmup_steps=settings['warmup_steps'], lr_scheduler_type='linear',
        weight_decay=0., max_grad_norm=1., optim='adamw_torch', seed=settings['seed'], data_seed=settings['seed'],
        train_dataloader_shuffle=False, group_by_length=False, dataloader_num_workers=0, remove_unused_columns=False,
        save_strategy='no', eval_strategy='no', load_best_model_at_end=False,
        logging_steps=10, logging_first_step=True, average_tokens_across_devices=True, disable_tqdm=True)
    for target in (model, model.get_base_model()):
        target.model_meta, target.model_info = template.model_meta, template.model_info
    trainer = Seq2SeqTrainer(model=model, args=args, template=template, train_dataset=dataset)
    model.enable_input_require_grads()
    if {name for name, p in model.named_parameters() if p.requires_grad} != frozen_names:
        raise ValueError('Trainer changed the controlled trainable mask')
    counter = {'microbatches': 0, 'supervised_targets': 0}
    by_ids = {tuple(row['input_ids']): row for row in data['train']}
    base_collator = trainer.data_collator

    def checked_collator(features):
        batch = base_collator(deepcopy(features))
        for index in range(len(features)):
            valid = batch['attention_mask'][index].bool()
            ids = batch['input_ids'][index][valid].tolist()
            point = by_ids.get(tuple(ids))
            if point is None or batch['labels'][index][valid].tolist() != point['labels']:
                raise ValueError('training collator changed frozen IDs/labels')
        return batch
    trainer.data_collator = checked_collator

    def trace(module, positional, kwargs):
        if not module.training or not torch.is_grad_enabled():
            return
        i = counter['microbatches']
        if i >= len(planned):
            raise ValueError('more training forwards than the fixed plan')
        ids = kwargs['input_ids']
        mask = kwargs.get('attention_mask', torch.ones_like(ids)).bool()
        if ids.shape[0] != 1 or ids[0][mask[0]].detach().cpu().tolist() != planned[i]['input_ids']:
            raise ValueError(f'microbatch {i} differs from frozen A/B order')
        targets = sum(y != -100 for y in planned[i]['labels'][1:])
        append_jsonl(output / 'exposure.jsonl', {'microbatch': i, 'id': planned[i]['id'], 'targets': targets})
        counter['microbatches'] += 1
        counter['supervised_targets'] += targets

    class Record(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            values = geometry(model, spec)
            skipped = bool(trainer.accelerator.optimizer_step_was_skipped)
            if not values['finite'] or skipped:
                raise ValueError('nonfinite EOS row or skipped optimizer step invalidates this controlled budget')
            if state.global_step == 1 or state.global_step % 10 == 0 or state.global_step == settings['steps']:
                append_jsonl(output / 'row_trace.jsonl', {'step': state.global_step, **values})

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                append_jsonl(output / 'train_log.jsonl', {'step': state.global_step, **logs})

    trainer.add_callback(Record())
    handle = model.register_forward_pre_hook(trace, with_kwargs=True)
    write_json(output / 'settings.json', settings)
    try:
        set_seed(settings['seed'])
        trained = trainer.train(resume_from_checkpoint=None)
    finally:
        handle.remove()
    precision_before = precision_state(model)
    model = bare_eval(model, trainer.accelerator)
    write_json(output / 'eval_precision.json', {'before_cleanup': precision_before,
               'after_cleanup': precision_state(model), 'reference_context': 'bare_hf',
               'optimizer_steps_at_cleanup': trainer.state.global_step})
    if trainer.state.global_step != settings['steps'] or counter['microbatches'] != len(planned):
        raise ValueError('actual update/exposure counts differ from the fixed plan')
    if counter['supervised_targets'] != data['planned_supervised_targets']:
        raise ValueError('actual supervised targets differ from frozen plan')
    if not torch.equal(base_before, raw_layer(model.get_input_embeddings()).weight[core_ids].detach().cpu()):
        raise ValueError('frozen base embedding rows changed')
    result = {'optimizer_steps': trainer.state.global_step, **counter, 'train_metrics': trained.metrics,
              'final_geometry': geometry(model, spec), 'base_core_rows_unchanged': True,
              'same_microbatch_order_verified': True, 'collated_labels_verified': True,
              'original_adapter': spec['adapter']}
    if arm == 'A' and not result['final_geometry']['effective_eos_equals_im_start']:
        raise ValueError('original-LoRA arm changed the frozen EOS constraint')
    write_json(output / 'training.json', result)
    model.eval()
    saved = output / 'adapter'
    model.save_pretrained(saved, safe_serialization=True, save_embedding_layers=False)
    write_json(output / 'saved_state.json', check_saved_state(model, saved))
    torch.save(anchors(model, data['anchors']), output / 'final_logits.pt')
    write_json(output / 'anchor_generation.json', anchor_generations(model, tokenizer, data))
    evaluate(model, tokenizer, template, data, output / 'after')
    return result
