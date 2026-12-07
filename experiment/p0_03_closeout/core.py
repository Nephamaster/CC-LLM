"""Fixed samples, split causal CE and the actual Swift loss path."""
from copy import deepcopy
import json
from pathlib import Path

from experiment.p0_03_eos.common import rows, selected_args, template_from, write_json
from experiment.p0_03_eos.labels import label_stats
from experiment.p0_03_merge.run import artifact_path

STEPS = {'base': (500, 1000, 1500, 1641), 'shared': (500, 1000)}
LOSS_KEYS = ('loss_type', 'label_smoothing_factor', 'enable_dft_loss', 'enable_channel_loss',
             'use_logits_to_keep', 'use_liger_kernel', 'average_tokens_across_devices', 'bf16', 'fp16')


def prepare(spec, output, count=10):
    """Encode a bounded prefix of each original view once, then freeze IDs."""
    from swift.dataset import EncodePreprocessor
    from swift.template import MaxLengthError

    args_path = Path(spec['training_args'])
    saved = selected_args(args_path)
    original = json.loads(args_path.read_text())
    if saved['packing'] or saved['padding_free']:
        raise ValueError('closeout requires the recorded unpacked SFT contract')
    template, contract = template_from(Path(spec['source_model']), args_path, train=True)
    encoder = EncodePreprocessor(template)
    chosen, skipped = [], []
    for group, field in (('train', 'dataset'), ('dev', 'val_dataset')):
        paths = saved[field]
        paths = [paths] if isinstance(paths, str) else paths
        if not paths or len(paths) != 1:
            raise ValueError(f'expected one original {field} view, got {paths}')
        path = artifact_path(paths[0])
        selected = 0
        for line, row in rows(path):
            if line > 100:
                break
            # This exact Dev/3 reference was previously verified as incomplete.
            if group == 'dev' and line == 3:
                skipped.append({'group': group, 'line': line, 'reason': 'known incomplete Dev/3 reference'})
                continue
            try:
                data = encoder.preprocess(deepcopy(row))
            except MaxLengthError:
                data = None
            if not data:
                skipped.append({'group': group, 'line': line, 'reason': 'encoding rejected row; no truncation'})
                continue
            if isinstance(data, list):
                raise ValueError('split examples cannot be treated as complete references')
            batch = template.data_collator([deepcopy(data)])
            mask = batch['attention_mask'][0].bool()
            ids, labels = (batch[key][0][mask].tolist() for key in ('input_ids', 'labels'))
            weights = batch['loss_scale'][0][mask].tolist() if batch.get('loss_scale') is not None else None
            stats = label_stats(ids, labels, template.tokenizer,
                                sum(message['role'] == 'assistant' for message in row['messages']), weights)
            if not stats['passed'] or (weights is not None and any(w != 1 for w, y in zip(weights, labels) if y != -100)):
                raise ValueError(f'{group}/{line}: invalid labels or non-unit supervised loss scaling')
            end = stats['eos_positions'][-1]
            name = f'{group}/{line}'
            if group == 'dev' and line == 4:
                frozen = next(point for point in spec['points'] if point['id'] == 'dev-0/4')
                if ids[:end] != frozen['input_ids']:
                    raise ValueError('Dev/4 differs from the previously frozen complete prefix')
            encoded = {key: data[key] for key in ('input_ids', 'labels', 'loss_scale') if data.get(key) is not None}
            chosen.append({'id': name, 'group': group, 'source': str(path), 'line': line,
                           'encoded': encoded, 'input_ids': ids, 'labels': labels, 'eos_position': end,
                           'im_end_id': ids[end], 'generate': selected == 0 if group == 'train' else line == 4,
                           'historically_consumed_before_checkpoint': 'unknown; original view membership only',
                           'reference_tail': row['messages'][-1]['content'][-240:]})
            selected += 1
            if selected == count:
                break
        if selected != count:
            raise ValueError(f'{group}: only {selected}/{count} usable rows within first 100; no pooled-data fallback')
    if sum(point['generate'] for point in chosen) != 2:
        raise ValueError('expected first Train example and frozen Dev/4 for bounded generation')
    result = {'points': chosen, 'skipped': skipped, 'contract': contract,
              'saved_sft_settings': saved, 'saved_loss_settings': {key: original.get(key) for key in LOSS_KEYS},
              'scope': 'whole encoded references, no clipping; semantic completeness beyond known Dev/3 not established'}
    write_json(output, result)
    return result


def batch_for(template, points, device):
    batch = template.data_collator([deepcopy(point['encoded']) for point in points])
    return {key: value.to(device) if hasattr(value, 'to') else value for key, value in batch.items()}


def causal_ce(logits, labels, eos_id, chunk=128):
    """Independent shifted CE; separate EOS from all other supervised targets."""
    import torch
    from torch.nn import functional as F

    if logits.shape[:2] != labels.shape:
        raise ValueError('full logits and labels must share batch/sequence dimensions')
    x, y = logits[:, :-1], labels[:, 1:]
    totals = {'body': {'sum_nll': 0., 'tokens': 0}, 'eos': {'sum_nll': 0., 'tokens': 0}}
    for start in range(0, y.shape[1], chunk):
        targets = y[:, start:start + chunk]
        losses = F.cross_entropy(x[:, start:start + chunk].float().reshape(-1, logits.shape[-1]),
                                 targets.reshape(-1), ignore_index=-100, reduction='none').reshape_as(targets)
        for name, mask in (('eos', targets.eq(eos_id)), ('body', targets.ne(-100) & targets.ne(eos_id))):
            totals[name]['sum_nll'] += float(losses[mask].double().sum())
            totals[name]['tokens'] += int(mask.sum())
    for value in totals.values():
        value['mean_nll'] = value['sum_nll'] / value['tokens'] if value['tokens'] else None
    n = sum(value['tokens'] for value in totals.values())
    if not n or not torch.isfinite(logits).all():
        raise ValueError('empty supervision or non-finite logits')
    totals['all_mean_nll'] = sum(value['sum_nll'] for value in totals.values()) / n
    return totals


def aggregate(records):
    result = {}
    for group in ('train', 'dev'):
        selected = [row for row in records if row['group'] == group]
        values = {'rows': len(selected)}
        for kind in ('body', 'eos'):
            n = sum(row['loss'][kind]['tokens'] for row in selected)
            total = sum(row['loss'][kind]['sum_nll'] for row in selected)
            values[kind] = {'tokens': n, 'sum_nll': total, 'mean_nll': total / n if n else None}
        values['final_eos_argmax_count'] = sum(row['endpoint']['argmax_id'] == row['im_end_id'] for row in selected)
        result[group] = values
    return result


def swift_loss_check(model, template, points, saved, output, device):
    """Real Swift Trainer, eval forward only; no optimizer/backward or callbacks."""
    import torch
    from swift.trainers import Seq2SeqTrainer, Seq2SeqTrainingArguments

    unsupported = {key: saved.get(key) for key in ('loss_type', 'label_smoothing_factor', 'enable_dft_loss',
                   'enable_channel_loss', 'use_logits_to_keep', 'use_liger_kernel') if saved.get(key)}
    if unsupported:
        return {'state': 'unsupported', 'settings': unsupported}
    model.model_meta, model.model_info = template.model_meta, template.model_info
    args = Seq2SeqTrainingArguments(output_dir=str(output), use_cpu=device == 'cpu',
        report_to=[], callbacks=[], check_model=False, use_logits_to_keep=False,
        bf16=bool(saved.get('bf16')), fp16=bool(saved.get('fp16')), dataloader_num_workers=0,
        remove_unused_columns=False, average_tokens_across_devices=bool(saved.get('average_tokens_across_devices')))
    trainer = Seq2SeqTrainer(model=model, args=args, template=template, train_dataset=[])
    model.eval()
    batch = batch_for(template, points, model.get_input_embeddings().weight.device)
    original_labels = batch['labels'].clone()
    eos_id = points[0]['im_end_id']
    results = {}
    with torch.inference_mode(), trainer.compute_loss_context_manager():
        for name in ('full', 'eos_masked'):
            inputs = {key: value.clone() if torch.is_tensor(value) else deepcopy(value) for key, value in batch.items()}
            if name == 'eos_masked':
                inputs['labels'][inputs['labels'] == eos_id] = -100
            labels = inputs['labels'].clone()
            inputs = trainer._prepare_inputs(inputs)
            with template.forward_context(model, inputs):
                loss, outputs = trainer.compute_loss(model, inputs, return_outputs=True)
            manual = causal_ce(outputs.logits, labels, eos_id)
            value = float(loss)
            results[name] = {'swift_loss': value, 'manual': manual,
                             'matches_manual': abs(value - manual['all_mean_nll']) <= 1e-5 + 1e-5 * abs(manual['all_mean_nll'])}
            del outputs
    results.update(state='complete', eos_targets_in_original_batch=int(original_labels[:, 1:].eq(eos_id).sum()),
                   examples=[point['id'] for point in points],
                   scope='current single-device eval loss path; not historical DDP backward or data-order replay',
                   settings=saved, tolerance={'atol': 1e-5, 'rtol': 1e-5})
    return results
