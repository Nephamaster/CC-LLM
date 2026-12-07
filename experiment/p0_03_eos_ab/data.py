"""Freeze short complete views and the exact microbatch order before either arm."""
from collections import Counter
from copy import copy, deepcopy
import json
from pathlib import Path
import random

from experiment.p0_03_eos.common import rows, selected_args, template_from, write_json
from experiment.p0_03_eos.labels import label_stats
from experiment.p0_03_merge.run import artifact_path

DEFAULTS = {'train_size': 1024, 'dev_size': 128, 'generation_cases': 16, 'max_length': 1024,
            'max_reference_tokens': 256, 'generation_budget': 512, 'steps': 100,
            'accumulation': 8, 'learning_rate': 1e-4, 'warmup_steps': 5, 'seed': 42,
            'min_eos_rate': .9, 'max_bad_rate': .1, 'max_negative_eos_rate': .05,
            'max_body_nll_increase': .1}


def prepare(mechanism, output, settings):
    from swift.dataset import EncodePreprocessor
    from swift.template import MaxLengthError

    prior = json.loads((mechanism / 'base/spec.json').read_text())
    spec = {key: str(artifact_path(prior[key])) for key in
            ('source_model', 'published_model', 'adapter', 'training_args', 'sft_report')}
    spec.update({key: prior[key] for key in ('eos_id', 'im_start_id', 'endoftext_id')})
    if Path(spec['adapter']).name != 'checkpoint-1641':
        raise ValueError('this fixed Base experiment starts from adapter checkpoint-1641')
    generation = json.loads((Path(spec['published_model']) / 'generation_config.json').read_text())
    if any(generation.get(key) is not None for key in ('forced_eos_token_id', 'forced_bos_token_id')) or any(
            generation.get(key) for key in ('suppress_tokens', 'begin_suppress_tokens', 'bad_words_ids', 'sequence_bias')):
        raise ValueError('forced/suppressed token decoding is outside this EOS-learning comparison')
    template, contract = template_from(Path(spec['source_model']), Path(spec['training_args']), train=True)
    for token, field in (('<|im_start|>', 'im_start_id'), ('<|im_end|>', 'eos_id'), ('<|endoftext|>', 'endoftext_id')):
        if template.tokenizer.encode(token, add_special_tokens=False) != [spec[field]]:
            raise ValueError(f'{token} ID changed from the diagnosed source')
    saved = selected_args(spec['training_args'])
    original = json.loads(Path(spec['training_args']).read_text())
    if any(original.get(key) for key in ('loss_type', 'label_smoothing_factor', 'enable_dft_loss',
                                        'enable_channel_loss', 'use_logits_to_keep', 'use_liger_kernel', 'fp16')):
        raise ValueError('recorded original loss/precision settings are outside this fixed BF16 default-loss experiment')
    if not original.get('bf16'):
        raise ValueError('expected the recorded BF16 original SFT')
    if saved['packing'] or saved['padding_free']:
        raise ValueError('expected original unpacked SFT data')
    encoder = EncodePreprocessor(template)
    inference = copy(template)
    inference.set_mode('transformers')
    splits, statistics, seen = {}, {}, set()
    for group, field, size in (('train', 'dataset', settings['train_size']), ('dev', 'val_dataset', settings['dev_size'])):
        sources = saved[field]
        sources = [sources] if isinstance(sources, str) else sources
        if not sources or len(sources) != 1:
            raise ValueError(f'expected one original {field} view')
        source = artifact_path(sources[0])
        chosen, counts = [], Counter()
        for line, row in rows(source):
            counts['scanned'] += 1
            if line > 20000:
                break
            if group == 'dev' and line <= 11:
                counts['previously_diagnosed_dev'] += 1
                continue
            try:
                encoded = encoder.preprocess(deepcopy(row))
            except MaxLengthError:
                encoded = None
            if not encoded:
                counts['encoding_rejected'] += 1
                continue
            if isinstance(encoded, list):
                raise ValueError('split examples cannot be treated as full answers')
            if len(encoded['input_ids']) > settings['max_length']:
                counts['too_long'] += 1
                continue
            batch = template.data_collator([deepcopy(encoded)])
            mask = batch['attention_mask'][0].bool()
            ids, labels = (batch[key][0][mask].tolist() for key in ('input_ids', 'labels'))
            weights = batch['loss_scale'][0][mask].tolist() if batch.get('loss_scale') is not None else None
            stats = label_stats(ids, labels, template.tokenizer,
                sum(message['role'] == 'assistant' for message in row['messages']), weights)
            if not stats['passed'] or (weights is not None and any(w != 1 for w, y in zip(weights, labels) if y != -100)):
                raise ValueError(f'{group}/{line}: labels or loss scaling differs from the recorded contract')
            signature = tuple(ids)
            if signature in seen:
                counts['duplicate_or_cross_split_overlap'] += 1
                continue
            prompt = inference.encode({'messages': deepcopy(row['messages'][:-1])})['input_ids']
            end = stats['eos_positions'][-1]
            if ids[:len(prompt)] != prompt or not len(prompt) < end:
                raise ValueError(f'{group}/{line}: inference alignment or nonempty last answer check failed')
            seen.add(signature)
            point = {'id': f'{group}/{line}', 'source': str(source), 'line': line, 'group': group,
                     'input_ids': ids, 'labels': labels, 'prompt_ids': prompt, 'eos_position': end,
                     'im_end_id': spec['eos_id'], 'reference_tokens': end - len(prompt),
                     'encoded': {key: encoded[key] for key in ('input_ids', 'labels', 'loss_scale') if encoded.get(key) is not None}}
            if group == 'dev':
                point.update(reference=row['messages'][-1]['content'], messages=row['messages'][:-1])
            chosen.append(point)
            if len(chosen) == size:
                break
        if len(chosen) != size:
            raise ValueError(f'{group}: collected {len(chosen)}/{size} short complete examples')
        splits[group], statistics[group] = chosen, dict(counts)
    short = [point['id'] for point in splits['dev']
             if point['reference_tokens'] <= min(settings['max_reference_tokens'], settings['generation_budget'] // 2)]
    if len(short) < settings['generation_cases']:
        raise ValueError('not enough short-reference generation cases in frozen Dev; do not lower the case count silently')
    order = list(range(len(splits['train'])))
    random.Random(settings['seed']).shuffle(order)
    exposures = settings['steps'] * settings['accumulation']
    schedule = [order[i % len(order)] for i in range(exposures)]
    anchors = json.loads((mechanism / 'base/samples.json').read_text())['points']
    result = {'spec': spec, 'settings': settings, 'contract': contract, 'statistics': statistics,
              'train': splits['train'], 'dev': splits['dev'], 'schedule': schedule,
              'generation_ids': short[:settings['generation_cases']], 'anchors': anchors,
              'selection': 'first usable short examples from original views; known Dev1-11 excluded; no clipping',
              'scope': 'continuation of Base-INS1641; Dev not used in this continuation, but was original SFT validation',
              'prior_initial_logits': str(mechanism / 'base/original/initial_logits.pt'),
              'planned_supervised_targets': sum(sum(y != -100 for y in splits['train'][i]['labels'][1:]) for i in schedule)}
    write_json(output, result)
    return result
