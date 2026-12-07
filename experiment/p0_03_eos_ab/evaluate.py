"""Held-out token losses, nonterminal EOS checks and bounded free answers."""
import json
from pathlib import Path

from experiment.p0_03_closeout.core import batch_for, causal_ce
from experiment.p0_03_eos.common import append_jsonl, write_json
from experiment.p0_03_eos.probe import distribution
from experiment.p0_03_merge.worker import generation
from experiment.p0_03_token_rows.gradients import raw_layer
from scripts.train.downstream.dev_metrics import generation_stats
from scripts.train.downstream.dev_check import forward


def precision_state(model):
    import torch
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    return {'outer_amp_wrapper': hasattr(model, '_original_forward'),
            'base_amp_wrapper': hasattr(base, '_original_forward'),
            'autocast_cpu': torch.is_autocast_enabled('cpu'),
            'autocast_cuda': torch.is_autocast_enabled('cuda'), 'model_dtype': str(model.dtype)}


def bare_eval(model, accelerator=None):
    if accelerator is not None:
        model = accelerator.unwrap_model(model, keep_fp32_wrapper=False)
    model.eval()
    state = precision_state(model)
    if any(state[key] for key in ('outer_amp_wrapper', 'base_amp_wrapper', 'autocast_cpu', 'autocast_cuda')):
        raise ValueError(f'evaluation requires bare HF without AMP context: {state}')
    return model


def candidate_gates(settings, before, a, b, initial_match, roundtrip):
    return {'initial_functions_match': initial_match,
        'eos_row_separated': not b['row_geometry']['effective_eos_equals_im_start'],
        'endpoint_eos': b['endpoint_im_end_rate'] >= settings['min_eos_rate'],
        'negative_prefix_eos': b['negative_eos_rate'] <= settings['max_negative_eos_rate'],
        'free_im_end': b['im_end_rate'] >= settings['min_eos_rate'], 'no_empty_eos': b['empty_eos_rate'] == 0,
        'length': b['hit_limit_rate'] <= settings['max_bad_rate'],
        'repetition': b['repetition_rate'] <= settings['max_bad_rate'],
        'abnormal': b['abnormal_rate'] <= settings['max_bad_rate'],
        'body_nll_vs_start': b['loss']['body']['mean_nll'] <= before['loss']['body']['mean_nll'] + settings['max_body_nll_increase'],
        'body_nll_vs_A': b['loss']['body']['mean_nll'] <= a['loss']['body']['mean_nll'] + settings['max_body_nll_increase'],
        'roundtrip': roundtrip}


def geometry(model, spec):
    import torch
    module = model.get_output_embeddings()
    base = raw_layer(module).weight
    eos = module.token_adapter.trainable_tokens_delta['default'][0].detach().to(base.dtype) if hasattr(module, 'token_adapter') else base[spec['eos_id']].detach()
    start = base[spec['im_start_id']].detach()
    diff = eos.double() - start.double()
    return {'effective_eos_equals_im_start': bool(torch.equal(eos, start)),
            'effective_max_abs_difference': float(diff.abs().max()), 'effective_l2_difference': float(diff.norm()),
            'finite': bool(torch.isfinite(eos).all()), 'base_weights_tied': raw_layer(model.get_input_embeddings()).weight is base}


def anchors(model, points):
    import torch
    result = {}
    with torch.inference_mode():
        for point in points:
            value = forward(model, point['input_ids'][:point['eos_position']], cache=False).logits[0, -1]
            result[point['id']] = value.float().detach().cpu()
    return result


def anchor_generations(model, tokenizer, data):
    import torch
    bare_eval(model)
    config = json.loads((Path(data['spec']['published_model']) / 'generation_config.json').read_text())
    with torch.inference_mode():
        return {point['id']: generation(model, tokenizer,
            {'input_ids': point['input_ids'][:point['eos_position']],
             'stop_strings': ['<|im_end|>', '<|endoftext|>']}, config, True, 64)
                for point in data['anchors']}


def evaluate(model, tokenizer, template, data, output):
    import torch
    output.mkdir(parents=True, exist_ok=True)
    model = bare_eval(model)
    spec, settings = data['spec'], data['settings']
    eos, ends = spec['eos_id'], {spec['eos_id'], spec['endoftext_id']}
    tracked = {'<|im_end|>': eos, '<|im_start|>': spec['im_start_id'], '<|endoftext|>': spec['endoftext_id']}
    records, generated = [], []
    config = json.loads((Path(spec['published_model']) / 'generation_config.json').read_text())
    with torch.inference_mode():
        for point in data['dev']:
            print(f"[EOS A/B] eval {point['id']} tokens={len(point['input_ids'])}", flush=True)
            batch = batch_for(template, [point], raw_layer(model.get_input_embeddings()).weight.device)
            columns = batch['attention_mask'][0].bool().nonzero().flatten()
            if batch['input_ids'][0, columns].tolist() != point['input_ids'] or batch['labels'][0, columns].tolist() != point['labels']:
                raise ValueError('frozen Dev IDs/labels changed during collation')
            kwargs = {key: batch[key] for key in ('input_ids', 'attention_mask', 'position_ids') if key in batch}
            outputs = model(**kwargs, use_cache=False, logits_to_keep=0, return_dict=True)
            loss = causal_ce(outputs.logits, batch['labels'], eos)
            endpoint = outputs.logits[0, int(columns[point['eos_position']]) - 1].float().cpu()
            positions = sorted({len(point['prompt_ids']), len(point['prompt_ids']) + point['reference_tokens'] // 2})
            negatives = [{'position': position, 'argmax': int(outputs.logits[0, int(columns[position]) - 1].argmax())}
                         for position in positions]
            record = {'id': point['id'], 'loss': loss, 'endpoint': distribution(endpoint, tokenizer, tracked, top_k=5),
                      'negative_prefixes': negatives}
            records.append(record)
            append_jsonl(output / 'scores.jsonl', record)
            del outputs, batch, kwargs
            if point['id'] in data['generation_ids']:
                gen = generation(model, tokenizer, {'input_ids': point['prompt_ids'],
                    'stop_strings': ['<|im_end|>', '<|endoftext|>']}, config, True, settings['generation_budget'])
                ids = gen['generated_ids']
                body_ids = ids[:-1] if ids and ids[-1] in ends else ids
                stats = generation_stats(ids, tokenizer.decode(body_ids, skip_special_tokens=False),
                    point['reference'], tokenizer.decode(point['prompt_ids']), settings['generation_budget'], eos, ends)
                gen.update(scope='free answer from saved inference prompt; not a teacher-forced answer-end continuation',
                           id=point['id'], reference=point['reference'], messages=point['messages'],
                           first_token_is_eos=bool(ids and ids[0] in ends), generation_stats=stats)
                generated.append(gen)
                append_jsonl(output / 'generation.jsonl', gen)
    result = {'rows': len(records), 'generation_cases': len(generated), 'row_geometry': geometry(model, spec),
              'teacher_cache': False, 'generation_cache': True, 'precision_context': precision_state(model), 'loss': {}}
    for kind in ('body', 'eos'):
        n = sum(row['loss'][kind]['tokens'] for row in records)
        total = sum(row['loss'][kind]['sum_nll'] for row in records)
        result['loss'][kind] = {'tokens': n, 'sum_nll': total, 'mean_nll': total / n if n else None}
    result['endpoint_im_end_rate'] = sum(row['endpoint']['argmax_id'] == eos for row in records) / len(records)
    negatives = [p for row in records for p in row['negative_prefixes']]
    result['negative_prefix_count'] = len(negatives)
    result['negative_eos_rate'] = sum(p['argmax'] in ends for p in negatives) / len(negatives)
    for key in ('stopped', 'im_end', 'hit_limit', 'repetition', 'abnormal'):
        result[key + '_rate'] = sum(bool(row['generation_stats'][key]) for row in generated) / len(generated)
    result['empty_eos_rate'] = sum(row['first_token_is_eos'] for row in generated) / len(generated)
    write_json(output / 'metrics.json', result)
    return result
