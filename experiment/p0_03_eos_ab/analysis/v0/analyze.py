"""Recompute the paired A/B evidence; retain failed preregistered gates."""
import json
import math
import random
from pathlib import Path

import numpy as np

from experiment.p0_03_merge.analysis.v1.analyze import load_logits
from experiment.p0_03_merge.run import artifact_path
from scripts.train.downstream.dev_metrics import generation_stats

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / 'experiment/p0_03_eos_ab/runs/v0'
OUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def records(path, key=None):
    data = [json.loads(line) for line in path.read_text().splitlines() if line]
    if key is None:
        return data
    result = {row[key]: row for row in data}
    assert len(result) == len(data)
    return result


def vector_metrics(left, right, dtype):
    a, b = left.astype(np.float64), right.astype(np.float64)
    assert a.shape == b.shape
    delta = a - b
    atol, rtol = (.1, .02) if dtype == 'bfloat16' else (1e-4, 1e-4)
    p, q = np.exp(a - a.max()), np.exp(b - b.max())
    p, q = p / p.sum(), q / q.sum()
    return {'exact_logits': bool(np.array_equal(a, b)),
            'numeric_close': bool(np.all(np.abs(delta) <= atol + rtol * np.abs(b))),
            'atol': atol, 'rtol': rtol, 'max_abs_error': float(np.abs(delta).max()),
            'rms_error': float(np.sqrt(np.mean(delta ** 2))),
            'centered_rms_error': float(np.sqrt(np.mean((delta - delta.mean()) ** 2))),
            'argmax_ids': [int(a.argmax()), int(b.argmax())], 'argmax_same': bool(a.argmax() == b.argmax()),
            'probability_total_variation': float(np.abs(p - q).sum() / 2)}


def verify_metrics(actual, saved):
    for key, value in actual.items():
        if isinstance(value, float):
            assert math.isclose(value, saved[key], rel_tol=1e-10, abs_tol=1e-12), (key, value, saved[key])
        else:
            assert value == saved[key], (key, value, saved[key])


def evaluate_records(folder, data):
    eos, endtext = data['spec']['eos_id'], data['spec']['endoftext_id']
    points = {row['id']: row for row in data['dev']}
    scores = records(folder / 'scores.jsonl', 'id')
    generations = records(folder / 'generation.jsonl', 'id')
    saved = read(folder / 'metrics.json')
    assert scores.keys() == points.keys() and list(generations) == data['generation_ids']
    losses = {}
    for kind in ('body', 'eos'):
        count = sum(row['loss'][kind]['tokens'] for row in scores.values())
        total = math.fsum(row['loss'][kind]['sum_nll'] for row in scores.values())
        losses[kind] = {'tokens': count, 'sum_nll': total, 'mean_nll': total / count}
        assert count == saved['loss'][kind]['tokens']
        assert math.isclose(total / count, saved['loss'][kind]['mean_nll'], abs_tol=1e-12)
    endpoint_count = negative_count = negative_eos_count = 0
    failed_endpoints = []
    for key, row in scores.items():
        point = points[key]
        labels = point['labels'][1:]
        assert row['loss']['eos']['tokens'] == labels.count(eos) == 1
        assert row['loss']['body']['tokens'] == sum(y != -100 and y != eos for y in labels)
        ep = row['endpoint']
        target = ep['tracked']['<|im_end|>']
        assert abs(row['loss']['eos']['sum_nll'] + target['log_probability']) <= 1e-5 + 1e-5 * abs(target['log_probability'])
        endpoint_count += ep['argmax_id'] == eos
        if ep['argmax_id'] != eos:
            failed_endpoints.append({'id': key, 'argmax_id': ep['argmax_id'],
                                     'eos_probability': target['probability'], 'eos_rank': target['rank_strict']})
        positions = sorted({len(point['prompt_ids']), len(point['prompt_ids']) + point['reference_tokens'] // 2})
        assert positions == [p['position'] for p in row['negative_prefixes']]
        negative_count += len(positions)
        negative_eos_count += sum(p['argmax'] in (eos, endtext) for p in row['negative_prefixes'])
    counts = {key: 0 for key in ('stopped', 'im_end', 'hit_limit', 'repetition', 'abnormal', 'empty_eos')}
    tokens = 0
    for key, row in generations.items():
        point = points[key]
        assert row['actual_prompt_ids'] == point['prompt_ids'] and row['prompt_ids_match']
        cfg = row['effective_generation_config']
        assert row['effective_config_observed'] and not cfg['do_sample'] and cfg['use_cache']
        assert cfg['num_beams'] == cfg['num_return_sequences'] == 1 and cfg['max_new_tokens'] == 512
        assert set(cfg['eos_token_id']) == {eos, endtext}
        assert cfg.get('forced_eos_token_id') is None and not cfg.get('suppress_tokens')
        ids = row['generated_ids']
        assert len(ids) == row['generated_length']
        assert point['reference_tokens'] <= 256 and point['reference_tokens'] <= 512 // 2
        eos_positions = [{'position': i, 'id': token} for i, token in enumerate(ids) if token in (eos, endtext)]
        assert eos_positions == row['end_token_positions']
        body = row['raw_text']
        if ids[-1] in (eos, endtext):
            suffix = '<|im_end|>' if ids[-1] == eos else '<|endoftext|>'
            assert body.endswith(suffix)
            body = body[:-len(suffix)]
        stats = generation_stats(ids, body, point['reference'], '', 512, eos, {eos, endtext})
        for name in ('stopped', 'im_end', 'hit_limit', 'repetition', 'abnormal'):
            assert stats[name] == row['generation_stats'][name]
            counts[name] += stats[name]
        empty = ids[0] in (eos, endtext)
        assert empty == row['first_token_is_eos']
        counts['empty_eos'] += empty
        tokens += len(ids)
    assert saved['rows'] == len(points) == 128 and saved['generation_cases'] == len(generations) == 16
    assert saved['negative_prefix_count'] == negative_count
    assert saved['endpoint_im_end_rate'] == endpoint_count / 128
    assert saved['negative_eos_rate'] == negative_eos_count / negative_count
    for key, count in counts.items():
        assert saved[key + '_rate'] == count / 16
    return {'loss': losses, 'endpoint_eos': [endpoint_count, 128],
            'negative_eos': [negative_eos_count, negative_count], 'generations': counts,
            'generation_cases': 16, 'generated_tokens': tokens, 'failed_endpoints': failed_endpoints}


def main():
    data, summary = read(RUN / 'data.json'), read(RUN / 'summary.json')
    assert summary['all_collected'] and not summary['automated_gates_pass']
    assert len(data['train']) == 1024 and len(data['dev']) == 128
    assert not {tuple(p['input_ids']) for p in data['train']} & {tuple(p['input_ids']) for p in data['dev']}
    assert all(p['line'] > 11 and len(p['input_ids']) <= 1024 for p in data['dev'])
    order = list(range(1024))
    random.Random(42).shuffle(order)
    assert data['schedule'] == order[:800] and len(set(data['schedule'])) == 800
    planned = [data['train'][i] for i in data['schedule']]
    targets = sum(sum(y != -100 for y in row['labels'][1:]) for row in planned)
    assert targets == data['planned_supervised_targets'] == 235184
    result = {'scope': 'downloaded school A/B, independent vectors/counts/paired review; no new school training',
              'evaluations': {}, 'arms': {}, 'original_automated_gates': summary['automated_gates'],
              'exposure': {'optimizer_steps_per_arm': 100, 'microbatches_per_arm': 800,
                           'supervised_targets_per_arm': targets, 'initial_functions_equal': True}}
    for name, path in (('before', RUN / 'A/before'), ('A', RUN / 'A/after'), ('B', RUN / 'B/after')):
        result['evaluations'][name] = evaluate_records(path, data)
    vectors = {}
    models = {arm: read(RUN / arm / 'model.json') for arm in ('A', 'B')}
    assert models['A']['runtime'] == models['B']['runtime']
    assert models['A']['original_trainable_names'] == models['B']['original_trainable_names']
    assert models['A']['trainable_elements'] == 17432576
    assert models['B']['trainable_elements'] == 17432576 + 2048
    assert models['B']['row_parameter_shared']
    for arm in ('A', 'B'):
        folder = RUN / arm
        training, saved_state = read(folder / 'training.json'), read(folder / 'saved_state.json')
        assert training['optimizer_steps'] == 100 and training['microbatches'] == 800
        assert training['supervised_targets'] == targets and training['same_microbatch_order_verified']
        assert training['collated_labels_verified'] and training['base_core_rows_unchanged']
        assert read(folder / 'settings.json') == data['settings']
        exposure = records(folder / 'exposure.jsonl')
        assert len(exposure) == 800
        for i, row in enumerate(exposure):
            assert row['microbatch'] == i and row['id'] == planned[i]['id']
            assert row['targets'] == sum(y != -100 for y in planned[i]['labels'][1:])
        trace = records(folder / 'row_trace.jsonl')
        assert [row['step'] for row in trace] == [1] + list(range(10, 101, 10))
        assert all(row['finite'] and row['base_weights_tied'] for row in trace)
        assert trace[-1]['effective_eos_equals_im_start'] == (arm == 'A')
        assert training['final_geometry'] == {k: v for k, v in trace[-1].items() if k != 'step'}
        assert saved_state['all_values_equal'] and saved_state['keys'] == (392 if arm == 'A' else 393)
        assert len(saved_state['token_row_keys']) == int(arm == 'B')
        config = read(folder / 'adapter/adapter_config.json')
        assert config['trainable_token_indices'] == (None if arm == 'A' else [data['spec']['eos_id']])
        files = {'initial': 'initial_logits.pt', 'final': 'final_logits.pt', 'reload': 'verify/reload_logits.pt',
                 'fp32_before': 'verify/fp32_before.pt', 'fp32_merged': 'verify/fp32_merged.pt',
                 'fp32_reloaded': 'verify/fp32_reloaded.pt'}
        vectors[arm] = {key: load_logits(folder / value) for key, value in files.items()}
        v = read(folder / 'verify/verification.json')
        comparison = {}
        for key, left, right, dtype in (('adapter_reload', 'final', 'reload', 'bfloat16'),
                                       ('fp32_merge', 'fp32_before', 'fp32_merged', 'float32'),
                                       ('fp32_disk_reload', 'fp32_merged', 'fp32_reloaded', 'float32')):
            comparison[key] = {}
            for point in vectors[arm][left]:
                actual = vector_metrics(vectors[arm][left][point], vectors[arm][right][point], dtype)
                verify_metrics(actual, v[key][point])
                comparison[key][point] = actual
        assert not v['numeric_checks_pass'] and v['generation_checks_pass']
        assert all(not item['numeric_close'] and item['argmax_same'] for item in comparison['adapter_reload'].values())
        assert all(item['numeric_close'] and item['argmax_same'] for key in ('fp32_merge', 'fp32_disk_reload')
                   for item in comparison[key].values())
        assert v['native_tied'] and v['native_eos_row_matches_saved_adapter']
        assert v['merged_tying_and_eos_row_preserved'] and v['temporary_full_checkpoint_removed']
        assert not any(v['native_loading'].values())
        assert v['adapter_state'] == saved_state
        original = read(folder / 'anchor_generation.json')
        roundtrip = read(folder / 'verify/generation_roundtrip.json')
        for key, left, right in (('adapter_reload_generation', original, roundtrip['adapter_reload']),
                                  ('fp32_merge_disk_generation', roundtrip['fp32_adapter'], roundtrip['fp32_native_disk'])):
            for point in left:
                x, y = left[point], right[point]
                assert x['generated_ids'] == y['generated_ids']
                assert v[key][point] == {'same_ids': True, 'lengths': [x['generated_length'], y['generated_length']],
                                        'eos_counts': [len(x['end_token_positions']), len(y['end_token_positions'])]}
        result['arms'][arm] = {'training': training, 'saved_state': saved_state, 'row_trace': trace,
                              'verification': comparison, 'generation_roundtrips_exact': True}
    assert (RUN / 'A/exposure.jsonl').read_bytes() == (RUN / 'B/exposure.jsonl').read_bytes()
    for point in vectors['A']['initial']:
        a, b = vectors['A']['initial'][point], vectors['B']['initial'][point]
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
        verify_metrics(vector_metrics(a, b, 'bfloat16'), summary['initial_comparison'][point])
        prior = load_logits(artifact_path(data['prior_initial_logits']))
        assert np.array_equal(a.view(np.uint32), prior[point].view(np.uint32))
    bad = [row['id'] for row in records(RUN / 'B/after/generation.jsonl') if not row['generation_stats']['im_end']]
    assert bad == ['dev/26', 'dev/42']
    scores = records(RUN / 'B/after/scores.jsonl', 'id')
    result['remaining_free_generation_failures'] = [
        {'id': key, 'gold_end_eos_probability': scores[key]['endpoint']['tracked']['<|im_end|>']['probability'],
         'gold_end_eos_argmax': scores[key]['endpoint']['argmax_id'] == data['spec']['eos_id']}
        for key in bad]
    review = read(OUT / 'manual_review.json')
    assert {row['id'] for row in review} == set(data['generation_ids']) and len(review) == 16
    result['manual_review_cases'] = len(review)
    assert sum(len(points) for arm in vectors.values() for points in arm.values()) == 24
    result['counts'] = {'score_records': 384, 'primary_generations': 48, 'full_anchor_vectors': 24,
                        'fp32_disk_pairs_bit_equal': 4, 'bf16_reload_pairs_not_close': 4}
    assert all(np.array_equal(vectors[arm]['fp32_merged'][key].view(np.uint32),
                              vectors[arm]['fp32_reloaded'][key].view(np.uint32))
               for arm in ('A', 'B') for key in vectors[arm]['fp32_merged'])
    result['checks'] = 'passed: implemented identity/order/count/loss/generation and independent vector checks; original acceptance failures retained'
    (OUT / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'checks': result['checks'], 'exposure': result['exposure'],
                     'B_endpoint_eos': result['evaluations']['B']['endpoint_eos'],
                     'B_free_stops': result['evaluations']['B']['generations']['im_end'],
                     'remaining_free_failures': bad}, ensure_ascii=False))


if __name__ == '__main__':
    main()
