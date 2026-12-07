"""Independent CPU audit of the bounded closeout, with no new model execution."""
import json
import math
from pathlib import Path

import numpy as np

from experiment.p0_03_merge.analysis.v1.analyze import load_logits, metrics, validate_distribution

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / 'experiment/p0_03_closeout/runs/v0'
OUT = Path(__file__).resolve().parent
STEPS = {'base': (500, 1000, 1500, 1641), 'shared': (500, 1000)}


def read(path):
    return json.loads(path.read_text())


def rows(path, key):
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    result = {record[key]: record for record in records}
    assert len(result) == len(records), path
    return result


def main():
    summary = read(RUN / 'summary.json')
    settings = read(RUN / 'experiment.json')
    assert summary['all_collected'] and len(summary['cells']) == 12
    assert not settings['cache'] and settings['generation_budget'] == 64
    result = {'run': str(RUN.relative_to(ROOT)), 'models': {}, 'counts': {},
              'scope': 'downloaded records and 20 full endpoint vectors; no model/GPU rerun or local reread of original weights',
              'stop_rule': summary['stop_rule']}
    counters = {'stages': 0, 'score_records': 0, 'full_vectors': 0, 'vector_elements': 0,
                'generations': 0, 'source_eos_generations': 0, 'adapter_no_eos_generations': 0,
                'generated_tokens': 0, 'adapter_endpoint_checks': 0, 'adapter_eos_argmax': 0}
    runtime = None
    loss_record_max_error = 0.
    for alias, steps in STEPS.items():
        root = RUN / alias
        spec = read(root / 'spec.json')
        samples = read(root / 'samples.json')
        points = {point['id']: point for point in samples['points']}
        assert len(points) == 20
        assert 'dev/3' not in points
        probe_names = {name for name, point in points.items() if point['generate']}
        assert probe_names == {'train/1', 'dev/4'}
        final = f'step-{steps[-1]}'
        stages = ['source'] + [f'step-{step}' for step in steps] + ['precision-fp32', 'merge-fp32']
        preflight = read(root / 'preflight.json')
        assert preflight['tokenizer_vocab_equal'] and preflight['adapter_declared_base_resolves_to_source']
        assert all(value == 'same' for value in preflight['bundled_python_comparison'].values())
        frozen = next(point for point in spec['points'] if point['id'] == 'dev-0/4')
        assert points['dev/4']['input_ids'][:points['dev/4']['eos_position']] == frozen['input_ids']
        model_name = 'Qwen3-1.7B-Base-INS' if alias == 'base' else 'Qwen3-1.7B-Base-PGCA-Shared-CPT-INS'
        published = ROOT / 'outputs/train' / model_name / f'benchmark-checkpoint-{steps[-1]}'
        tokenizer = read(published / 'tokenizer.json')
        special = {token['content']: token['id'] for token in tokenizer['added_tokens']}
        eos = special['<|im_end|>']
        ends = {eos, special['<|endoftext|>']}
        for name, point in points.items():
            ids, labels = point['input_ids'], point['labels']
            assert len(ids) == len(labels)
            assert point['encoded']['input_ids'] == ids and point['encoded']['labels'] == labels
            assert all(label == -100 or label == token for token, label in zip(ids, labels))
            assert ids[point['eos_position']] == labels[point['eos_position']] == eos
        models, vectors = {}, {}
        for stage in stages:
            folder = root / stage
            status = read(folder / 'status.json')
            assert status['state'] == 'complete'
            counters['stages'] += 1
            meta = read(folder / 'model.json')
            if runtime is None:
                runtime = meta['runtime']
            assert meta['runtime'] == runtime
            assert meta['seed'] == 42 and not meta['cache'] and meta['attention'] == 'sdpa'
            assert not any(meta['loading'].values())
            if alias == 'shared':
                assert meta['pgca_enabled'] is True
            if stage != 'source':
                assert meta['adapter_load']['all_values_match_after_dtype_cast']
            if stage == 'merge-fp32':
                weights = read(folder / 'published_tensors.json')
                assert weights['all_equal_after_storage_cast']
                assert not weights['missing_keys'] and not weights['unexpected_keys'] and not weights['different_tensors']
                assert weights['max_abs_error'] == 0.
                assert weights['omitted_tied_aliases'] == {'lm_head.weight': 'model.embed_tokens.weight'}
                models[stage] = {key: value for key, value in weights.items() if key not in ('dtype_differences', 'different_tensors')}
                models[stage]['dtype_difference_count'] = len(weights['dtype_differences'])
                continue
            records = rows(folder / 'scores.jsonl', 'id')
            assert records.keys() == (probe_names if stage == 'precision-fp32' else points.keys())
            expected_dtype = 'float32' if stage == 'precision-fp32' else 'bfloat16'
            assert meta['dtype'] == expected_dtype
            saved_metrics = read(folder / 'metrics.json')
            stages_metrics = {}
            for group in ('train', 'dev'):
                selected = [row for row in records.values() if row['group'] == group]
                count_argmax = 0
                stop_argmax = 0
                losses = {}
                for kind in ('body', 'eos'):
                    count = sum(row['loss'][kind]['tokens'] for row in selected)
                    total = math.fsum(row['loss'][kind]['sum_nll'] for row in selected)
                    assert count == saved_metrics[group][kind]['tokens']
                    assert math.isclose(total / count, saved_metrics[group][kind]['mean_nll'], abs_tol=1e-12)
                    losses[kind] = {'tokens': count, 'sum_nll': total, 'mean_nll': total / count}
                for record in selected:
                    point = points[record['id']]
                    active = point['labels'][1:]
                    assert record['loss']['eos']['tokens'] == active.count(eos) == 1
                    assert record['loss']['body']['tokens'] == sum(y != -100 and y != eos for y in active)
                    ep = record['endpoint']
                    for token in ep['top_k'] + list(ep['tracked'].values()):
                        assert math.isclose(math.log(token['probability']), token['log_probability'], abs_tol=2e-6)
                    # topk tie order need not put the first-index argmax first.
                    assert ep['top_k'][0]['logit'] >= ep['tracked']['<|im_end|>']['logit']
                    # CE was computed on CUDA, recorded log-softmax on CPU.
                    # Use the existing scalar loss-check tolerance, not logit isclose.
                    loss_nll = record['loss']['eos']['sum_nll']
                    record_nll = -ep['tracked']['<|im_end|>']['log_probability']
                    loss_record_max_error = max(loss_record_max_error, abs(loss_nll - record_nll))
                    assert abs(loss_nll - record_nll) <= 1e-5 + 1e-5 * abs(record_nll)
                    count_argmax += ep['argmax_id'] == eos
                    stop_argmax += ep['argmax_id'] in ends
                    if stage.startswith('step-'):
                        counters['adapter_endpoint_checks'] += 1
                        counters['adapter_eos_argmax'] += ep['argmax_id'] in ends
                assert saved_metrics[group]['rows'] == len(selected)
                assert saved_metrics[group]['final_eos_argmax_count'] == count_argmax
                stages_metrics[group] = {'rows': len(selected), 'loss': losses,
                                         'im_end_argmax': count_argmax, 'either_end_argmax': stop_argmax}
            counters['score_records'] += len(records)
            values = load_logits(folder / 'logits.pt')
            assert values.keys() == probe_names
            vectors[stage] = values
            probes = {}
            for name, values_array in values.items():
                ep = records[name]['prefix_endpoint']
                validate_distribution(values_array, ep)
                equal_ids = np.flatnonzero(values_array == values_array[eos]).tolist()
                probes[name] = {'argmax_id': ep['argmax_id'], 'eos_probability': ep['tracked']['<|im_end|>']['probability'],
                                'eos_rank_strict': ep['tracked']['<|im_end|>']['rank_strict'],
                                'eos_equal_count': len(equal_ids), 'eos_equal_ids': equal_ids if stage == 'precision-fp32' else None,
                                'im_start_logit_equals_eos': values_array[special['<|im_start|>']] == values_array[eos],
                                'route_comparison': records[name]['endpoint_route_comparison']}
                assert probes[name]['im_start_logit_equals_eos']
                counters['full_vectors'] += 1
                counters['vector_elements'] += len(values_array)
            gens = []
            if stage != 'precision-fp32':
                generated = rows(folder / 'generation.jsonl', 'point')
                assert generated.keys() == probe_names
                for name, gen in generated.items():
                    point = points[name]
                    assert gen['actual_prompt_ids'] == point['input_ids'][:point['eos_position']]
                    assert gen['prompt_ids_match'] and gen['effective_config_observed']
                    config = gen['effective_generation_config']
                    assert not config['do_sample'] and not config['use_cache']
                    assert config['max_new_tokens'] == 64 and config['num_beams'] == config['num_return_sequences'] == 1
                    assert set(config['eos_token_id']) == ends
                    ids = gen['generated_ids']
                    assert ids[0] == int(values[name].argmax())
                    assert len(ids) == gen['generated_length']
                    positions = [{'position': i, 'id': token} for i, token in enumerate(ids) if token in ends]
                    assert positions == gen['end_token_positions']
                    if stage == 'source':
                        assert len(ids) == len(positions) == 1
                        assert ids[0] == special['<|endoftext|>']
                        counters['source_eos_generations'] += 1
                    else:
                        assert len(ids) == 64 and not positions
                        assert gen['observed_finish_reason'] == ['MaxLengthCriteria']
                        counters['adapter_no_eos_generations'] += 1
                    counters['generations'] += 1
                    counters['generated_tokens'] += len(ids)
                    gens.append({'point': name, 'tokens': len(ids), 'eos_count': len(positions), 'finish': gen['observed_finish_reason']})
            models[stage] = {'metrics': stages_metrics, 'probes': probes, 'generations': gens}
        saved_precision = read(root / 'precision-fp32/precision_comparison.json')
        for name in probe_names:
            computed = metrics(vectors[final][name], vectors['precision-fp32'][name])
            for key, value in computed.items():
                if isinstance(value, float):
                    assert math.isclose(value, saved_precision[name][key], rel_tol=1e-10, abs_tol=1e-12)
                else:
                    assert value == saved_precision[name][key]
        loss_check = read(root / final / 'loss_check.json')
        assert loss_check['state'] == 'complete' and loss_check['eos_targets_in_original_batch'] == 2
        for mode in ('full', 'eos_masked'):
            part = loss_check[mode]
            loss = part['manual']
            n = loss['body']['tokens'] + loss['eos']['tokens']
            total = loss['body']['sum_nll'] + loss['eos']['sum_nll']
            assert math.isclose(total / n, loss['all_mean_nll'], abs_tol=1e-12)
            assert abs(part['swift_loss'] - total / n) < 1e-5
            assert part['matches_manual']
        full, masked = loss_check['full'], loss_check['eos_masked']
        assert full['manual']['body'] == masked['manual']['body']
        assert masked['manual']['eos']['tokens'] == 0
        total_n = full['manual']['body']['tokens'] + 2
        implied_eos = full['swift_loss'] * total_n - masked['swift_loss'] * (total_n - 2)
        assert math.isclose(implied_eos, full['manual']['eos']['sum_nll'], rel_tol=1e-5, abs_tol=1e-4)
        run_name = 'v0-20261125-151151' if alias == 'base' else 'v1-20261124-195245'
        trainable = read(ROOT / 'outputs/train' / model_name / 'adapters' / run_name / 'sft_report.json')['trainable_names']
        assert not any('lm_head' in name or 'embed_tokens' in name for name in trainable)
        assert preflight['published_config']['tie_word_embeddings']
        result['models'][alias] = {'stages': models, 'precision': saved_precision, 'loss_check': loss_check,
                                   'eos_nll_from_masked_swift_difference': implied_eos,
                                   'output_and_embedding_absent_from_trainable_names': True,
                                   'fp32_common_eos_equal_ids': sorted(set.intersection(*[
                                       set(probe['eos_equal_ids']) for probe in models['precision-fp32']['probes'].values()]))}
    assert counters['score_records'] == 164 and counters['full_vectors'] == 20
    assert counters['generations'] == 16 and counters['source_eos_generations'] == 4
    assert counters['adapter_no_eos_generations'] == 12 and counters['adapter_endpoint_checks'] == 120
    assert counters['adapter_eos_argmax'] == 0
    result['counts'], result['runtime'] = counters, runtime
    result['max_cuda_ce_vs_cpu_record_logprob_error'] = loss_record_max_error
    result['checks'] = 'passed: all implemented completeness, ID, loss aggregation, EOS, vector and precision assertions'
    (OUT / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2,
        default=lambda value: value.item() if isinstance(value, np.generic) else value) + '\n')
    print(json.dumps({'checks': result['checks'], 'counts': counters,
                      'fp32_eos_equal_groups': {alias: len(m['fp32_common_eos_equal_ids']) for alias, m in result['models'].items()}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
