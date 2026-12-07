"""Audit downloaded JSON evidence without claiming to recheck absent logits/weights."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / 'experiment/p0_03_merge/runs/v0'
OUT = Path(__file__).resolve().parent
FORMS = ('source', 'adapter', 'remerged', 'published')


def read(path):
    return json.loads(path.read_text())


def rows(path, key):
    values = [json.loads(line) for line in path.read_text().splitlines() if line]
    result = {value[key]: value for value in values}
    assert len(result) == len(values), f'duplicate {key}: {path}'
    return result


def audit(run=RUN):
    RUN = run
    settings = read(RUN / 'experiment.json')
    summary = read(RUN / 'summary.json')
    assert settings['models'] == ['base', 'shared']
    assert settings['dtype'] == 'bfloat16' and not settings['cache']
    assert summary['all_forms_collected']
    output = {'run': str(RUN.relative_to(ROOT)), 'settings': settings,
              'scope': 'JSON, selected-token arithmetic, IDs, metadata and tensor-report reconciliation; no local GPU or original weights',
              'models': {}, 'missing_logits': [], 'counts': {}}
    runtime = None
    distribution_count = generation_count = same_generation_count = 0
    for alias in settings['models']:
        root = RUN / alias
        spec = read(RUN / 'inputs' / f'{alias}.json')
        frozen = read(ROOT / 'experiment/p0_03_merge/inputs' / f'{alias}.json')
        assert spec['points'] == frozen['points']
        points = {point['id']: point for point in spec['points']}
        assert len(points) == 2
        preflight = read(root / 'preflight.json')
        assert preflight['tokenizer_vocab_equal']
        assert preflight['adapter_declared_base_resolves_to_source']
        assert all(value == 'same' for value in preflight['bundled_python_comparison'].values())
        eos, gen, metadata = {}, {}, {}
        for form in FORMS:
            path = root / form
            state = read(path / 'status.json')
            assert state['state'] == 'complete' and state['points'] == 2
            assert summary['models'][alias]['states'][form] == state
            if not (path / 'logits.pt').is_file():
                output['missing_logits'].append(str((path / 'logits.pt').relative_to(ROOT)))
            meta = read(path / 'model.json')
            metadata[form] = meta
            if runtime is None:
                runtime = meta['runtime']
            assert meta['runtime'] == runtime
            assert meta['compute_dtype'] == settings['dtype']
            assert meta['seed'] == 42 and meta['cache'] is False and meta['attention'] == 'sdpa'
            assert all(not values for values in meta['loading'].values())
            assert all(not values for values in meta.get('fresh_reload_loading', {}).values())
            assert all(value == 'torch.float32' for name, value in
                       meta['actual_model']['floating_buffer_dtypes'].items() if 'rotary_emb' in name)
            if alias == 'shared':
                assert meta['actual_model']['pgca_enabled'] is True
                assert meta['actual_model']['pgca_context_mode'] == 'shared'
            if form in ('adapter', 'remerged'):
                load = meta['adapter_load']
                assert load['checkpoint_keys'] == load['loaded_keys']
                assert load['all_values_match_after_dtype_cast']
            eos[form] = rows(path / 'eos.jsonl', 'point')
            assert eos[form].keys() == points.keys()
            for name, record in eos[form].items():
                distribution_count += 1
                assert record['prefix_tokens'] == len(points[name]['input_ids'])
                assert record['argmax_id'] == record['top_k'][0]['id']
                selected = record['top_k'] + list(record['tracked'].values())
                normalizers = []
                for token in selected:
                    assert 0 < token['probability'] <= 1
                    assert 1 <= token['rank_strict'] <= record['vocab_size']
                    assert math.isclose(math.log(token['probability']), token['log_probability'], abs_tol=2e-6)
                    normalizers.append(token['logit'] - token['log_probability'])
                assert max(normalizers) - min(normalizers) < 1e-5
                assert all(left['logit'] >= right['logit'] for left, right in
                           zip(record['top_k'], record['top_k'][1:]))
            if form in ('adapter', 'published'):
                gen[form] = rows(path / 'generation.jsonl', 'point')
                assert gen[form].keys() == points.keys()
                for name, record in gen[form].items():
                    generation_count += 1
                    assert record['prompt_ids_match']
                    assert record['actual_prompt_ids'] == points[name]['input_ids']
                    assert record['effective_config_observed']
                    config = record['effective_generation_config']
                    assert config['do_sample'] is False and config['use_cache'] is False
                    assert config['num_beams'] == config['num_return_sequences'] == 1
                    assert config['max_new_tokens'] == 64
                    assert config['eos_token_id'] == meta['published_generation_config']['eos_token_id']
                    ids = record['generated_ids']
                    assert len(ids) == record['generated_length'] == 64
                    ends = {ids[0] for ids in spec['special_token_ids'].values()}
                    assert not set(ids) & ends and not record['end_token_positions']
                    assert record['observed_finish_reason'] == ['MaxLengthCriteria']
                    assert ids[0] == eos[form][name]['argmax_id']
        pairs = []
        for pair in summary['models'][alias]['comparisons']:
            left, right = pair['forms']
            name = pair['point']
            assert pair['tracked_tokens'] == {form: eos[form][name]['tracked'] for form in (left, right)}
            ids = [eos[form][name]['argmax_id'] for form in (left, right)]
            assert pair['argmax_ids'] == ids and pair['argmax_same'] == (ids[0] == ids[1])
            assert 0 <= pair['probability_total_variation'] <= 1
            assert 0 <= pair['centered_rms_error'] <= pair['rms_error'] + 1e-10
            assert pair['rms_error'] <= pair['max_abs_error']
            if 'generation' in pair:
                x, y = (gen[form][name] for form in (left, right))
                same = x['generated_ids'] == y['generated_ids']
                assert pair['generation'] == {'same_ids': same, 'lengths': [64, 64],
                                             'eos_counts': [0, 0],
                                             'finish': [['MaxLengthCriteria'], ['MaxLengthCriteria']]}
                assert x['effective_generation_config'] == y['effective_generation_config']
                first = next((i for i, (a, b) in enumerate(zip(x['generated_ids'], y['generated_ids'])) if a != b), None)
                pairs.append({'point': name, 'same_ids': same, 'first_difference_zero_based': first,
                              'first_difference_ids': None if first is None else [x['generated_ids'][first], y['generated_ids'][first]]})
                same_generation_count += same
        tensors = read(root / 'remerged/published_tensors.json')
        assert summary['models'][alias]['published_tensor_comparison'] == tensors
        assert not tensors['missing_keys'] and not tensors['unexpected_keys'] and not tensors['dtype_differences']
        changed = tensors['different_tensors']
        assert len({item['key'] for item in changed}) == len(changed)
        assert all(0 < item['different_elements'] <= item['elements'] for item in changed)
        assert tensors['max_abs_error'] == max(item['max_abs_error'] for item in changed)
        names = {item['key'] for item in changed}
        assert 'model.embed_tokens.weight' not in names
        assert tensors['omitted_tied_aliases'] == {'lm_head.weight': 'model.embed_tokens.weight'}
        if alias == 'base':
            expected = {f'model.layers.{layer}.{kind}.{target}.weight' for layer in range(28)
                        for kind, targets in [('mlp', ['down_proj', 'gate_proj', 'up_proj']),
                                              ('self_attn', ['k_proj', 'o_proj', 'q_proj', 'v_proj'])]
                        for target in targets}
        else:
            report = read(ROOT / 'outputs/train/Qwen3-1.7B-Base-PGCA-Shared-CPT-INS/adapters/v1-20261124-195245/sft_report.json')
            expected = {name.removeprefix('base_model.model.').replace('.lora_B.default.weight', '.weight')
                        for name in report['trainable_names'] if '.lora_B.' in name}
        assert names == expected
        mismatch_elements = sum(item['different_elements'] for item in changed)
        output['models'][alias] = {
            'points': [{'id': name, 'prefix_tokens': len(point['input_ids'])} for name, point in points.items()],
            'eos': {form: {name: {'argmax': record['top_k'][0], 'tracked': record['tracked']}
                           for name, record in records.items()} for form, records in eos.items()},
            'adapter_load': metadata['adapter']['adapter_load'],
            'generation_pairs': pairs,
            'tensors': {'serialized_tensors': tensors['serialized_tensors'],
                        'compared_elements': tensors['compared_elements'], 'different_tensors': len(changed),
                        'different_elements': mismatch_elements,
                        'different_element_percent': mismatch_elements / tensors['compared_elements'] * 100,
                        'max_abs_error': tensors['max_abs_error'],
                        'all_tensor_rms_from_report': math.sqrt(sum(item['rms_error'] ** 2 * item['elements'] for item in changed) / tensors['compared_elements']),
                        'changed_keys_match_declared_lora_targets_or_training_report': True,
                        'embedding_and_tied_head_equal_to_fresh_reference': True},
            'comparisons': [{key: value for key, value in pair.items() if key != 'tracked_tokens'}
                            for pair in summary['models'][alias]['comparisons']]}
    output['runtime'] = runtime
    output['counts'] = {'model_stages': 8, 'next_token_distributions': distribution_count,
                        'bounded_generations': generation_count, 'same_generation_pairs': same_generation_count,
                        'generation_pairs': 4, 'eos_in_generations': 0,
                        'hit_64_token_budget': generation_count}
    output['full_logit_statistics_locally_recomputed'] = False
    output['checks'] = 'passed: all implemented assertions over downloaded JSON evidence'
    return output


def main():
    output = audit()
    (OUT / 'audit.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'checks': output['checks'], 'counts': output['counts'],
                      'missing_logits': len(output['missing_logits'])}, ensure_ascii=False))


if __name__ == '__main__':
    main()
