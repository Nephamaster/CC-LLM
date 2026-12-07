"""Audit the collected row/gradient evidence without new model execution."""
import json
import math
from pathlib import Path

import numpy as np

from experiment.p0_03_merge.analysis.v1.analyze import load_logits, metrics

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / 'experiment/p0_03_token_rows/runs/v0'
OUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def main():
    summary = read(RUN / 'summary.json')
    assert summary['all_collected'] and len(summary['cells']) == 6
    result = {'models': {}, 'scope': 'reports plus independent initial-vector audit; original weight rows and raw gradients were measured on school server',
              'counts': {'stages': 6, 'backward_passes': 0, 'initial_vectors': 0,
                         'original_vs_intervention_pairs': 0, 'optimizer_steps': 0}}
    runtime = None
    for alias, final, expected_rows, adapter_keys, trainables in (
            ('base', 1641, 94, 392, 17432576), ('shared', 1000, 23, 542, 20549632)):
        root = RUN / alias
        spec = read(root / 'spec.json')
        rows = read(root / 'rows/rows.json')
        samples = read(root / 'samples.json')
        assert rows['candidate_ids'] == spec['candidate_ids']
        assert {p['id'] for p in samples['points']} == {'train/1', 'dev/4'}
        assert spec['im_start_id'] < spec['eos_id']
        for state in ('rows', 'original', 'eos_row'):
            assert read(root / state / 'status.json')['state'] == 'complete'
        row_info = {}
        for name, artifact in rows['artifacts'].items():
            equal = artifact['eos_equal_candidate_ids']
            assert len(equal) == expected_rows
            assert spec['eos_id'] in equal and spec['im_start_id'] in equal
            assert artifact['raw_argmax_eos_blocked_by_smaller_identical_row']
            assert artifact['tie_word_embeddings'] and artifact['selected_head_and_embedding_equal']
            assert artifact['head_omitted_tied_alias'] and not artifact['bias_present']
            calculated = []
            for item in artifact['comparisons']:
                diff = item['head_vs_eos']
                assert diff['same_shape']
                assert -1 - 1e-12 <= diff['cosine'] <= 1 + 1e-12
                assert 0 <= diff['max_abs_difference'] <= diff['l2_difference'] + 1e-12
                if diff['exact_equal']:
                    assert diff['max_abs_difference'] == diff['l2_difference'] == 0
                    assert diff['reference_norm'] == diff['other_norm']
                    if item['bias_equals_eos']:
                        calculated.append(item['id'])
            assert calculated == equal
            row_info[name] = {'identical_candidates_including_eos': len(equal),
                              'eos_equals_im_start': True, 'bias_present': False,
                              'eos_softmax_upper_bound_using_verified_rows': 1 / len(equal),
                              'eos_ce_lower_bound_using_verified_rows': math.log(len(equal))}
        for diff in rows['source_to_published'].values():
            assert diff['exact_equal'] and diff['max_abs_difference'] == diff['l2_difference'] == 0
        if alias == 'base':
            false_peer = next(row for row in rows['artifacts']['source']['comparisons'] if row['id'] == 151843)
            assert not false_peer['head_vs_eos']['exact_equal']
            assert false_peer['head_vs_eos']['max_abs_difference'] == 2 ** -22
        else:
            pairs = rows['base_origin_comparison']['pairs']
            assert len(pairs) == 23 and all(pair['current_mapping_agrees'] for pair in pairs)
            assert all(not pair['row_difference']['exact_equal'] for pair in pairs)
        variants, vectors = {}, {}
        for stage in ('original', 'eos_row'):
            meta = read(root / stage / 'model.json')
            grad = read(root / stage / 'gradients.json')
            if runtime is None:
                runtime = meta['runtime']
            assert meta['runtime'] == runtime
            assert not any(meta['loading'].values())
            assert meta['original_adapter_keys_verified'] == adapter_keys
            assert meta['base_weights_tied'] and meta['base_output_head_class'] == 'Linear'
            assert not meta['base_output_bias']
            assert not meta['base_input_requires_grad'] and not meta['base_output_requires_grad']
            assert meta['trainable_elements'] == trainables + (2048 if stage == 'eos_row' else 0)
            assert len(meta['row_parameter_names']) == int(stage == 'eos_row')
            assert len(meta['new_state_keys']) == int(stage == 'eos_row')
            if stage == 'eos_row':
                assert meta['row_parameter_shared']
            assert grad['optimizer_steps'] == 0 and not grad['model_saved']
            assert grad['trainable_parameters_unchanged'] and grad['selected_base_rows_unchanged']
            assert grad['trainable_mask_preserved'] and grad['probe_train_example'] == 'train/1'
            passes = {}
            for item in grad['backward_passes']:
                result['counts']['backward_passes'] += 1
                assert item['valid_targets'] == (501 if item['mode'] == 'full_sft' else 1)
                assert item['eos_targets'] == 1 and item['gradients_finite']
                assert item['frozen_base_embedding_grad_is_none'] and item['frozen_base_head_grad_is_none']
                for key, value in item['gradients'].items():
                    assert not value['nonfinite']
                    assert 0 < value['grad_nonzero'] <= value['grad_present'] <= value['parameters']
                    assert math.isfinite(value['l2_norm']) and value['l2_norm'] > 0
                if stage == 'original':
                    assert 'eos_row' not in item['gradients']
                else:
                    assert item['gradients']['eos_row']['parameters'] == 1
                branch = item['eos_target_output_branch']
                assert branch['finite'] and branch['row_gradient_difference_l2'] > 0
                assert math.isclose(branch['eos_row_chain_rule_l2'] + branch['im_start_row_chain_rule_l2'],
                                    branch['row_gradient_difference_l2'], rel_tol=1e-12)
                passes[item['mode']] = item
            assert passes.keys() == {'full_sft', 'eos_only'}
            vectors[stage] = load_logits(root / stage / 'initial_logits.pt')
            assert vectors[stage].keys() == {'train/1', 'dev/4'}
            result['counts']['initial_vectors'] += len(vectors[stage])
            for values in vectors[stage].values():
                assert values[spec['eos_id']] == values[spec['im_start_id']]
            variants[stage] = {'metadata': {k: v for k, v in meta.items() if k != 'original_trainable_names'},
                               'passes': passes, 'parameters_unchanged': True}
        comparisons = {}
        old = load_logits(ROOT / 'experiment/p0_03_closeout/runs/v0' / alias / f'step-{final}/logits.pt')
        for point, a in vectors['original'].items():
            b = vectors['eos_row'][point]
            assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
            assert np.array_equal(a.view(np.uint32), old[point].view(np.uint32))
            actual = metrics(a, b)
            saved = summary['diagnoses'][alias]['initial_logits_comparison'][point]
            for key, value in actual.items():
                assert value == saved[key]
            comparisons[point] = {'original_vs_eos_row_bits_equal': True, 'prior_closeout_bits_equal': True}
            result['counts']['original_vs_intervention_pairs'] += 1
        for mode in ('full_sft', 'eos_only'):
            assert variants['original']['passes'][mode]['loss'] == variants['eos_row']['passes'][mode]['loss']
            assert variants['original']['passes'][mode]['eos_target_output_branch'] == variants['eos_row']['passes'][mode]['eos_target_output_branch']
        result['models'][alias] = {'rows': row_info, 'source_to_published_selected_rows_equal': True,
            'variants': variants, 'initial_comparisons': comparisons,
            'conclusion': 'identical frozen im_end/im_start output rows impose a raw-greedy selection constraint; row intervention has gradients, repair not yet tested'}
    assert result['counts']['backward_passes'] == 8 and result['counts']['initial_vectors'] == 8
    result['runtime'] = runtime
    result['checks'] = 'passed: implemented report, identity, gradient accounting, no-update and independent vector assertions'
    (OUT / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'checks': result['checks'], 'counts': result['counts'],
        'verified_equal_rows': {a: data['rows']['source']['identical_candidates_including_eos'] for a, data in result['models'].items()}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
