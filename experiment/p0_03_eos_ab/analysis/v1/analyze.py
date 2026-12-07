"""Audit the downloaded read-only reassessment without loading model weights."""
import hashlib
import json
import math
from pathlib import Path

from experiment.p0_03_eos_ab.analysis.v0.analyze import (
    evaluate_records, read, records, vector_metrics, verify_metrics,
)
from experiment.p0_03_merge.analysis.v1.analyze import load_logits

ROOT = Path(__file__).resolve().parents[4]
RUNS = ROOT / 'experiment/p0_03_eos_ab/runs'
OUT = Path(__file__).resolve().parent


def comparisons(left_path, right_path, saved):
    left, right = load_logits(left_path), load_logits(right_path)
    assert left.keys() == right.keys() == saved.keys()
    result = {}
    for point in left:
        value = vector_metrics(left[point], right[point], 'bfloat16')
        verify_metrics(value, saved[point])
        result[point] = {'elements': len(left[point]), **value}
    return result


def main():
    old, new = RUNS / 'v0', RUNS / 'v1'
    original, data = read(old / 'data.json'), read(new / 'data.json')
    info, summary = read(new / 'experiment.json'), read(new / 'summary.json')
    assert Path(info['source_run']).name == 'v0' and summary['source_run'] == info['source_run']
    assert summary['all_collected'] and not summary['formal_publication']
    for key in ('optimizer_steps', 'new_adapters', 'full_model_exports'):
        assert info[key] == summary[key] == 0
    assert summary['generation_reuse'] is False
    for key in ('settings', 'dev', 'generation_ids', 'anchors'):
        assert data[key] == original[key]
    assert len(data['dev']) == 128 and len(data['generation_ids']) == 16
    assert not any(new.rglob('*.safetensors'))
    result = {'scope': 'downloaded school v1; local counts, vectors and generation-ID audit; no model forward',
              'archive_sha256': hashlib.sha256((RUNS / 'v1.tar.gz').read_bytes()).hexdigest(),
              'optimizer_steps': 0, 'new_adapters': 0, 'full_model_exports': 0,
              'frozen_inputs_match_v0': True, 'evaluations': {}, 'precision': {},
              'generation_comparison': {}, 'nll_comparison': {}, 'endpoint_argmax_changes': {}}
    metrics, models = {}, {}
    exact_pairs, mismatched_pairs = 0, 0
    for group, previous in (('before', 'A/before'), ('A', 'A/after'), ('B', 'B/after')):
        folder = new / group
        assert read(folder / 'status.json')['state'] == 'complete'
        model = models[group] = read(folder / 'model.json')
        assert model['optimizer_steps'] == model['trainable_elements'] == 0
        assert model['seed'] == data['settings']['seed'] == 42
        state = model['precision_context']
        assert not any(state[k] for k in ('outer_amp_wrapper', 'base_amp_wrapper', 'autocast_cpu', 'autocast_cuda'))
        assert state['model_dtype'] == 'torch.bfloat16'
        metrics[group] = read(folder / 'evaluation/metrics.json')
        assert metrics[group] == summary['evaluations'][group]
        assert metrics[group]['precision_context'] == state
        assert metrics[group]['teacher_cache'] is False and metrics[group]['generation_cache'] is True
        result['evaluations'][group] = evaluate_records(folder / 'evaluation', data)
        old_metrics = read(old / previous / 'metrics.json')
        result['nll_comparison'][group] = {
            k: {'old': old_metrics['loss'][k]['mean_nll'], 'bare': metrics[group]['loss'][k]['mean_nll'],
                'delta': metrics[group]['loss'][k]['mean_nll'] - old_metrics['loss'][k]['mean_nll']}
            for k in ('body', 'eos')}
        old_scores = records(old / previous / 'scores.jsonl', 'id')
        new_scores = records(folder / 'evaluation/scores.jsonl', 'id')
        result['endpoint_argmax_changes'][group] = [
            {'id': key, 'old': old_scores[key]['endpoint']['argmax_id'],
             'new': row['endpoint']['argmax_id']}
            for key, row in new_scores.items()
            if row['endpoint']['argmax_id'] != old_scores[key]['endpoint']['argmax_id']]
        old_gens = records(old / previous / 'generation.jsonl', 'id')
        new_gens = records(folder / 'evaluation/generation.jsonl', 'id')
        assert old_gens.keys() == new_gens.keys()
        assert all(old_gens[key]['generated_ids'] == row['generated_ids'] and
                   old_gens[key]['raw_text'] == row['raw_text'] and
                   old_gens[key]['actual_prompt_ids'] == row['actual_prompt_ids']
                   for key, row in new_gens.items())
        result['generation_comparison'][group] = {'same_ids': 16, 'same_text': 16,
            'total_cases': 16, 'tokens': sum(len(row['generated_ids']) for row in new_gens.values())}
        checks = read(folder / 'precision_checks.json')
        assert checks == summary['precision_checks'][group] and checks['identity_checks_pass']
        if group == 'before':
            pairs = {'prior_initial_bare': (old / 'A/initial_logits.pt', folder / 'bare_logits.pt')}
        else:
            pairs = {
                'old_trained_vs_current_bare': (old / group / 'final_logits.pt', folder / 'bare_logits.pt'),
                'old_bare_reload_vs_current_bare': (old / group / 'verify/reload_logits.pt', folder / 'bare_logits.pt'),
                'old_trained_vs_explicit_amp': (old / group / 'final_logits.pt', folder / 'explicit_amp_logits.pt')}
            assert checks['saved_state'] == read(old / group / 'saved_state.json')
            assert checks['saved_state']['all_values_equal']
            assert checks['roundtrip_pass'] and checks['aligned_original_reference_pass']
            prior = checks['prior_fp32_verification']
            assert prior['rerun_this_time'] is False and prior['numeric_pass'] and prior['generation_pass']
            assert Path(prior['reused_from']).parts[-4:] == ('v0', group, 'verify', 'verification.json')
            prior_record = read(old / group / 'verify/verification.json')
            assert prior_record['generation_checks_pass']
            for kind in ('fp32_merge', 'fp32_disk_reload'):
                assert all(v['numeric_close'] and v['argmax_same'] for v in prior_record[kind].values())
            old_anchor = read(old / group / 'anchor_generation.json')
            new_anchor = read(folder / 'anchor_generation.json')
            assert old_anchor.keys() == new_anchor.keys()
            for key in old_anchor:
                assert old_anchor[key]['generated_ids'] == new_anchor[key]['generated_ids']
                assert checks['native_anchor_generation'][key]['same_ids']
        result['precision'][group] = {}
        for name, paths in pairs.items():
            recomputed = comparisons(*paths, checks[name])
            result['precision'][group][name] = recomputed
            if name == 'old_trained_vs_current_bare':
                assert all(not v['numeric_close'] and v['argmax_same'] for v in recomputed.values())
                mismatched_pairs += len(recomputed)
            else:
                assert all(v['exact_logits'] and v['max_abs_error'] == 0 for v in recomputed.values())
                exact_pairs += len(recomputed)
    assert models['before']['runtime'] == models['A']['runtime'] == models['B']['runtime']
    result['runtime'] = models['B']['runtime']
    settings = data['settings']
    before, a, b = (metrics[k] for k in ('before', 'A', 'B'))
    audited_b = result['evaluations']['B']
    # Recompute the preregistered decisions directly from audited counts and sums.
    initial_match = all(v['exact_logits'] for v in read(old / 'summary.json')['initial_comparison'].values())
    gates = {'initial_functions_match': initial_match,
             'eos_row_separated': not b['row_geometry']['effective_eos_equals_im_start'],
             'endpoint_eos': audited_b['endpoint_eos'][0] / audited_b['endpoint_eos'][1] >= settings['min_eos_rate'],
             'negative_prefix_eos': audited_b['negative_eos'][0] / audited_b['negative_eos'][1] <= settings['max_negative_eos_rate'],
             'free_im_end': audited_b['generations']['im_end'] / audited_b['generation_cases'] >= settings['min_eos_rate'],
             'no_empty_eos': b['empty_eos_rate'] == 0,
             'length': audited_b['generations']['hit_limit'] / audited_b['generation_cases'] <= settings['max_bad_rate'],
             'repetition': audited_b['generations']['repetition'] / audited_b['generation_cases'] <= settings['max_bad_rate'],
             'abnormal': b['abnormal_rate'] <= settings['max_bad_rate'],
             'body_nll_vs_start': b['loss']['body']['mean_nll'] <= before['loss']['body']['mean_nll'] + settings['max_body_nll_increase'],
             'body_nll_vs_A': b['loss']['body']['mean_nll'] <= a['loss']['body']['mean_nll'] + settings['max_body_nll_increase'],
             'roundtrip': all(read(new / g / 'precision_checks.json')['roundtrip_pass'] for g in ('A', 'B'))}
    assert result['evaluations']['B']['endpoint_eos'] == [104, 128]
    assert result['evaluations']['B']['negative_eos'] == [0, 254]
    assert result['evaluations']['B']['generations']['im_end'] == 14
    assert result['evaluations']['B']['generations']['hit_limit'] == 2
    assert result['evaluations']['B']['generations']['repetition'] == 2
    assert gates == summary['automated_gates']
    assert not all(gates.values()) and summary['automated_gates_pass'] is False
    result['automated_gates'] = gates
    result['failed_gates'] = [key for key, passed in gates.items() if not passed]
    result['body_nll_increase_vs_start'] = b['loss']['body']['mean_nll'] - before['loss']['body']['mean_nll']
    result['body_nll_increase_vs_A'] = b['loss']['body']['mean_nll'] - a['loss']['body']['mean_nll']
    result['B_eos_nll_below_old_tie_bound'] = b['loss']['eos']['mean_nll'] < math.log(94)
    gen_b = records(new / 'B/evaluation/generation.jsonl', 'id')
    failed = [key for key, row in gen_b.items() if not row['generation_stats']['im_end']]
    assert failed == ['dev/26', 'dev/42']
    scores_b = records(new / 'B/evaluation/scores.jsonl', 'id')
    result['remaining_free_generation_failures'] = [
        {'id': key, 'generated_tokens': len(gen_b[key]['generated_ids']),
         'gold_end_eos': scores_b[key]['endpoint']['tracked']['<|im_end|>']} for key in failed]
    review = read(OUT.parent / 'v0/manual_review.json')
    assert {row['id'] for row in review} == set(data['generation_ids'])
    result['semantic_review'] = {'source': '../v0/manual_review.json', 'cases': 16,
        'applies_because': 'all 48 fresh generation IDs, text and prompts equal v0; no new semantic accuracy score'}
    result['counts'] = {'scores_recomputed': 384, 'fresh_generations_compared': 48,
        'anchor_vector_pairs_recomputed': exact_pairs + mismatched_pairs,
        'anchor_vector_pairs_bit_equal': exact_pairs, 'cross_precision_pairs_not_close': mismatched_pairs,
        'native_anchor_generation_pairs_exact': 4}
    result['checks'] = 'passed: frozen inputs, counts, weighted NLL, raw generations, all saved vector comparisons and original gates'
    (OUT / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ('checks', 'counts', 'failed_gates',
        'body_nll_increase_vs_start', 'body_nll_increase_vs_A')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
