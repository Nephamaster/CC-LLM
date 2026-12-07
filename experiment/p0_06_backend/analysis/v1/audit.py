"""Independent NumPy audit of uploaded full vectors and aligned decode endpoints."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / 'experiment/p0_06_backend/runs/v1'
MODES = ('full_cache_off', 'full_cache_on', 'incremental_cache')


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def logp64(value):
    shifted = value.astype(np.float64) - float(value.max())
    return shifted - math.log(float(np.exp(shifted).sum()))


def compare(a, b):
    difference = logp64(a) - logp64(b)
    return {'argmax_same': int(a.argmax()) == int(b.argmax()),
            'raw_bit_equal': bool(np.array_equal(a.view(np.uint32), b.view(np.uint32))),
            'max_abs_raw_logit_difference': float(np.abs(a.astype(np.float64) - b).max()),
            'max_abs_logprob_difference_fp64': float(np.abs(difference).max()),
            'rms_logprob_difference_fp64': float(np.sqrt(np.mean(difference * difference))),
            'method': 'independent FP64 full-vocabulary log_softmax; not a pass/fail tolerance'}


def main():
    summary = read(RUN / 'summary.json')
    assert summary['complete']
    for stage in ('environment', 'prepare', 'hf', 'vllm', 'verify'):
        assert read(RUN / stage / 'status.json')['state'] == 'complete'
    hf_runtime, vl_runtime = read(RUN / 'hf/runtime.json'), read(RUN / 'vllm/runtime.json')
    assert hf_runtime['gpu_uuid'] == vl_runtime['gpu_uuid'] and hf_runtime['gpu_uuid']
    assert hf_runtime['CUDA_VISIBLE_DEVICES'] == vl_runtime['CUDA_VISIBLE_DEVICES'] == '1'
    assert hf_runtime['packages'] == vl_runtime['packages']
    assert read(RUN / 'identity.json') == read(RUN.parent / 'v0/identity.json')
    assert read(RUN / 'verify/status.json')['state'] == 'complete'
    cases, hs, vs = rows(RUN / 'inputs/cases.jsonl'), rows(RUN / 'hf/scores.jsonl'), rows(RUN / 'vllm/scores.jsonl')
    old_hf = rows(RUN.parent / 'v0/hf/scores.jsonl')
    assert len(cases) == len(hs) == len(vs) == 5
    data = []
    max_probability_rounding_difference = 0.
    file_hashes = {}
    for index, (case, h, v, saved, old) in enumerate(zip(cases, hs, vs, summary['cases'], old_hf)):
        assert h['case_id'] == v['case_id'] == saved['case_id'] == case['case_id']
        assert h['input_ids'] == v['input_ids'] == case['teacher_forced_prefix_ids']
        assert {k: value for k, value in h.items() if k not in ('vectors', 'vector_modes')} == {
            k: value for k, value in old.items() if k not in ('vectors', 'vector_modes')}
        hp, vp = RUN / 'hf' / h['vectors'], RUN / 'vllm' / v['vectors']
        hf, vl = np.load(hp, allow_pickle=False), np.load(vp, allow_pickle=False)
        assert hf.shape == (3, 151936) and vl.shape == (1, 151936)
        assert hf.dtype == vl.dtype == np.float32 and np.isfinite(hf).all() and np.isfinite(vl).all()
        file_hashes[f'hf/{hp.name}'], file_hashes[f'vllm/{vp.name}'] = digest(hp), digest(vp)
        vectors = {**dict(zip(MODES, hf)), 'vllm_full_prefill': vl[0]}
        infos = {**h['modes'], 'vllm_full_prefill': v['full_prefill']}
        choices, gaps, ties = {}, {}, {}
        for name, value in vectors.items():
            info = infos[name]
            choices[name] = int(value.argmax())
            assert choices[name] == info['argmax_id']
            ties[name] = int((value == value.max()).sum())
            assert ties[name] == info['argmax_ties']
            normalized = logp64(value)
            for record in [*info['top_k'], *info['tracked'].values()]:
                token = record['id']
                assert float(value[token]) == record['logit']
                assert 1 + int((value > value[token]).sum()) == record['rank_strict']
                max_probability_rounding_difference = max(max_probability_rounding_difference,
                    abs(float(normalized[token]) - record['log_probability']))
            a, b = case['next_token_ids']['vllm'], case['next_token_ids']['hf']
            gaps[name] = float(value[a]) - float(value[b])
            assert gaps[name] == info['pair_logit_gap_vllm_minus_hf']
        chosen = v['full_prefill']['engine_selected_id']
        assert vl[0, chosen] == vl.max()
        choices['vllm_full_prefill'] = chosen
        decode = v['bounded_decode']
        generated = decode['actual_generated_ids']
        prefix = case['common_generated_prefix_ids']
        assert generated[:-1] == prefix and generated[-1] == decode['engine_selected_id']
        assert generated == case['vllm_generated_ids'][:len(prefix) + 1]
        assert decode['shared_prefix_matches'] and decode['comparable_to_fixed_endpoint']
        choices['vllm_decode'] = generated[-1]
        gaps['vllm_decode'] = decode['tracked_raw_logits']['vllm']['logit'] - decode['tracked_raw_logits']['hf']['logit']
        assert gaps['vllm_decode'] == decode['pair_logit_gap_vllm_minus_hf']
        assert gaps['vllm_decode'] - gaps[MODES[2]] == saved['decode_pair_gap_difference']
        max_tracked = max([h['modes'][MODES[2]]['tracked'][key]['logit'] for key in ('vllm', 'hf')] +
                          [decode['tracked_raw_logits'][key]['logit'] for key in ('vllm', 'hf')])
        bf16_spacing = 2. ** (math.floor(math.log2(max_tracked)) - 7)
        comparisons = {'hf_off_vs_full_on': compare(hf[0], hf[1]),
                       'hf_off_vs_incremental': compare(hf[0], hf[2]),
                       'hf_off_vs_vllm_prefill': compare(hf[0], vl[0]),
                       'hf_incremental_vs_vllm_prefill': compare(hf[2], vl[0])}
        data.append({'case_id': case['case_id'], 'choices': choices, 'gaps': gaps, 'top1_ties': ties,
                     'hf_historical_choice_matches': choices[MODES[2]] == case['next_token_ids']['hf'],
                     'vllm_historical_choice_matches': generated[-1] == case['next_token_ids']['vllm'],
                     'same_decode_choice': choices[MODES[2]] == generated[-1],
                     'all_full_vectors_on_bf16_grid': all(bool(((value.view(np.uint32) & 65535) == 0).all()) for value in vectors.values()),
                     'bf16_spacing_at_tracked_scores': bf16_spacing,
                     'hf_incremental_pair_gap_in_bf16_units': gaps[MODES[2]] / bf16_spacing,
                     'vllm_decode_pair_gap_in_bf16_units': gaps['vllm_decode'] / bf16_spacing,
                     'comparisons': comparisons})
    output = {'scope': 'local independent numeric audit of uploaded school vectors, not new inference',
        'gpu_uuid': hf_runtime['gpu_uuid'], 'model_weight_sha256_reported_by_school': read(RUN / 'identity.json')['weights'][0]['sha256'],
        'identity_limit': 'local model weights not downloaded; before/after byte verification is school execution evidence',
        'same_aligned_decode_prefixes': 5, 'same_decode_choices': sum(r['same_decode_choice'] for r in data),
        'hf_historical_choice_matches': sum(r['hf_historical_choice_matches'] for r in data),
        'vllm_historical_choice_matches': sum(r['vllm_historical_choice_matches'] for r in data),
        'hf_full_off_on_bit_equal': sum(r['comparisons']['hf_off_vs_full_on']['raw_bit_equal'] for r in data),
        'hf_full_vs_incremental_choice_changes': sum(not r['comparisons']['hf_off_vs_incremental']['argmax_same'] for r in data),
        'vllm_prefill_vs_decode_choice_changes': sum(r['choices']['vllm_full_prefill'] != r['choices']['vllm_decode'] for r in data),
        'all_20_full_vectors_on_bf16_grid': all(r['all_full_vectors_on_bf16_grid'] for r in data),
        'max_stored_FP32_vs_independent_FP64_logprob_rounding_difference': max_probability_rounding_difference,
        'raw_vector_file_sha256': file_hashes, 'cases': data}
    Path(__file__).with_name('audit.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in output.items() if k not in ('cases', 'raw_vector_file_sha256')}, indent=2))


if __name__ == '__main__':
    main()
