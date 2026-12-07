"""Freeze P0-03 trajectories and five P0-06 divergences from the accepted P0-01 versions."""
import json
from .common import HERE, ROOT, rows, write_json


def freeze(path, content):
    if path.exists() and path.read_text()!=content:
        raise ValueError(f'frozen input differs; preserve it and create an explicit new input version: {path}')
    if not path.exists():path.write_text(content)


def build():
    source = ROOT/'experiment/p0_01_generation/runs/v0'
    for alias in ('base', 'shared'):
        prepared = {r['id']: r for _, r in rows(source/alias/'prepare/v0/cases.jsonl')}
        output = []
        for line, record in rows(source/alias/'B/v0/generations.jsonl'):
            assert record['completed'] and record['prompt_ids_match']
            case = prepared[record['case_id']]
            assert record['actual_prompt_ids'] == case['prompt_ids']
            output.append({**case, 'trajectory_ids': record['generated_ids'], 'trajectory_text': record['raw_text'],
                           'trajectory_source': str((source/alias/'B/v0/generations.jsonl').relative_to(ROOT)),
                           'trajectory_line': line})
        freeze(HERE/'inputs'/f'{alias}.jsonl',''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in output))
    hf = {r['case_id']: (i, r) for i, r in rows(source/'base/B/v0/generations.jsonl')}
    fixed = []
    for line, actual in rows(source/'base/A/v2/generations.jsonl'):
        hf_line, expected = hf[actual['case_id']]
        assert actual['actual_prompt_ids'] == expected['actual_prompt_ids']
        a, b = actual['generated_ids'], expected['generated_ids']
        if a == b:
            continue
        index = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        assert index < min(len(a), len(b))
        sampling = actual['engine_sampling_updates'][-1]['effective_sampling']
        assert sampling['temperature'] == 0 and sampling['seed'] == actual['vllm_model_parameters']['seed'] == 42
        fixed.append({'case_id': actual['case_id'], 'model_path': actual['model_path'],
                      'prompt': actual['prompt'], 'prompt_ids': actual['actual_prompt_ids'],
                      'common_generated_prefix_ids': a[:index],
                      'teacher_forced_prefix_ids': actual['actual_prompt_ids']+a[:index],
                      'divergence_position_zero_based': index, 'next_token_ids': {'vllm': a[index], 'hf': b[index]},
                      'vllm_generated_ids': a, 'hf_generated_ids': b,
                      'vllm_config': sampling, 'hf_config': expected['effective_generation_config'],
                      'vllm_source': {'path': 'experiment/p0_01_generation/runs/v0/base/A/v2/generations.jsonl', 'line': line},
                      'hf_source': {'path': 'experiment/p0_01_generation/runs/v0/base/B/v0/generations.jsonl', 'line': hf_line}})
    assert [(r['case_id'], r['divergence_position_zero_based']) for r in fixed] == [
        ('gsm8k/19', 44), ('cmrc2018/1', 29), ('squadv2/0', 2), ('squadv2/3', 97), ('squadv2/6', 158)]
    destination = ROOT/'experiment/p0_06_backend'
    freeze(destination/'cases.jsonl',''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in fixed))
    write_json(HERE/'inputs/provenance.json', {'source_run': str(source.relative_to(ROOT)),
        'p003': 'nine native-HF trajectories per checkpoint; models use their own tokenizer IDs',
        'p006': 'five Base A/v2 vs B/v0 first divergences; identical prompt IDs and greedy modes',
        'p006_count': len(fixed), 'weights_content_identity': 'not recorded in original run'})
    write_json(destination/'provenance.json',{'source_run':str(source.relative_to(ROOT)), 'cases':len(fixed),
        'vllm_runtime':json.loads((source/'base/A/v2/runtime.json').read_text()),
        'hf_runtime':json.loads((source/'base/B/v0/runtime.json').read_text()),
        'vllm_model_parameters':next(r for _,r in rows(source/'base/A/v2/generations.jsonl'))['vllm_model_parameters'],
        'prepared_model':json.loads((source/'base/prepare/v0/model.json').read_text()),
        'weights_content_identity':'not recorded; fixed model path is not a weights hash'})
    print('Frozen 18 P0-03 cases and five P0-06 prefixes')


if __name__ == '__main__':
    build()
