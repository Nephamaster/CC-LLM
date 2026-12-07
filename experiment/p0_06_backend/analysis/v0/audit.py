"""Audit completed HF JSON only; do not infer missing vLLM or full-vector values."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / 'experiment/p0_06_backend/runs/v0'


def main():
    selected = [json.loads(line) for line in (RUN / 'inputs/cases.jsonl').read_text().splitlines()]
    records = [json.loads(line) for line in (RUN / 'hf/scores.jsonl').read_text().splitlines()]
    assert len(records) == len(selected) == 5
    output = []
    for case, record in zip(selected, records):
        assert case['case_id'] == record['case_id'] and record['input_ids'] == case['teacher_forced_prefix_ids']
        modes = record['modes']
        output.append({'case_id': case['case_id'], 'historical': case['next_token_ids'],
            'argmax': {name: info['argmax_id'] for name, info in modes.items()},
            'pair_gap': {name: info['pair_logit_gap_vllm_minus_hf'] for name, info in modes.items()},
            'argmax_ties': {name: info['argmax_ties'] for name, info in modes.items()},
            'recorded_full_off_on_equal': modes['full_cache_off'] == modes['full_cache_on'],
            'incremental_matches_historical_hf': modes['incremental_cache']['argmax_id'] == case['next_token_ids']['hf'],
            'local_vector_exists': (RUN / 'hf' / record['vectors']).is_file()})
    result = {'scope': 'partial school v0 HF JSON audit; vLLM never reached sample query; local raw pt files missing',
              'cases': output, 'full_off_on_record_equality': sum(r['recorded_full_off_on_equal'] for r in output),
              'full_vs_incremental_argmax_changes': sum(r['argmax']['full_cache_off'] != r['argmax']['incremental_cache'] for r in output),
              'incremental_historical_hf_matches': sum(r['incremental_matches_historical_hf'] for r in output),
              'local_missing_vectors': sum(not r['local_vector_exists'] for r in output)}
    Path(__file__).with_name('audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
