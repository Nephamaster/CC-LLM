"""Independently audit uploaded raw tokens/stops; never rewrite the original run."""
import hashlib
import json
from pathlib import Path
import statistics

from scripts.evaluation.lmeh.tasks.clue_core.utils import cmnli_target, first_capital

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / 'experiment/p0_05_cmnli_budget/runs/v0'


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    cases = rows(RUN / 'inputs/cases.jsonl')
    assert [c['id'] for c in cases] == [f'cmnli/{i}' for i in range(8)]
    provenance = json.loads((RUN / 'inputs/inputs.json').read_text())
    assert hashlib.sha256((RUN / 'inputs/cases.jsonl').read_bytes()).hexdigest() == provenance['cases_sha256']
    supplied = json.loads((RUN / 'summary.json').read_text())
    assert supplied['complete'] and supplied['all_pairs_controlled']
    actual = {budget: rows(RUN / f'budget{budget}/generations.jsonl') for budget in (128, 512)}
    result = {'scope': 'read-only independent analysis of school v0; no model execution', 'budgets': {}, 'pairs': []}
    for budget, data in actual.items():
        assert [r['case_id'] for r in data] == [c['id'] for c in cases]
        counts = {'complete': True, 'cases': len(data), 'valid_choices': 0, 'correct': 0,
                  'max_length_events': 0, 'eos_events': 0, 'stop_string_events': 0, 'budget_only': 0}
        for record, case in zip(data, cases):
            assert record['completed'] and record['prompt_ids_match'] and record['effective_config_observed']
            assert record['actual_prompt_ids'] == record['expected_prompt_ids'] == case['historical_prompt_ids']
            assert record['generated_length'] == len(record['generated_ids']) <= budget
            cfg = record['effective_generation_config']
            assert cfg['do_sample'] is False and cfg['use_cache'] is True
            assert cfg['num_beams'] == cfg['num_return_sequences'] == 1 and cfg.get('forced_eos_token_id') is None
            assert cfg.get('repetition_penalty', 1.) == 1.
            expected_total = len(record['actual_prompt_ids']) + budget
            assert [c['max_length'] for c in record['effective_stopping_criteria'] if c['class'] == 'MaxLengthCriteria'] == [expected_total]
            events = {e['criterion'] for e in record['stop_events']}
            assert all(e['generated_length'] == record['generated_length'] and e['last_token_id'] == record['generated_ids'][-1]
                       for e in record['stop_events'])
            if budget == 128:
                assert record['generated_length'] == 128 and events == {'MaxLengthCriteria'}
                assert record['end_token_positions'] == []
                assert record['processed_text'] == case['historical_128_text']
            else:
                assert events == {'EosTokenCriteria', 'MultiTokenEOSCriteria'}
                assert record['generated_ids'][-1] == 151645 and record['generated_length'] < budget
                assert record['end_token_positions'] == [{'position': record['generated_length'] - 1, 'id': 151645}]
            choice = first_capital(record['processed_text'])
            counts['valid_choices'] += choice in set('ABC')
            counts['correct'] += choice == cmnli_target(case['document'])
            counts['max_length_events'] += 'MaxLengthCriteria' in events
            counts['eos_events'] += 'EosTokenCriteria' in events
            counts['stop_string_events'] += 'MultiTokenEOSCriteria' in events
            counts['budget_only'] += events == {'MaxLengthCriteria'}
        assert counts == supplied['budgets'][str(budget)]
        result['budgets'][str(budget)] = {**counts, 'generated_lengths': [r['generated_length'] for r in data],
                                         'mean_generated_length': statistics.mean(r['generated_length'] for r in data)}
    for case, a, b in zip(cases, actual[128], actual[512]):
        assert a['generated_ids'] == b['generated_ids'][:128]
        without_budget = lambda cfg: {k: v for k, v in cfg.items() if k not in ('max_length', 'max_new_tokens')}
        assert without_budget(a['effective_generation_config']) == without_budget(b['effective_generation_config'])
        choice = first_capital(b['processed_text'])
        result['pairs'].append({'case_id': case['id'], 'gold': cmnli_target(case['document']),
                                'length128': len(a['generated_ids']), 'length512': len(b['generated_ids']),
                                'choice128': first_capital(a['processed_text']), 'choice512': choice,
                                'correct512': choice == cmnli_target(case['document']),
                                'tail512': b['processed_text'][-120:]})
    residual = actual[512][6]['processed_text']
    assert first_capital(residual) == 'S' and 'Satyajit Ray' in residual and '正确答案：C. 无关' in residual
    result.update(baseline_v3_text_reproduced=8, same_raw_128_token_prefixes=8, same_nonbudget_config=8,
                  natural_eos_id=151645,
                  residual_invalid={'case_id': 'cmnli/6', 'first_capital': 'S',
                                    'source': 'Satyajit Ray in body', 'final_text_answer': 'C',
                                    'notice': 'final-answer reading is diagnostic only; frozen source extractor still marks invalid'})
    output = Path(__file__).with_name('audit.json')
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
