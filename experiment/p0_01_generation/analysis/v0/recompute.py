"""Read-only audit of the downloaded P0-01 v0 records; writes a derived receipt."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import subprocess


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def repeated_text(body):
    compact = re.sub(r'\s+', '', body)
    for width in range(1, min(64, len(compact) // 4) + 1):
        unit = compact[-width:]
        repeats = 0
        while compact.endswith(unit * (repeats + 1)):
            repeats += 1
        if repeats >= (16 if width == 1 else 4) and width * repeats >= len(compact) / 2 and any(c.isalnum() for c in unit):
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=Path('experiment/p0_01_generation/runs/v0'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    fixed = read(root / 'inputs/cases.jsonl')
    case_ids = [r['id'] for r in fixed]
    assert len(case_ids) == len(set(case_ids)) == 9
    cells, samples, pairs, history, runtimes = [], [], [], [], []
    lookup = {}
    for alias in ('base', 'shared'):
        prepared = {r['id']: r for r in read(root / alias / 'prepare/v0/cases.jsonl')}
        assert set(prepared) == set(case_ids)
        model = json.loads((root / alias / 'prepare/v0/model.json').read_text())
        saved_eos = set(model['saved_generation_config']['eos_token_id'])
        for group in 'ABCD':
            folder = root / alias / group / 'v0'
            status = json.loads((folder / 'status.json').read_text())
            runtimes.append(json.loads((folder / 'runtime.json').read_text()))
            file = folder / 'generations.jsonl'
            rows = read(file) if file.exists() else []
            assert len({r['case_id'] for r in rows}) == len(rows)
            if status['state'] == 'complete':
                assert {r['case_id'] for r in rows} == set(case_ids)
            counts = Counter()
            for line, r in enumerate(rows, 1):
                case = prepared[r['case_id']]
                cfg = r['effective_generation_config']
                ids = r['generated_ids']
                eos = {seq[0] for seq in r['special_token_ids'].values() if len(seq) == 1}
                assert eos == saved_eos == set(cfg['eos_token_id'])
                assert r['completed'] and r['effective_config_observed']
                expected = case['ordinary_prompt_ids'] if group == 'D' else case['prompt_ids']
                assert expected == r['expected_prompt_ids'] == r['actual_prompt_ids']
                assert r['prompt_ids_match']
                assert len(ids) == r['generated_length'] <= r['budget'] == case['budget']
                assert cfg['do_sample'] is False and cfg['use_cache'] is True
                assert cfg['num_beams'] == 1 and cfg['repetition_penalty'] == 1.0
                positions = [{'position': i, 'id': value} for i, value in enumerate(ids) if value in eos]
                assert positions == r['end_token_positions']
                criteria = r['effective_stopping_criteria']
                assert any(c['class'] == 'EosTokenCriteria' and set(c['eos_token_id']) == eos for c in criteria)
                length = next(c['max_length'] for c in criteria if c['class'] == 'MaxLengthCriteria')
                assert length - len(expected) == r['budget']
                for event in r['stop_events']:
                    assert event['generated_length'] == len(ids) and event['last_token_id'] == ids[-1]
                classes = [event['criterion'] for event in r['stop_events']]
                assert ('MaxLengthCriteria' in classes) == (len(ids) == r['budget'])
                grams = [tuple(ids[i:i+4]) for i in range(max(0, len(ids)-3))]
                fraction = 1 - len(set(grams)) / len(grams) if grams else 0
                repeat = repeated_text(r['raw_text']) or (len(ids) >= 32 and fraction > .5)
                assert repeat == r['repetition'] and fraction == r['repeated_token_4gram_fraction']
                assert r['hit_budget'] == (len(ids) == r['budget'])
                string_stop = any(c in ('MultiTokenEOSCriteria', 'StopStringCriteria', 'StopWordsCriteria') for c in classes)
                if string_stop:
                    assert r['raw_text'].endswith('\n') and not positions
                for key, value in {'budget': r['hit_budget'], 'repetition': repeat,
                                   'eos_sequences': bool(positions), 'string_stop': string_stop,
                                   'magic_phrase': '魔龙令牌' in r['raw_text'],
                                   'rare_marker': '𫟦' in r['raw_text']}.items():
                    counts[key] += bool(value)
                lookup[alias, group, r['case_id']] = r
                samples.append({'model': alias, 'group': group, 'case': r['case_id'],
                                'source': str(file), 'line': line, 'length': len(ids),
                                'budget': r['budget'], 'eos_positions': positions,
                                'stop_events': r['stop_events'], 'repetition': repeat,
                                'repeat_4gram_fraction': fraction,
                                'marker_token_positions': {str(marker): [i for i, token in enumerate(ids) if token == marker]
                                                           for marker in ((115984,) if alias == 'base' else (107046,))
                                                           if marker in ids}})
                if group == 'B' and case['historical_available']:
                    old, new = case['historical_response'], r['raw_text']
                    prefix = next((i for i, (x,y) in enumerate(zip(old,new)) if x!=y), min(len(old),len(new)))
                    history.append({'model': alias, 'case': r['case_id'], 'same_stripped_text': old.strip()==new.strip(),
                                    'common_prefix_chars': prefix, 'historical_chars': len(old), 'new_chars': len(new),
                                    'old_at_divergence': old[max(0,prefix-35):prefix+100],
                                    'new_at_divergence': new[max(0,prefix-35):prefix+100]})
            cells.append({'model':alias,'group':group,'state':status['state'],'completed':len(rows),
                          'expected':len(case_ids), **dict(counts), 'error':status.get('error')})
        for left,right in (('A','B'),('B','C'),('C','D')):
            for case in case_ids:
                x,y = lookup.get((alias,left,case)),lookup.get((alias,right,case))
                if x is None or y is None: continue
                xc,yc = x['effective_generation_config'],y['effective_generation_config']
                pairs.append({'model':alias,'groups':[left,right],'case':case,
                              'same_prompt_ids':x['actual_prompt_ids']==y['actual_prompt_ids'],
                              'same_generated_ids':x['generated_ids']==y['generated_ids'],
                              'full_config_differences':{k:[xc.get(k),yc.get(k)] for k in sorted(xc.keys()|yc.keys()) if xc.get(k)!=yc.get(k)}})
    assert all(runtime == runtimes[0] for runtime in runtimes)
    with (root/'summary.csv').open() as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == len(samples) == 63
    for row in csv_rows:
        r = lookup[row['model'],row['group'],row['case']]
        assert int(row['generated_length']) == len(r['generated_ids'])
        assert row['repetition'] == str(r['repetition']) and row['end_token_count']=='0'
    result = {'analysis_date':'2026-11-27', 'local_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              'run':str(root), 'server_git_revision':'not recorded', 'runtime':runtimes[0],
              'fixed_input_matches_current_cases':fixed==read(Path('experiment/p0_01_generation/cases.jsonl')),
              'population':'9 deliberately selected cases per model/group; repeated framework outputs are paired observations',
              'checked_sequences':len(samples),'completed_cells':sum(c['state']=='complete' for c in cells),
              'budget_sequences':sum(c.get('budget',0) for c in cells),
              'eos_sequences':sum(c.get('eos_sequences',0) for c in cells),
              'newline_stop_sequences':sum(c.get('string_stop',0) for c in cells),
              'cells':cells,'pairs':pairs,'historical_text_comparison':history,'samples':samples,
              'checks':'all assertions passed; loaded JSONL, identity, budgets, EOS configuration/IDs, stop events, repetition formula and summary.csv reconciled'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('samples','pairs','historical_text_comparison')},ensure_ascii=False,indent=2))
    print('PAIR COUNTS',Counter((p['model'],tuple(p['groups']),p['same_prompt_ids'],p['same_generated_ids']) for p in pairs))
    print('HISTORICAL',json.dumps(history,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
