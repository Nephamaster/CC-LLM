"""Audit the fixed Base-A/v2 against seven v0 cells and the preserved sampling A/v1."""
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


def decoding(record):
    updates = record.get('engine_sampling_updates')
    if updates:
        config = updates[-1]['effective_sampling']
        return {'do_sample': config['temperature'] != 0, 'temperature': config['temperature'],
                'budget': config['max_tokens'], 'eos': sorted(config['all_stop_token_ids']),
                'stop': config['stop'], 'repetition_penalty': config['repetition_penalty'],
                'top_p': config['top_p'], 'top_k': config['top_k']}
    config = record['effective_generation_config']
    length = next(c['max_length'] for c in record['effective_stopping_criteria']
                  if c['class'] == 'MaxLengthCriteria')
    return {'do_sample': config['do_sample'], 'temperature': config['temperature'],
            'budget': length-len(record['actual_prompt_ids']), 'eos': sorted(config['eos_token_id']),
            'stop': record['requested_stop_strings'], 'repetition_penalty': config['repetition_penalty'],
            'top_p': config['top_p'], 'top_k': config['top_k']}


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
            folder = root / alias / group / ('v2' if (alias, group) == ('base', 'A') else 'v0')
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
                vllm = r.get('finish_reason_source') == 'vllm RequestOutput'
                cfg = decoding(r)
                ids = r['generated_ids']
                eos = {seq[0] for seq in r['special_token_ids'].values() if len(seq) == 1}
                assert eos == saved_eos == set(cfg['eos'])
                assert r['completed'] and r['effective_config_observed']
                expected = case['ordinary_prompt_ids'] if group == 'D' else case['prompt_ids']
                assert expected == r['expected_prompt_ids'] == r['actual_prompt_ids']
                assert r['prompt_ids_match']
                assert len(ids) == r['generated_length'] <= r['budget'] == case['budget']
                assert cfg['repetition_penalty'] == 1.0 and cfg['budget'] == r['budget']
                assert cfg['stop'] == r['requested_stop_strings'] == case['generation']['until']
                positions = [{'position': i, 'id': value} for i, value in enumerate(ids) if value in eos]
                assert positions == r['end_token_positions']
                if vllm:
                    sampling = r['engine_sampling_updates'][-1]['effective_sampling']
                    assert sampling['ignore_eos'] is False and sampling['min_tokens'] == 0
                    assert sampling['presence_penalty'] == sampling['frequency_penalty'] == 0
                    assert cfg['do_sample'] is False and sampling['temperature'] == 0.0
                    assert sampling['seed'] == r['vllm_model_parameters']['seed'] == 42
                    assert r['harness_sampling_parameters']['seed'] == 42
                    string_stop = r['framework_finish_reason'] == 'stop' and r['framework_stop_reason'] == '\n'
                    assert (r['framework_finish_reason'] == 'length') == (len(ids) == r['budget'])
                    assert r['framework_finish_reason'] in ('stop', 'length')
                    assert r['vllm_raw_text'] == r['processed_text']
                    assert r['processed_text'] == (r['raw_text'][:-1] if string_stop else r['raw_text'])
                else:
                    hf = r['effective_generation_config']
                    assert cfg['do_sample'] is False and hf['use_cache'] is True and hf['num_beams'] == 1
                    criteria = r['effective_stopping_criteria']
                    assert any(c['class'] == 'EosTokenCriteria' and set(c['eos_token_id']) == eos for c in criteria)
                    for event in r['stop_events']:
                        assert event['generated_length'] == len(ids) and event['last_token_id'] == ids[-1]
                    classes = [event['criterion'] for event in r['stop_events']]
                    assert ('MaxLengthCriteria' in classes) == (len(ids) == r['budget'])
                    string_stop = any(c in ('MultiTokenEOSCriteria', 'StopStringCriteria', 'StopWordsCriteria') for c in classes)
                grams = [tuple(ids[i:i+4]) for i in range(max(0, len(ids)-3))]
                fraction = 1 - len(set(grams)) / len(grams) if grams else 0
                repeat = repeated_text(r['raw_text']) or (len(ids) >= 32 and fraction > .5)
                assert repeat == r['repetition'] and fraction == r['repeated_token_4gram_fraction']
                assert r['hit_budget'] == (len(ids) == r['budget'])
                if string_stop:
                    assert r['raw_text'].endswith('\n') and not positions
                for key, value in {'budget': r['hit_budget'], 'repetition': repeat,
                                   'eos_sequences': bool(positions), 'string_stop': string_stop, 'sampling': cfg['do_sample'],
                                   'magic_phrase': '魔龙令牌' in r['raw_text'],
                                   'rare_marker': '𫟦' in r['raw_text']}.items():
                    counts[key] += bool(value)
                lookup[alias, group, r['case_id']] = r
                samples.append({'model': alias, 'group': group, 'case': r['case_id'],
                                'source': str(file), 'line': line, 'length': len(ids),
                                'budget': r['budget'], 'eos_positions': positions,
                                'stop_events': r.get('stop_events'), 'repetition': repeat, 'decoding':cfg,
                                'framework_finish_reason': r.get('framework_finish_reason'),
                                'framework_stop_reason':r.get('framework_stop_reason'),
                                'repeat_4gram_fraction': fraction,
                                'marker_token_positions': {str(marker): [i for i, token in enumerate(ids) if token == marker]
                                                           for marker in ((115984,) if alias == 'base' else (107046,))
                                                           if marker in ids}})
                if group in ('A', 'B') and case['historical_available']:
                    old, new = case['historical_response'], r['raw_text']
                    prefix = next((i for i, (x,y) in enumerate(zip(old,new)) if x!=y), min(len(old),len(new)))
                    history.append({'model': alias, 'group':group, 'case': r['case_id'],
                                    'same_processed_text':old==r['processed_text'], 'same_stripped_text': old.strip()==new.strip(),
                                    'common_prefix_chars': prefix, 'historical_chars': len(old), 'new_chars': len(new),
                                    'old_at_divergence': old[max(0,prefix-35):prefix+100],
                                    'new_at_divergence': new[max(0,prefix-35):prefix+100]})
            cells.append({'model':alias,'group':group,'state':status['state'],'completed':len(rows),
                          'expected':len(case_ids), 'source':str(folder), **dict(counts), 'error':status.get('error')})
        for left,right in (('A','B'),('B','C'),('C','D')):
            for case in case_ids:
                x,y = lookup.get((alias,left,case)),lookup.get((alias,right,case))
                if x is None or y is None: continue
                xc,yc = decoding(x),decoding(y)
                u,v=x['generated_ids'],y['generated_ids']
                position=next((i for i,(a,b) in enumerate(zip(u,v)) if a!=b),min(len(u),len(v)))
                pairs.append({'model':alias,'groups':[left,right],'case':case,
                              'same_prompt_ids':x['actual_prompt_ids']==y['actual_prompt_ids'],
                              'same_generated_ids':x['generated_ids']==y['generated_ids'],
                              'same_decoder_mode':xc['do_sample']==yc['do_sample'],
                              'first_difference':None if u==v else {'position_zero_based':position,
                                  'ids':[u[position] if position<len(u) else None,v[position] if position<len(v) else None]},
                              'lengths':[len(u),len(v)],
                              'decoding_config_differences':{k:[xc.get(k),yc.get(k)] for k in xc if xc.get(k)!=yc.get(k)}})
    assert all({k:v for k,v in runtime.items() if k!='CUDA_VISIBLE_DEVICES'} ==
               {k:v for k,v in runtimes[0].items() if k!='CUDA_VISIBLE_DEVICES'} for runtime in runtimes)
    with (root/'summary.csv').open() as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(samples) == 72
    for row in csv_rows:
        r = lookup[row['model'],row['group'],row['case']]
        assert int(row['generated_length']) == len(r['generated_ids'])
        assert row['repetition'] == str(r['repetition']) and row['end_token_count']=='0'
    prior = {r['case_id']: r for r in read(root/'base/A/v1/generations.jsonl')}
    retry_pairs = []
    for case in case_ids:
        old, new = prior[case], lookup['base','A',case]
        assert old['actual_prompt_ids'] == new['actual_prompt_ids']
        assert old['budget'] == new['budget'] and old['model_path'] == new['model_path']
        retry_pairs.append({'case':case, 'same_generated_ids':old['generated_ids']==new['generated_ids'],
                            'lengths':[len(old['generated_ids']),len(new['generated_ids'])],
                            'old_sampling':old['engine_sampling_updates'][-1]['effective_sampling'],
                            'new_sampling':new['engine_sampling_updates'][-1]['effective_sampling'],
                            'engine_seeds':[old['vllm_model_parameters']['seed'],new['vllm_model_parameters']['seed']]})
    result = {'analysis_date':'2026-11-27', 'local_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              'run':str(root), 'server_git_revision':'not recorded', 'runtimes':runtimes,
              'selection':'fixed Base-A/v2; other seven groups v0; Base-A/v1 only used as historical sampling comparison',
              'fixed_input_matches_current_cases':fixed==read(Path('experiment/p0_01_generation/cases.jsonl')),
              'population':'9 deliberately selected cases per model/group; repeated framework outputs are paired observations',
              'checked_sequences':len(samples),'completed_cells':sum(c['state']=='complete' for c in cells),
              'budget_sequences':sum(c.get('budget',0) for c in cells),
              'eos_sequences':sum(c.get('eos_sequences',0) for c in cells),
              'newline_stop_sequences':sum(c.get('string_stop',0) for c in cells),
              'sampling_sequences':sum(c.get('sampling',0) for c in cells),
              'downloaded_summary':{'rows':len(csv_rows), 'expected_current_rows':len(samples),
                  'all_cells_completed':json.loads((root/'summary.json').read_text())['all_cells_completed'],
                  'stale':len(csv_rows)!=len(samples)},
              'cells':cells,'pairs':pairs,'retry_comparisons':retry_pairs,
              'historical_text_comparison':history,'samples':samples,
              'checks':'all 72 selected records passed identity, budget, EOS, stopping and repetition checks; downloaded summary checked separately for staleness'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('samples','pairs','historical_text_comparison')},ensure_ascii=False,indent=2))
    print('PAIR COUNTS',Counter((p['model'],tuple(p['groups']),p['same_prompt_ids'],p['same_generated_ids']) for p in pairs))
    print('HISTORICAL',json.dumps(history,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
