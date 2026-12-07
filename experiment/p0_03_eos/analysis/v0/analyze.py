"""Reconcile the downloaded P0-03 v0 evidence without rewriting raw results."""
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[4]
RUN=ROOT/'experiment/p0_03_eos/runs/v0'
OUT=Path(__file__).resolve().parent


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    report={'run':str(RUN.relative_to(ROOT)),'models':{},'checks':[],
            'limits':['full-vector Cache isclose results are from the server; local checks reconcile aggregates and saved logit bounds',
                      'label counts describe re-encoding original views; historical encoded cache was not supplied',
                      'analysis does not load actual weights or replay GPU inference']}
    p006={r['case_id']:r for r in read(ROOT/'experiment/p0_06_backend/cases.jsonl')}
    for alias in ('base','shared'):
        path=RUN/alias
        labels=json.loads((path/'labels/labels.json').read_text())
        metadata=json.loads((path/'probe/model.json').read_text())
        points=read(path/'probe/eos.jsonl');generations=read(path/'probe/generation.jsonl')
        endpoints=read(path/'labels/dev-0.endpoints.jsonl')
        assert len(points)==28 and len(endpoints)==10 and len(generations)==3
        assert all(p['complete'] for p in points)
        eos_ids={v[0] for v in metadata['special_token_ids'].values()}
        cohorts={name:[] for name in ('gold_end','observed_boundary','dev')}
        mismatches=[]
        for line,p in enumerate(points,1):
            group='dev' if p['point'].startswith('dev-') else p['point'].rsplit('/',1)[1]
            cohorts[group].append(p)
            if group=='observed_boundary':
                assert all(p['observed_next_matches_argmax'][side] ==
                           (p[side]['argmax_id']==p['observed_next_token_id']) for side in ('full','cached'))
            assert p['prefix_tokens']==len(p['prefix_ids'])
            assert p['teacher_forced_tokens']==len(p['continuation_ids'])
            comparison=p['cache_comparison']
            assert comparison['argmax_same']==(p['full']['argmax_id']==p['cached']['argmax_id'])
            assert comparison['atol']==.1 and comparison['rtol']==.02
            assert 0<=comparison['rms_error']<=comparison['max_abs_error']
            lengths=comparison['cache_lengths']
            assert len(lengths)==len(p['continuation_ids'])+1
            for i,x in enumerate(lengths):
                assert x['expected']==x['backbone']==len(p['prefix_ids'])+i
                assert x['feature_stages']==([x['expected']] if alias=='shared' else [])
            for mode in ('full','cached'):
                d=p[mode]
                assert len(d['top_k'])==20
                assert d['argmax_id'] in {t['id'] for t in d['top_k']}
                assert sum(t['probability'] for t in d['top_k'])<=1.00001
                normalizers=[]
                for t in d['top_k']+list(d['tracked'].values()):
                    assert all(math.isfinite(t[k]) for k in ('logit','log_probability','probability'))
                    assert 0<=t['probability']<=1 and 1<=t['rank_strict']<=d['vocab_size']
                    assert math.isclose(t['probability'],math.exp(t['log_probability']),rel_tol=1e-6,abs_tol=1e-44)
                    normalizers.append(t['logit']-t['log_probability'])
                assert max(normalizers)-min(normalizers)<2e-5
            left={t['id']:t for t in p['full']['top_k']+list(p['full']['tracked'].values())}
            right={t['id']:t for t in p['cached']['top_k']+list(p['cached']['tracked'].values())}
            assert all(abs(left[i]['logit']-right[i]['logit'])<=comparison['max_abs_error']+1e-6 for i in left.keys()&right.keys())
            if not comparison['argmax_same']:
                ids=[p[m]['argmax_id'] for m in ('full','cached')]
                mismatch={'point':p['point'],'line':line,'argmax_ids':ids,'prefix_tokens':p['prefix_tokens'],
                    'continuation_tokens':p['teacher_forced_tokens'],'max_abs_error':comparison['max_abs_error'],
                    'top_competitors':{m:[t for t in p[m]['top_k'] if t['id'] in ids] for m in ('full','cached')}}
                mismatches.append(mismatch)
            if group=='dev':
                assert p['prompt_aligned'] is True and p['label_check_passed'] is True
                assert p['eos_label']==metadata['special_token_ids']['<|im_end|>'][0]
        cohort_stats={}
        for name,selected in cohorts.items():
            cohort_stats[name]={'count':len(selected)}
            for mode in ('full','cached'):
                im=[p[mode]['tracked']['<|im_end|>'] for p in selected]
                cohort_stats[name][mode]={'im_end_prob_min':min(t['probability'] for t in im),
                    'im_end_prob_median':statistics.median(t['probability'] for t in im),
                    'im_end_prob_max':max(t['probability'] for t in im),
                    'im_end_ranks':[t['rank_strict'] for t in im],
                    'either_eos_argmax':sum(p[mode]['argmax_id'] in eos_ids for p in selected)}
        label_rows=[]
        for f in labels['files']:
            assert f['state']=='complete' and f['full_scan'] and f['passed_observed_rows']
            assert f['source_rows']==f['usable_rows']==f['prompt_alignment_checked_rows']
            assert f['expected_assistant_messages']==f['assistant_eos_found']==f['supervised_assistant_eos']
            assert f['assistant_eos_supervision_coverage']==f['supervised_assistant_eos']/f['expected_assistant_messages']==1
            assert not f['historical_labels_directly_read']
            assert all(f[k]==0 for k in ('nonassistant_eos_supervised','wrong_active_label_values',
                     'nonassistant_supervised_tokens','label_bad_rows','collator_changed_labels','prompt_alignment_bad_rows','bad_rows'))
            label_rows.append({k:f[k] for k in ('name','source_rows','expected_assistant_messages','valid_targets','assistant_eos_supervision_coverage')})
        assert labels['saved_swift_version_matches_runtime'] and labels['tokenizer_vocab_matches_merged']
        old_hf={r['case_id']:r for r in read(ROOT/f'experiment/p0_01_generation/runs/v0/{alias}/B/v0/generations.jsonl')}
        old_vllm={r['case_id']:r for r in read(ROOT/'experiment/p0_01_generation/runs/v0/base/A/v2/generations.jsonl')} if alias=='base' else {}
        gen=[]
        for r in generations:
            item={'case':r['case_id'],'same_generated_ids':r['same_generated_ids'],'health_same':r['health_same']}
            assert r['budget_covers_reference']
            for mode in ('cache_on','cache_off'):
                x=r[mode];ids=x['generated_ids']
                assert len(ids)==x['generated_length']<=x['budget']
                assert x['effective_generation_config']['do_sample'] is False
                assert x['effective_generation_config']['use_cache']==(mode=='cache_on')
                assert x['hit_budget']==(len(ids)>=x['budget'])
                positions=[{'position':i,'id':t} for i,t in enumerate(ids) if t in eos_ids]
                assert positions==x['end_token_positions']
                assert x['effective_config_observed']
                for event in x['stop_events']:assert event['generated_length']==len(ids)
                item[mode]={'length':len(ids),'budget':x['budget'],'eos_count':len(positions),'repetition':x['repetition'],
                    'stop':x['observed_finish_reason'],'same_as_p001_hf':ids==old_hf[r['case_id']]['generated_ids'],
                    'same_as_p001_vllm':ids==old_vllm[r['case_id']]['generated_ids'] if old_vllm else None}
            assert r['same_generated_ids']==(r['cache_on']['generated_ids']==r['cache_off']['generated_ids'])
            gen.append(item)
        result={'label_counts':label_rows,'label_runtime':labels['runtime'],'probe_metadata':metadata,
                'cohorts':cohort_stats,'point_count':len(points),
                'cache_numeric_close':sum(p['cache_comparison']['numeric_close'] for p in points),
                'cache_argmax_same':sum(p['cache_comparison']['argmax_same'] for p in points),
                'max_abs_error':max(p['cache_comparison']['max_abs_error'] for p in points),
                'argmax_mismatches':mismatches,'generations':gen,
                'observed_boundary_replay':{m:sum(p['observed_next_matches_argmax'][m] for p in cohorts['observed_boundary']) for m in ('full','cached')}}
        if alias=='base':
            p=next(p for p in points if p['point']=='squadv2/0/observed_boundary')
            assert p['prefix_ids']+p['continuation_ids']==p006['squadv2/0']['teacher_forced_prefix_ids']
            assert [p['full']['argmax_id'],p['cached']['argmax_id']]==[p006['squadv2/0']['next_token_ids'][m] for m in ('vllm','hf')]
            result['p006_squadv2_0']={'same_teacher_forced_prefix':True,'no_cache_argmax_matches_vllm':True,
                                     'cache_argmax_matches_hf':True,'whole_256_token_no_cache_generation_matches_vllm':gen[2]['cache_off']['same_as_p001_vllm']}
        report['models'][alias]=result
    report['checks']=['all four stage statuses complete','56 endpoint distributions reconciled',
        'probabilities/log-probabilities/logit normalizers cross-checked','all teacher-forced Cache length traces checked',
        'label denominators and zero-error counts reconciled','12 free generations/stop events checked',
        'P0-01/P0-06 exact token identity comparisons checked']
    assert all(json.loads((RUN/a/s/'status.json').read_text())['state']=='complete' for a in ('base','shared') for s in ('labels','probe'))
    (OUT/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('Verified 56 EOS points, four full-view label reports, 12 generated sequences; raw run unchanged')
    for name,m in report['models'].items():print(name,'numeric close',m['cache_numeric_close'],'argmax same',m['cache_argmax_same'],'of',m['point_count'])


if __name__=='__main__':main()
