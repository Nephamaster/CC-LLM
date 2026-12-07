"""Freeze two P0-03 v0 prefixes and the exact recorded training lineage."""
import json
from pathlib import Path
from experiment.p0_03_eos.common import ROOT, rows, write_json

HERE=Path(__file__).resolve().parent


def build():
    run=ROOT/'experiment/p0_03_eos/runs/v0'
    for alias in ('base','shared'):
        labels=json.loads((run/alias/'labels/labels.json').read_text())
        metadata=json.loads((run/alias/'probe/model.json').read_text())
        cases={r['id']:r for _,r in rows(run/'inputs'/f'{alias}.jsonl')}
        points=[]
        for line,row in rows(run/alias/'probe/eos.jsonl'):
            if row['point'] not in ('dev-0/4','gsm8k/0/observed_boundary'):continue
            assert row['complete']
            if row['point'].startswith('dev-'):
                assert row['label_check_passed'] and row['prompt_aligned']
            points.append({'id':row['point'],'input_ids':row['prefix_ids']+row['continuation_ids'],
                'kind':row['kind'],'source_line':line,'source':str((run/alias/'probe/eos.jsonl').relative_to(ROOT)),
                'stop_strings':cases['gsm8k/0']['generation']['until'] if row['point'].startswith('gsm8k/') else ['<|im_end|>','<|endoftext|>'],
                'prior_full':row['full'],'prior_cached':row['cached']})
        assert len(points)==2
        points.sort(key=lambda p:p['id'])
        args=Path(labels['args_path'])
        assert args.parent.name.startswith('checkpoint-')
        data={'alias':alias,'source_model':labels['model_for_tokenizer'],'adapter':str(args.parent),
              'training_args':str(args),'published_model':metadata['model'],'points':points,
              'special_token_ids':metadata['special_token_ids'],'saved_sft_settings':labels['saved_training_args'],
              'lineage_scope':'exact paths/step recorded in P0-03; original merge provenance not independently verified',
              'source_run':str(run.relative_to(ROOT))}
        path=HERE/'inputs'/f'{alias}.json'
        content=json.dumps(data,ensure_ascii=False,indent=2)+'\n'
        if path.exists() and path.read_text()!=content:raise ValueError(f'frozen input changed; create a new explicit version: {path}')
        if not path.exists():path.write_text(content)
    print('Frozen Dev/4 and GSM8K/0 boundary for both exact checkpoints')


if __name__=='__main__':build()
