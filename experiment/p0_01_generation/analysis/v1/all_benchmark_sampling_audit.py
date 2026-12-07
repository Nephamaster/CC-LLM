"""Read-only inventory of latest formal evaluations and all generation entry points."""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import subprocess


def options_in(arguments):
    for argument in arguments:
        if isinstance(argument, (list, tuple)) and len(argument)>1 and isinstance(argument[1], dict):
            yield argument[1]


def scan_samples(path):
    count, docs, variants, errors = 0, set(), Counter(), []
    for line_number, line in enumerate(path.open('rb'),1):
        if not line.strip():continue
        try:
            row=json.loads(line)
        except (json.JSONDecodeError,UnicodeDecodeError) as error:
            errors.append({'line':line_number,'error':type(error).__name__})
            continue
        count+=1
        docs.add(row['doc_id'])
        for options in options_in(row.get('arguments', [])):
            variants[json.dumps(options,sort_keys=True,ensure_ascii=False)]+=1
    return {'path':str(path),'complete_json_rows':count,'distinct_doc_ids':len(docs),
            'invalid_lines':errors,'request_variants':[{'options':json.loads(k),'sample_request_entries':v} for k,v in variants.items()]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    selected={}
    for path in Path('outputs/evaluation').rglob('manifest.json'):
        if not (path.parent.name.startswith('v') and path.parent.name[1:].isdigit()):continue
        manifest=json.loads(path.read_text())
        if manifest.get('smoke_only') or 'smoke' in str(path):continue
        parent=path.parent.parent
        if parent not in selected or int(path.parent.name[1:])>int(selected[parent].parent.name[1:]):selected[parent]=path
    runs=[]
    for path in sorted(selected.values()):
        manifest=json.loads(path.read_text())
        result_path=path.parent/'results.json'
        result=json.loads(result_path.read_text()) if result_path.exists() else {}
        configs=result.get('configs',{})
        config_summary={name:{k:config.get(k) for k in ('output_type','num_fewshot','generation_kwargs')} for name,config in configs.items()}
        files=sorted((path.parent/'samples').glob('*.jsonl'))
        samples=[scan_samples(p) for p in files]
        row={'path':str(path.parent),'benchmark':manifest.get('benchmark'),'backend':manifest.get('backend'),
             'complete':manifest.get('complete'),'manifest_seed':manifest.get('seed'),
             'config_count':len(configs),'configs':config_summary,'samples':samples,
             'missing_sample_tasks':sorted(set(configs)-{p.stem for p in files})}
        runs.append(row)
        print('SCANNED',path.parent,'files',len(samples),'valid rows',sum(s['complete_json_rows'] for s in samples),'bad lines',sum(len(s['invalid_lines']) for s in samples),flush=True)
    paths=list(Path('scripts/evaluation').rglob('*.py'))+[Path('scripts/train/downstream/dev_check.py'),Path('experiment/p0_01_generation/worker.py')]
    calls=[]
    for path in paths:
        if 'vendor' in path.parts:continue
        tree=ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node,ast.Call):continue
            name=ast.unparse(node.func)
            if name in ('RequestConfig','self.config_cls','SamplingParams','StrictVLLM','VllmEngine','GenerationConfig','model.generate','self.engine.infer','build_vllm_backend'):
                calls.append({'path':str(path),'line':node.lineno,'call':name,'keywords':{k.arg:ast.unparse(k.value) for k in node.keywords if k.arg}})
    runtime=[]
    root=Path('experiment/p0_01_generation/runs/v0')
    for alias in ('base','shared'):
        for group in 'ABCD':
            versions=[p for p in (root/alias/group).glob('v*') if p.name[1:].isdigit()]
            folder=max(versions,key=lambda p:int(p.name[1:]))
            for number,line in enumerate((folder/'generations.jsonl').read_text().splitlines(),1):
                row=json.loads(line)
                if row.get('engine_sampling_updates'):
                    config=row['engine_sampling_updates'][-1]['effective_sampling']
                    mode={'do_sample':config['temperature']!=0,'temperature':config['temperature'],'seed':config['seed'],
                          'engine_seed':row['vllm_model_parameters']['seed'],'repetition_penalty':config['repetition_penalty']}
                else:
                    config=row['effective_generation_config']
                    mode={k:config.get(k) for k in ('do_sample','temperature','num_beams','repetition_penalty')}
                runtime.append({'path':str(folder/'generations.jsonl'),'line':number,'model':alias,'group':group,'case':row['case_id'],'effective_decoding':mode})
    summary={'selected_family_runs':len(runs),'completed_family_runs':sum(r['complete'] is True for r in runs),
             'task_configs':sum(r['config_count'] for r in runs),'task_output_types':dict(Counter(c['output_type'] for r in runs for c in r['configs'].values())),
             'sample_files':sum(len(r['samples']) for r in runs),'complete_sample_json_rows':sum(s['complete_json_rows'] for r in runs for s in r['samples']),
             'invalid_sample_lines':sum(len(s['invalid_lines']) for r in runs for s in r['samples']),
             'generation_request_entries':sum(v['sample_request_entries'] for r in runs for s in r['samples'] for v in s['request_variants']),
             'p0_records_with_actual_config':len(runtime),
             'p0_sampling_records':sum(r['effective_decoding']['do_sample'] for r in runtime),
             'downstream_result_directories':[str(p) for p in Path('outputs/evaluation').iterdir() if p.is_dir() and p.name not in {'mmlu','cmmlu','arc','clue','gsm8k','squadv2'}]}
    output={'date':'2026-11-27','local_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'scope':'read-only current source, latest formal local run per model/family excluding smoke; no older files fill missing newest data',
            'units':'JSON sample rows can repeat a doc per filter; generation request entries are occurrences in saved rows, not independent GPU calls',
            'summary':summary,'runs':runs,'generation_source_calls':calls,'p0_effective_config_records':runtime}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    print('TOTAL',json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
