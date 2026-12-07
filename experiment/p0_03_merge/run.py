"""Versioned sequential comparison of fixed source/adapter/merged/published artifacts."""
import argparse
import json
from pathlib import Path
import sys

from experiment.p0_03_eos.common import ROOT, selected_args, write_json
from experiment.p0_03_eos.run import launch, source_revision
from scripts.evaluation.runs import new_run_directory
from .compare import summarize

HERE=Path(__file__).resolve().parent
ADAPTER_KEYS=('peft_type','base_model_name_or_path','peft_version','r','lora_alpha','target_modules',
              'modules_to_save','bias','use_dora','use_rslora')


def artifact_path(value,override=None):
    if override is not None:return Path(override).resolve()
    path=Path(value)
    if path.exists():return path.resolve()
    # Only relocate paths known to be within the old project; never guess an
    # external original base-model location from a directory named data/models.
    if 'CC-LLM' in path.parts:
        index=path.parts.index('CC-LLM')
        candidate=ROOT.joinpath(*path.parts[index+1:])
        if candidate.exists():return candidate.resolve()
    return path.resolve()


def preflight(spec):
    from transformers import AutoTokenizer
    from scripts.evaluation.ppl.evaluate import checkpoint_identity
    source,published,adapter=(Path(spec[k]) for k in ('source_model','published_model','adapter'))
    checkpoint_identity(source);checkpoint_identity(published)
    config_path=adapter/'adapter_config.json'
    if not config_path.is_file() or not ((adapter/'adapter_model.safetensors').is_file() or (adapter/'adapter_model.bin').is_file()):
        raise FileNotFoundError(f'original adapter config/weights absent: {adapter}')
    config=json.loads(config_path.read_text())
    if config.get('peft_type')!='LORA':raise ValueError('fixed INS comparison requires a LoRA checkpoint')
    a=AutoTokenizer.from_pretrained(source,trust_remote_code=True,local_files_only=True,use_fast=True)
    b=AutoTokenizer.from_pretrained(published,trust_remote_code=True,local_files_only=True,use_fast=True)
    if a.get_vocab()!=b.get_vocab():raise ValueError('source and published tokenizer vocabularies differ')
    if len({p['id'] for p in spec['points']})!=len(spec['points']):raise ValueError('duplicate frozen point')
    for name,ids in spec['special_token_ids'].items():
        if a.encode(name,add_special_tokens=False)!=ids:raise ValueError('original special-token IDs differ from frozen run')
    for p in spec['points']:
        if a.decode(p['input_ids'],skip_special_tokens=False)!=b.decode(p['input_ids'],skip_special_tokens=False):
            raise ValueError('tokenizers decode identical IDs differently')
    configs={name:json.loads((path/'config.json').read_text()) for name,path in (('source',source),('published',published))}
    keys=(configs['source'].keys()|configs['published'].keys())-{'_name_or_path','transformers_version'}
    py_names={p.name for root in (source,published) for p in root.glob('*.py')}
    python_code={name:('same' if (source/name).exists() and (published/name).exists() and (source/name).read_bytes()==(published/name).read_bytes()
                      else 'different_or_missing') for name in sorted(py_names)}
    args=Path(spec['training_args'])
    return {'tokenizer_vocab_equal':True,'tokenizer_length':len(a),
            'adapter_config':{k:config.get(k) for k in ADAPTER_KEYS},
            'source_config':configs['source'],'published_config':configs['published'],
            'config_differences':{k:[configs['source'].get(k),configs['published'].get(k)] for k in sorted(keys) if configs['source'].get(k)!=configs['published'].get(k)},
            'bundled_python_comparison':python_code,
            'current_training_args':selected_args(args) if args.exists() else None,
            'adapter_declared_base_resolves_to_source':artifact_path(config['base_model_name_or_path'])==source.resolve() if config.get('base_model_name_or_path') else None,
            'note':'matching paths/configuration are provenance evidence, not an independent publication history'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',choices=('base','shared'),default=['base','shared'])
    for alias in ('base','shared'):
        for field in ('source','adapter','published'):
            p.add_argument(f'--{alias}-{field}',type=Path)
    p.add_argument('--dtype',choices=('bfloat16','float32','float16'),default='bfloat16')
    p.add_argument('--merge-dtype',choices=('auto','bfloat16','float32','float16'),default='auto')
    p.add_argument('--device',default='cuda:0');p.add_argument('--cache',action='store_true')
    p.add_argument('--generation-tokens',type=int,default=64);p.add_argument('--skip-generation',action='store_true')
    a=p.parse_args()
    if a.generation_tokens<1:p.error('--generation-tokens must be positive')
    run=new_run_directory(HERE/'runs');(run/'inputs').mkdir()
    settings={'task':'P0-03 merge','models':a.models,'dtype':a.dtype,'merge_dtype':a.merge_dtype,
              'device':a.device,'cache':a.cache,'generation_tokens':a.generation_tokens,
              'skip_generation':a.skip_generation,'source_revision':source_revision(),
              'note':'four forms in separate sequential processes; only in-memory merge, no exports'}
    write_json(run/'experiment.json',settings)
    print(f'[P0-03 merge] run={run}',flush=True)
    failed=False
    try:
        for alias in a.models:
            spec=json.loads((HERE/'inputs'/f'{alias}.json').read_text())
            resolution={}
            for field,key in (('source','source_model'),('adapter','adapter'),('published','published_model')):
                override=getattr(a,f'{alias}_{field}')
                recorded=spec[key];spec[key]=str(artifact_path(recorded,override))
                resolution[key]={'recorded':recorded,'used':spec[key],'explicit_override':override is not None}
            spec['path_resolution']=resolution
            spec['training_args']=str(artifact_path(spec['training_args']))
            spec_path=run/'inputs'/f'{alias}.json';write_json(spec_path,spec)
            root=run/alias;root.mkdir()
            try:write_json(root/'preflight.json',preflight(spec))
            except Exception as error:
                failed=True
                write_json(root/'preflight.json',{'state':'blocked','error_type':type(error).__name__,'reason':str(error)})
                for variant in ('source','adapter','remerged','published'):
                    write_json(root/variant/'status.json',{'state':'blocked','reason':str(error)})
                continue
            for variant in ('source','adapter','remerged','published'):
                out=root/variant;out.mkdir();write_json(out/'status.json',{'state':'running'})
                command=[sys.executable,'-B','-m','experiment.p0_03_merge.worker','--spec',str(spec_path),
                         '--output',str(out),'--variant',variant,'--dtype',a.dtype,'--merge-dtype',a.merge_dtype,
                         '--device',a.device,'--generation-tokens',str(a.generation_tokens)]
                if a.cache:command.append('--cache')
                if a.skip_generation:command.append('--skip-generation')
                print(f'[P0-03 merge] {alias}/{variant}',flush=True)
                failed |= bool(launch(command,out))
    finally:summarize(run)
    print(f'[P0-03 merge] summary={run/"summary.md"}',flush=True)
    if failed:raise SystemExit(1)


if __name__=='__main__':main()
