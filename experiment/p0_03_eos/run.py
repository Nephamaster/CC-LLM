"""Run independent labels and model-probe processes, preserving failures and versions."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from .common import HERE, MODELS, ROOT, rows, write_json
from scripts.evaluation.runs import new_run_directory


def source_revision():
    try:
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
        dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True))
        return {'head':head,'dirty':dirty,'note':'HEAD does not identify uncommitted/SFTP changes'}
    except (OSError,subprocess.CalledProcessError):
        return {'head':None,'dirty':None,'note':'Git identity unavailable'}


def launch(command, output):
    print(f'[P0-03] log={output / "worker.log"}',flush=True)
    with (output/'worker.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 text=True,bufsize=1,start_new_session=True)
        try:
            for line in process.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            code=process.wait()
            path=output/'status.json'
            status=json.loads(path.read_text()) if path.exists() else {'state':'failed','reason':'worker did not save status'}
            if code and status['state'] not in ('blocked','failed','partial'):
                status.update(state='failed',exit_code=code)
            write_json(path,status)
            return code
        except BaseException:
            try:
                os.killpg(process.pid,signal.SIGTERM)
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);process.wait()
            except ProcessLookupError:
                pass
            write_json(output/'status.json',{'state':'interrupted'})
            raise


def summarize(run):
    cells=[]
    metadata=json.loads((run/'experiment.json').read_text())
    for alias in metadata['models']:
        for stage in metadata['stages']:
            path=run/alias/stage/'status.json'
            state=json.loads(path.read_text()) if path.exists() else {'state':'not_run'}
            cells.append({'model':alias,'stage':stage,**state})
    result={'task':'P0-03','cells':cells,'all_requested_stages_complete':bool(cells) and all(c['state']=='complete' for c in cells),
            'interpretation':'stage completion describes collection, not proof of correct weights/labels or root-cause closure'}
    write_json(run/'summary.json',result)
    lines=['# P0-03 收集状态','', '| 模型 | 阶段 | 状态 |','|---|---|---|']
    lines += [f"| {c['model']} | {c['stage']} | {c['state']} |" for c in cells]
    lines += ['', '完成收集不等于模型/标签验收通过。读取各 labels.json、eos.jsonl、generation.jsonl；blocked/partial 项必须保留。',
              '无历史编码缓存时 labels.json 是保存参数下的重新编码与真实 collator 检查，不证明历史最终 labels。']
    (run/'summary.md').write_text('\n'.join(lines)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for alias,default in MODELS.items():
        p.add_argument('--'+alias,type=Path,default=ROOT/default)
        p.add_argument('--'+alias+'-training-args',type=Path)
        p.add_argument('--'+alias+'-encoded-train',type=Path)
    p.add_argument('--models',nargs='+',choices=('base','shared'),default=['base','shared'])
    p.add_argument('--stages',nargs='+',choices=('labels','probe'),default=['labels','probe'])
    p.add_argument('--label-python',type=Path,default=ROOT/'.venv/train/bin/python')
    p.add_argument('--label-limit',type=int,default=0)
    p.add_argument('--dtype',default='bfloat16',choices=('bfloat16','float32','float16'))
    p.add_argument('--skip-generation',action='store_true')
    a=p.parse_args()
    if a.label_limit<0:p.error('--label-limit must be nonnegative')
    run=new_run_directory(HERE/'runs');(run/'inputs').mkdir()
    for alias in a.models:shutil.copyfile(HERE/'inputs'/f'{alias}.jsonl',run/'inputs'/f'{alias}.jsonl')
    write_json(run/'experiment.json',{'task':'P0-03','python':sys.executable,'label_python':str(a.label_python),
        'source_revision':source_revision(),
        'models':{k:str(getattr(a,k)) for k in a.models},'stages':a.stages,'label_limit':a.label_limit,
        'CUDA_VISIBLE_DEVICES':os.getenv('CUDA_VISIBLE_DEVICES'),'dtype':a.dtype,'skip_generation':a.skip_generation,
        'note':'no training; no tokenizer/model configuration modifications; sequential model processes'})
    print(f'[P0-03] run={run}',flush=True)
    failed=False
    try:
        for alias in a.models:
            model=getattr(a,alias).resolve()
            for stage in a.stages:
                out=run/alias/stage;out.mkdir(parents=True)
                write_json(out/'status.json',{'state':'running'})
                if stage=='labels':
                    command=[str(a.label_python),'-B','-m','experiment.p0_03_eos.labels','--model',str(model),'--output',str(out),'--limit',str(a.label_limit)]
                    for field,flag in (('training_args','--training-args'),('encoded_train','--encoded-train')):
                        value=getattr(a,f'{alias}_{field}')
                        if value:command += [flag,str(value)]
                    if not a.label_python.is_file() or not os.access(a.label_python,os.X_OK):
                        write_json(out/'status.json',{'state':'blocked','reason':f'label interpreter missing: {a.label_python}; no silent fallback to evaluation environment'})
                        failed=True;continue
                    # Tokenizer/collator audit never claims a GPU; parent GPU visibility is restored.
                    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
                    os.environ['CUDA_VISIBLE_DEVICES']=''
                    try:code=launch(command,out)
                    finally:
                        if visible is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
                        else:os.environ['CUDA_VISIBLE_DEVICES']=visible
                else:
                    command=[sys.executable,'-B','-m','experiment.p0_03_eos.probe','--model',str(model),
                        '--cases',str(run/'inputs'/f'{alias}.jsonl'),'--output',str(out),
                        '--labels-dir',str(run/alias/'labels'),'--dtype',a.dtype]
                    if a.skip_generation:command.append('--skip-generation')
                    if alias=='shared':command += ['--mapping',str(ROOT/'models/Qwen3-1.7B-Base-PGCA-Shared/new2old_token_id.json')]
                    code=launch(command,out)
                failed |= bool(code)
    finally:summarize(run)
    print(f'[P0-03] summary={run/"summary.md"}',flush=True)
    if failed:raise SystemExit(1)


if __name__=='__main__':main()
