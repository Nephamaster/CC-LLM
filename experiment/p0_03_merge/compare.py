"""Compare saved logits; keep merge rounding separate from publication identity."""
import json
from pathlib import Path
from experiment.p0_03_eos.common import rows, write_json

PAIRS=(('source','adapter'),('adapter','published'),('adapter','remerged'),('remerged','published'))


def metric(a,b,dtype):
    import torch
    if a.shape!=b.shape:raise ValueError('logit vocabulary dimensions differ')
    a,b=a.double(),b.double()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('non-finite logits')
    d=a-b
    atol,rtol=(.1,.02) if dtype=='bfloat16' else ((.02,.005) if dtype=='float16' else (1e-4,1e-4))
    p,q=a.softmax(-1),b.softmax(-1)
    return {'exact_logits':bool(torch.equal(a,b)),'numeric_close':bool(torch.isclose(a,b,atol=atol,rtol=rtol).all()),
            'atol':atol,'rtol':rtol,'max_abs_error':float(d.abs().max()),'rms_error':float(d.square().mean().sqrt()),
            'centered_rms_error':float((d-d.mean()).square().mean().sqrt()),
            'argmax_ids':[int(a.argmax()),int(b.argmax())],'argmax_same':bool(a.argmax()==b.argmax()),
            'probability_total_variation':float((p-q).abs().sum()/2)}


def summarize(run):
    import torch
    settings=json.loads((run/'experiment.json').read_text())
    output={'task':'P0-03 merge','scope':'same environment/device/dtype/cache per run; selected exact prefixes',
            'models':{},'note':'BF16 unmerged-vs-merged differences can include merge rounding; consult fresh merge and tensor evidence'}
    for alias in settings['models']:
        root=run/alias;states={};values={};eos={};gen={}
        for variant in ('source','adapter','remerged','published'):
            path=root/variant/'status.json'
            states[variant]=json.loads(path.read_text()) if path.exists() else {'state':'not_run'}
            if states[variant]['state']=='complete':
                values[variant]=torch.load(root/variant/'logits.pt',map_location='cpu',weights_only=True)
                eos[variant]={r['point']:r for _,r in rows(root/variant/'eos.jsonl')}
                g=root/variant/'generation.jsonl'
                if g.exists():gen[variant]={r['point']:r for _,r in rows(g)}
        pairs=[]
        for left,right in PAIRS:
            if left not in values or right not in values:continue
            if set(values[left])!=set(values[right]):raise ValueError('point sets differ')
            for point in values[left]:
                item={'forms':[left,right],'point':point,**metric(values[left][point],values[right][point],settings['dtype']),
                      'tracked_tokens':{v:eos[v][point]['tracked'] for v in (left,right)}}
                if left in gen and right in gen:
                    x,y=gen[left][point],gen[right][point]
                    item['generation']={'same_ids':x['generated_ids']==y['generated_ids'],
                        'lengths':[x['generated_length'],y['generated_length']],
                        'eos_counts':[len(x['end_token_positions']),len(y['end_token_positions'])],
                        'finish':[x.get('observed_finish_reason'),y.get('observed_finish_reason')]}
                pairs.append(item)
        tensor_path=root/'remerged/published_tensors.json'
        output['models'][alias]={'states':states,'comparisons':pairs,
            'published_tensor_comparison':json.loads(tensor_path.read_text()) if tensor_path.exists() else None}
    output['all_forms_collected']=all(v['state']=='complete' for m in output['models'].values() for v in m['states'].values())
    write_json(run/'summary.json',output)
    lines=['# P0-03 LoRA/发布对照','', '| 模型 | 权重形态 | 状态 |','|---|---|---|']
    for alias,m in output['models'].items():
        lines += [f"| {alias} | {v} | {s['state']} |" for v,s in m['states'].items()]
    lines += ['', '| 模型 | 点 | 对照 | 最大logit差 | argmax相同 | TV距离 |', '|---|---|---|---:|---|---:|']
    for alias,m in output['models'].items():
        for p in m['comparisons']:
            lines.append(f"| {alias} | {p['point']} | {' / '.join(p['forms'])} | {p['max_abs_error']:.6g} | {p['argmax_same']} | {p['probability_total_variation']:.6g} |")
    lines += ['', 'complete只表示收集完成。BF16合并前后存在舍入可能，结合新鲜合并、完整tensor对照与EOS/生成解释，不自动定性为错误导出。']
    (run/'summary.md').write_text('\n'.join(lines)+'\n')
    return output
