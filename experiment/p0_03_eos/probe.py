"""Raw next-token EOS distributions and paired full-prefix/cached diagnostics."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

from .common import MARKERS, append_jsonl, rows, template_from, write_json
from experiment.p0_01_generation.records import HFTrace, complete_record
from experiment.p0_01_generation.worker import runtime
from scripts.train.downstream.dev_check import forward


def distribution(logits, tokenizer, tracked, top_k=20):
    import torch
    values=logits.detach().float().reshape(-1)
    if not torch.isfinite(values).all():
        raise ValueError('non-finite raw LM-head logits')
    logp=values.log_softmax(-1)
    def token(i):
        try:
            text=tokenizer.decode([i],skip_special_tokens=False);error=None
        except (TypeError,ValueError,IndexError) as exc:
            text=None;error=type(exc).__name__
        return {'id':i, 'text':text,'decode_error':error,
                'logit':float(values[i]), 'log_probability':float(logp[i]),
                'probability':float(logp[i].exp()), 'rank_strict':1+int((values>values[i]).sum())}
    return {'vocab_size':len(values), 'argmax_id':int(values.argmax()),
            'top_k':[token(int(i)) for i in values.topk(min(top_k,len(values))).indices],
            'tracked':{name:token(i) for name,i in tracked.items()},
            'scope':'raw single-next-token softmax over the entire LM head; rank=1+strictly-greater logits'}


def cache_lengths(past, expected, model):
    backbone=past.get_seq_length()
    caches=getattr(past,'feature_caches',())
    feature=[c.get_seq_length() for c in caches]
    active=getattr(model.config,'model_type',None)=='qwen3_pgca' and model.config.pgca_enabled and model.config.pgca_context_enabled
    stages=3 if getattr(model.config,'pgca_context_mode','shared')=='hierarchical' else 1
    valid=backbone==expected and (not active or len(feature)==stages and all(n==expected for n in feature))
    if not valid:
        raise ValueError(f'cache lengths differ: expected={expected}, backbone={backbone}, feature={feature}')
    return {'expected':expected,'backbone':backbone,'feature_stages':feature}


def endpoint_probe(model, tokenizer, prefix, continuation, tracked, top_k=20):
    import torch
    if not prefix or len(prefix)+len(continuation)>model.config.max_position_embeddings:
        raise ValueError('empty/overlong teacher-forcing prefix; no truncation allowed')
    full=forward(model,prefix+continuation,cache=False).logits[0,-1].detach().float()
    output=forward(model,prefix,cache=True)
    past=output.past_key_values
    lengths=[cache_lengths(past,len(prefix),model)]
    for step, token in enumerate(continuation,1):
        output=forward(model,[token],cache=True,past=past)
        past=output.past_key_values
        lengths.append(cache_lengths(past,len(prefix)+step,model))
    cached=output.logits[0,-1].detach().float()
    dtype=model.get_input_embeddings().weight.dtype
    atol,rtol=(.1,.02) if dtype==torch.bfloat16 else ((.02,.005) if dtype==torch.float16 else (1e-4,1e-4))
    diff=(full.double()-cached.double()).abs()
    return {'prefix_tokens':len(prefix),'teacher_forced_tokens':len(continuation),
            'full':distribution(full,tokenizer,tracked,top_k),'cached':distribution(cached,tokenizer,tracked,top_k),
            'cache_comparison':{'dtype':str(dtype),'atol':atol,'rtol':rtol,
                'numeric_close':bool(torch.isclose(full,cached,atol=atol,rtol=rtol).all()),
                'argmax_same':bool(full.argmax()==cached.argmax()),'max_abs_error':float(diff.max()),
                'rms_error':float(diff.square().mean().sqrt()),'cache_lengths':lengths}}


def boundary(case, tokenizer):
    """Reviewed observable cuts; the first-sentence cuts are not claims of correct answers."""
    text=case['trajectory_text']; ids=case['trajectory_ids']; name=case['id']
    markers=[m for m in MARKERS+('\tiVar:', 'ุด', 'กระทรว') if m in text]
    if markers:
        marker=min(markers,key=text.index)
        offset=text.index(marker);kind=f'before observed marker {marker!r}'
    elif name.startswith('cmrc2018/'):
        phrase='具有' if '具有' in text else None
        offset=text.index(phrase) if phrase else text.index('。')+1
        kind='before observed repeated phrase' if phrase else 'after first completed sentence, not asserted minimal gold answer'
    elif name.startswith('squadv2/'):
        offset=text.index('.')+1;kind='after observed first sentence; for /6 this is an incorrect answer boundary'
    else:
        return None
    for i in range(len(ids)+1):
        prefix=tokenizer.decode(ids[:i],skip_special_tokens=False)
        if prefix==text[:offset]:
            return i,{'kind':kind,'character_offset':offset,'exact_token_boundary':True}
        if len(prefix)>offset and prefix[:offset]==text[:offset]:
            return max(0,i-1),{'kind':kind,'character_offset':offset,'exact_token_boundary':False,
                               'note':'cut moved before the token spanning the reviewed character boundary'}
    raise ValueError('reviewed trajectory cut cannot be located with this tokenizer')


def generate_pair(model, tokenizer, case):
    import torch
    from transformers import GenerationConfig, StoppingCriteriaList, StopStringCriteria
    result={}
    for cache in (True,False):
        config=GenerationConfig.from_dict(model.generation_config.to_dict())
        config.do_sample=False;config.num_beams=1;config.num_return_sequences=1
        config.max_new_tokens=case['budget'];config.use_cache=cache
        config.return_dict_in_generate=True;config.output_scores=False;config.output_logits=False
        ids=torch.tensor([case['prompt_ids']],device=model.device)
        record={'budget':case['budget'],'requested_stop_strings':case['generation']['until']}
        criteria=StoppingCriteriaList([StopStringCriteria(tokenizer,case['generation']['until'])])
        with HFTrace(model).observe(record,case['prompt_ids']):
            model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=config,
                           stopping_criteria=criteria,logits_to_keep=1)
        complete_record(record,tokenizer)
        result['cache_on' if cache else 'cache_off']=record
    result['same_generated_ids']=result['cache_on']['generated_ids']==result['cache_off']['generated_ids']
    result['health_same']=(all(result['cache_on'][k]==result['cache_off'][k] for k in ('hit_budget','repetition'))
                           and bool(result['cache_on']['end_token_positions'])==bool(result['cache_off']['end_token_positions']))
    result['reference_tokens']=len(tokenizer.encode(case['reference'],add_special_tokens=False))
    result['budget_covers_reference']=case['budget']>result['reference_tokens']
    return result


def probe(args):
    import torch
    from transformers import set_seed
    from scripts.evaluation.ppl.evaluate import load_model
    set_seed(42)
    model, tokenizer, loading=load_model(str(args.model),args.dtype,args.device,'sdpa')
    saved_config=json.loads((args.model/'config.json').read_text())
    if saved_config.get('model_type')=='qwen3_pgca':
        if bool(model.config.pgca_enabled)!=bool(saved_config.get('pgca_enabled',True)):
            raise ValueError('PGCA_ENABLED environment differs from saved evaluated checkpoint; inspect the shell environment')
    config_path=args.model/'generation_config.json'
    special={word:tokenizer.encode(word,add_special_tokens=False) for word in ('<|im_end|>','<|endoftext|>')}
    if any(len(v)!=1 for v in special.values()):raise ValueError('EOS must be single-token in these fixed models')
    tracked={word:v[0] for word,v in special.items()}
    marker_ids={word:tokenizer.encode(word,add_special_tokens=False) for word in MARKERS}
    tracked.update({word+' first token':ids[0] for word,ids in marker_ids.items()})
    mapping=json.loads(args.mapping.read_text()) if args.mapping and args.mapping.exists() else None
    metadata={'task':'P0-03 model probes','model':str(args.model.resolve()),'runtime':runtime(),
        'generation_config':json.loads(config_path.read_text()) if config_path.exists() else None,
        'special_token_ids':special,'marker_ids':marker_ids,'tokenizer_length':len(tokenizer),
        'mapping_source':str(args.mapping) if mapping is not None else None,
        'marker_old_ids':{word:[mapping.get(str(i)) for i in ids] for word,ids in marker_ids.items()} if mapping else None,
        'model_settings':{k:getattr(model.config,k,None) for k in ('model_type','pgca_enabled','pgca_context_mode','use_cache')},
        'pgca_enabled_env':os.getenv('PGCA_ENABLED'),
        'loading_unexpected_keys':loading.get('unexpected_keys',[]), 'generation_scope':'three representative benchmark cases, original budgets',
        'historical_weights_content_identity':'not established by fixed path alone'}
    write_json(args.output/'model.json',metadata)
    failures=0
    def point(identity,prefix,tail,**extra):
        nonlocal failures
        print(f'[P0-03 probe] {identity} prefix={len(prefix)} teacher_force={len(tail)}',flush=True)
        record={'point':identity,**extra,'prefix_ids':prefix,'continuation_ids':tail}
        try:
            targets=dict(tracked)
            if extra.get('observed_next_token_id') is not None:
                targets['observed next token']=extra['observed_next_token_id']
            record.update(endpoint_probe(model,tokenizer,prefix,tail,targets,args.top_k))
            if extra.get('observed_next_token_id') is not None:
                record['observed_next_matches_argmax']={key:record[key]['argmax_id']==extra['observed_next_token_id'] for key in ('full','cached')}
            record['complete']=True
        except Exception as error:
            import traceback
            traceback.print_exc();record.update(complete=False,error_type=type(error).__name__,error=str(error));failures+=1
        append_jsonl(args.output/'eos.jsonl',record)
    with torch.inference_mode():
        for _,case in rows(args.cases):
            if tokenizer.encode(case['prompt'],add_special_tokens=False)!=case['prompt_ids']:
                raise ValueError(f"fixed prompt IDs do not match selected model tokenizer: {case['id']}")
            if tokenizer.decode(case['trajectory_ids'],skip_special_tokens=False)!=case['trajectory_text']:
                raise ValueError('frozen trajectory IDs/text mismatch')
            reference=tokenizer.encode(case['reference'],add_special_tokens=False)
            point(case['id']+'/gold_end',case['prompt_ids'],reference,
                  kind='benchmark reference end, no EOS appended; original prompt IDs plus separately encoded target',
                  reference=case['reference'])
            cut=boundary(case,tokenizer)
            if cut:
                i,info=cut
                point(case['id']+'/observed_boundary',case['prompt_ids'],case['trajectory_ids'][:i],
                      **info,observed_next_token_id=case['trajectory_ids'][i] if i<len(case['trajectory_ids']) else None)
            if case['id'] in ('gsm8k/0','cmrc2018/0','squadv2/0') and not args.skip_generation:
                print(f"[P0-03 generation] {case['id']} cache on/off budget={case['budget']}",flush=True)
                try:
                    append_jsonl(args.output/'generation.jsonl',{'case_id':case['id'],**generate_pair(model,tokenizer,case)})
                except Exception as error:
                    append_jsonl(args.output/'generation.jsonl',{'case_id':case['id'],'error':str(error),'complete':False});failures+=1
        dev_files=list(args.labels_dir.glob('dev-*.endpoints.jsonl')) if args.labels_dir else []
        label_report=args.labels_dir/'labels.json' if args.labels_dir else None
        matching_vocab=label_report and label_report.exists() and json.loads(label_report.read_text()).get('tokenizer_vocab_matches_merged')
        for file in dev_files:
            if not matching_vocab:raise ValueError('Dev endpoint vocabulary identity was not established')
            for _,entry in rows(file):
                if entry['im_end_id']!=special['<|im_end|>'][0]:raise ValueError('Dev EOS ID mismatch')
                point(entry['id'],entry['prefix_ids'],entry['continuation_ids'],kind=entry['kind'],
                      label_check_passed=entry['label_check_passed'],prompt_aligned=entry['prompt_aligned'],
                      eos_label=entry['eos_label'],source=entry['source'],line=entry['line'])
    write_json(args.output/'status.json',{'state':'complete' if not failures else 'partial','failed_points':failures,
        'dev_endpoint_files':len(dev_files),'dev_evidence':'available' if dev_files else 'blocked by label/Dev input availability',
        'note':'raw EOS distributions and Cache checks do not establish a training root cause'})
    return failures


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--labels-dir',type=Path)
    p.add_argument('--mapping',type=Path);p.add_argument('--device',default='cuda:0')
    p.add_argument('--dtype',default='bfloat16',choices=('float32','bfloat16','float16'))
    p.add_argument('--top-k',type=int,default=20);p.add_argument('--skip-generation',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.top_k<1:p.error('--top-k must be positive')
    try:
        if probe(a):raise SystemExit(1)
    except Exception as error:
        import traceback
        traceback.print_exc()
        write_json(a.output/'status.json',{'state':'failed','error_type':type(error).__name__,'reason':str(error)})
        raise SystemExit(1)


if __name__=='__main__':main()
