"""One weight form per process; no model exports or edits to training artifacts."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

from experiment.p0_03_eos.common import MARKERS, append_jsonl, write_json
from experiment.p0_03_eos.probe import distribution
from experiment.p0_01_generation.records import HFTrace, complete_record
from experiment.p0_01_generation.worker import runtime
from scripts.evaluation.ppl.evaluate import load_model
from scripts.train.downstream.dev_check import forward
from .tensors import UnsupportedWeightsFormat, compare_weights


def load_fresh_for_inference(model,dtype,device):
    # Use the same HF loader as disk checkpoints: .to(dtype) would also downcast
    # nonpersistent FP32 RoPE buffers and introduce a false merge difference.
    loaded,info=type(model).from_pretrained(None,config=model.config,state_dict=model.state_dict(),
        dtype=dtype,device_map={'':device},attn_implementation='sdpa',output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys','mismatched_keys','error_msgs')):
        raise ValueError(f'in-memory fresh merge did not reload completely: {info}')
    return loaded,info


def verify_adapter(model, path):
    import torch
    from peft import get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    expected=load_peft_weights(str(path),device='cpu',local_files_only=True)
    actual=get_peft_model_state_dict(model,save_embedding_layers=False)
    missing=sorted(set(actual)-set(expected));extra=sorted(set(expected)-set(actual));wrong=[]
    for key in actual.keys()&expected.keys():
        a,b=actual[key].detach().cpu(),expected[key]
        if a.shape!=b.shape or not torch.equal(a.to(b.dtype),b):wrong.append(key)
    if missing or extra or wrong:
        raise ValueError(f'adapter load did not reproduce checkpoint tensors: missing={missing[:8]}, unexpected={extra[:8]}, wrong={wrong[:8]}')
    b_keys=[k for k in actual if 'lora_B' in k]
    return {'checkpoint_keys':len(expected),'loaded_keys':len(actual),'all_values_match_after_dtype_cast':True,
            'lora_B_tensors':len(b_keys),'nonzero_lora_B_tensors':sum(bool(actual[k].detach().ne(0).any()) for k in b_keys),
            'loaded_adapter_dtypes':sorted({str(v.dtype) for v in actual.values()})}


def guard_pgca(model, published):
    saved=json.loads((published/'config.json').read_text())
    if saved.get('model_type')=='qwen3_pgca':
        for key,default in (('pgca_enabled',True),('pgca_context_mode','shared')):
            if getattr(model.config,key,None)!=saved.get(key,default):
                raise ValueError(f'{key} differs from published INS; reproduce the SFT runtime explicitly, do not silently switch it')


def generation(model, tokenizer, point, config_dict, cache, budget):
    import torch
    from peft import PeftModel
    from transformers import GenerationConfig, StoppingCriteriaList, StopStringCriteria
    config=GenerationConfig.from_dict(config_dict)
    config.do_sample=False;config.num_beams=1;config.num_return_sequences=1
    config.use_cache=cache;config.max_new_tokens=budget
    config.return_dict_in_generate=True;config.output_scores=False;config.output_logits=False
    if len(point['input_ids'])+budget>model.config.max_position_embeddings:
        raise ValueError('continuation exceeds model context; no truncation allowed')
    tokens=torch.tensor([point['input_ids']],device=model.get_input_embeddings().weight.device)
    target=model.get_base_model() if isinstance(model,PeftModel) else model
    record={'budget':budget,'requested_stop_strings':point['stop_strings'],
            'scope':'bounded continuation from the identical complete teacher-forced prefix; not a full benchmark answer rerun'}
    stops=StoppingCriteriaList([StopStringCriteria(tokenizer,point['stop_strings'])])
    with HFTrace(target).observe(record,point['input_ids']):
        model.generate(input_ids=tokens,attention_mask=torch.ones_like(tokens),generation_config=config,
                       stopping_criteria=stops,logits_to_keep=1)
    complete_record(record,tokenizer)
    return record


def run(args):
    import torch
    from peft import PeftModel
    from transformers import set_seed
    set_seed(42)
    spec=json.loads(args.spec.read_text())
    source,published,adapter=(Path(spec[k]) for k in ('source_model','published_model','adapter'))
    meta={'variant':args.variant,'paths':{k:spec[k] for k in ('source_model','published_model','adapter','training_args')},
          'runtime':{**runtime(),'peft':version('peft')},'compute_dtype':args.dtype,'cache':args.cache,
          'seed':42,'attention':'sdpa','cache_route':'single full-prefix forward; no incremental teacher forcing in this weight-form comparison',
          'lineage_scope':spec['lineage_scope'],'loading':{},'generation_budget':args.generation_tokens,
          'generation_variants':['adapter','published']}
    if args.variant=='published':
        model,tokenizer,loading=load_model(str(published),args.dtype,args.device,'sdpa')
    elif args.variant=='remerged':
        model,tokenizer,loading=load_model(str(source),args.merge_dtype,'cpu','sdpa')
        meta['merge_base_dtype']=str(model.dtype)
        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False,local_files_only=True)
        meta['adapter_load']=verify_adapter(model,adapter)
        model=model.merge_and_unload(safe_merge=True)
        meta['fresh_merge_note']='CPU safe_merge in current PEFT/runtime; a calibration, not proof of historical merge dtype/runtime'
        try:
            write_json(args.output/'published_tensors.json',compare_weights(model,published))
        except UnsupportedWeightsFormat as error:
            write_json(args.output/'published_tensors.json',{'state':'unavailable','reason':str(error)})
        model,reload_info=load_fresh_for_inference(model,args.dtype,args.device)
        meta['fresh_reload_loading']={k:reload_info.get(k,[]) for k in ('missing_keys','mismatched_keys','unexpected_keys','error_msgs')}
    else:
        model,tokenizer,loading=load_model(str(source),args.dtype,args.device,'sdpa')
        if args.variant=='adapter':
            model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False,local_files_only=True)
            meta['adapter_load']=verify_adapter(model,adapter)
    guard_pgca(model,published)
    model.eval()
    meta['loading']={k:loading.get(k,[]) for k in ('missing_keys','mismatched_keys','unexpected_keys','error_msgs')}
    meta['actual_model']={'class':type(model).__name__,'module':type(model).__module__,
                         'dtype':str(model.dtype),'parameter_devices':sorted({str(p.device) for p in model.parameters()}),
                         'pgca_enabled':getattr(model.config,'pgca_enabled',None),
                         'pgca_context_mode':getattr(model.config,'pgca_context_mode',None)}
    meta['actual_model']['floating_buffer_dtypes']={name:str(value.dtype) for name,value in model.named_buffers() if value.is_floating_point()}
    config=json.loads((published/'generation_config.json').read_text())
    meta['generation_config_source']=str(published/'generation_config.json')
    meta['published_generation_config']=config
    tracked={word:tokenizer.encode(word,add_special_tokens=False)[0] for word in ('<|im_end|>','<|endoftext|>')}
    meta['marker_ids']={word:tokenizer.encode(word,add_special_tokens=False) for word in MARKERS}
    tracked.update({word+' first token':ids[0] for word,ids in meta['marker_ids'].items()})
    for name,ids in spec['special_token_ids'].items():
        if tokenizer.encode(name,add_special_tokens=False)!=ids:raise ValueError('frozen special-token IDs differ')
    write_json(args.output/'model.json',meta)
    logits={}
    with torch.inference_mode():
        for point in spec['points']:
            ids=point['input_ids']
            if len(ids)>model.config.max_position_embeddings:raise ValueError('point exceeds model context')
            print(f"[P0-03 merge] {args.variant} {point['id']} prefix_tokens={len(ids)} cache={args.cache}",flush=True)
            value=forward(model,ids,cache=args.cache,keep=1).logits[0,-1].float().detach().cpu()
            logits[point['id']]=value
            record={'point':point['id'],'prefix_tokens':len(ids),**distribution(value,tokenizer,tracked,args.top_k)}
            append_jsonl(args.output/'eos.jsonl',record)
            if args.variant in ('adapter','published') and not args.skip_generation:
                append_jsonl(args.output/'generation.jsonl',{'point':point['id'],
                    **generation(model,tokenizer,point,config,args.cache,args.generation_tokens)})
    torch.save(logits,args.output/'logits.pt')
    write_json(args.output/'status.json',{'state':'complete','points':len(logits),
        'note':'collection complete, not an assertion of merge/publication correctness'})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--variant',choices=('source','adapter','remerged','published'),required=True)
    p.add_argument('--dtype',choices=('bfloat16','float32','float16'),default='bfloat16')
    p.add_argument('--merge-dtype',choices=('auto','bfloat16','float32','float16'),default='auto')
    p.add_argument('--device',default='cuda:0');p.add_argument('--cache',action='store_true')
    p.add_argument('--generation-tokens',type=int,default=64);p.add_argument('--top-k',type=int,default=20)
    p.add_argument('--skip-generation',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.generation_tokens<1 or a.top_k<1:p.error('positive generation budget/top-k required')
    try:run(a)
    except Exception as error:
        import traceback
        traceback.print_exc();write_json(a.output/'status.json',{'state':'failed','error_type':type(error).__name__,'reason':str(error)})
        raise SystemExit(1)


if __name__=='__main__':main()
