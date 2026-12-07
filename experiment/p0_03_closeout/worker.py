"""One read-only model state per process; bounded scoring or CPU merge audit."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

from experiment.p0_01_generation.worker import runtime
from experiment.p0_03_eos.common import MARKERS, append_jsonl, template_from, write_json
from experiment.p0_03_eos.probe import distribution
from experiment.p0_03_merge.compare import metric
from experiment.p0_03_merge.run import artifact_path
from experiment.p0_03_merge.tensors import compare_weights
from experiment.p0_03_merge.worker import generation, guard_pgca, verify_adapter
from scripts.evaluation.ppl.evaluate import load_model
from scripts.train.downstream.dev_check import forward
from .core import aggregate, batch_for, causal_ce, swift_loss_check


def collect(args):
    import torch
    from peft import PeftModel
    from transformers import set_seed

    set_seed(42)
    spec = json.loads(args.spec.read_text())
    adapter_config = None
    if args.adapter:
        adapter_config = json.loads((args.adapter / 'adapter_config.json').read_text())
        if adapter_config.get('peft_type') != 'LORA' or artifact_path(adapter_config['base_model_name_or_path']) != Path(spec['source_model']).resolve():
            raise ValueError('adapter does not declare the fixed original source model')
    dtype, device = ('float32', 'cpu') if args.mode == 'merge' else (args.dtype, args.device)
    model, tokenizer, loading = load_model(spec['source_model'], dtype, device, 'sdpa')
    meta = {'mode': args.mode, 'stage': args.stage, 'source': spec['source_model'],
            'adapter': str(args.adapter) if args.adapter else None, 'dtype': dtype,
            'device': device, 'seed': 42, 'cache': False, 'attention': 'sdpa',
            'runtime': {**runtime(), 'peft': version('peft')},
            'loading': {key: loading.get(key, []) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')}}
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False, local_files_only=True)
        meta['adapter_load'] = verify_adapter(model, args.adapter)
        meta['adapter_config'] = {key: adapter_config.get(key) for key in
                                  ('base_model_name_or_path', 'r', 'lora_alpha', 'target_modules', 'modules_to_save')}
    guard_pgca(model, Path(spec['published_model']))
    model.eval()
    meta['model_class'] = type(model).__name__
    meta['pgca_enabled'] = getattr(model.config, 'pgca_enabled', None)
    meta['floating_buffer_dtypes'] = {name: str(value.dtype) for name, value in model.named_buffers() if value.is_floating_point()}
    write_json(args.output / 'model.json', meta)
    if args.mode == 'merge':
        if args.adapter is None:
            raise ValueError('CPU merge audit requires the actual final adapter')
        model = model.merge_and_unload(safe_merge=True)
        write_json(args.output / 'published_tensors.json', compare_weights(model, Path(spec['published_model'])))
        write_json(args.output / 'status.json', {'state': 'complete', 'note': 'FP32 reference cast to published storage; collection is not historical merge proof'})
        return
    frozen = json.loads(args.samples.read_text())
    template, _ = template_from(Path(spec['source_model']), Path(spec['training_args']), train=True)
    if template.tokenizer.get_vocab() != tokenizer.get_vocab():
        raise ValueError('scoring model and saved training template vocabularies differ')
    selected = [point for point in frozen['points'] if args.mode != 'precision' or point['generate']]
    tracked = {word: tokenizer.encode(word, add_special_tokens=False)[0]
               for word in ('<|im_end|>', '<|endoftext|>')}
    tracked.update({word + ' first token': tokenizer.encode(word, add_special_tokens=False)[0] for word in MARKERS})
    config = json.loads((Path(spec['published_model']) / 'generation_config.json').read_text())
    records, vectors = [], {}
    with torch.inference_mode():
        for point in selected:
            print(f"[closeout] {args.stage} {point['id']} tokens={len(point['input_ids'])}", flush=True)
            batch = batch_for(template, [point], model.get_input_embeddings().weight.device)
            mask = batch['attention_mask'][0].bool()
            if batch['input_ids'][0][mask].tolist() != point['input_ids'] or batch['labels'][0][mask].tolist() != point['labels']:
                raise ValueError('re-collation changed frozen IDs or labels')
            inputs = {key: batch[key] for key in ('input_ids', 'attention_mask', 'position_ids') if key in batch}
            inputs.update(use_cache=False, logits_to_keep=0, return_dict=True)
            if getattr(model.config, 'model_type', None) == 'qwen3_pgca':
                inputs['return_aux_logits'] = False
            outputs = model(**inputs)
            losses = causal_ce(outputs.logits, batch['labels'], point['im_end_id'])
            eos_column = int(mask.nonzero().flatten()[point['eos_position']])
            value = outputs.logits[0, eos_column - 1].float().detach().cpu()
            record = {'id': point['id'], 'group': point['group'], 'im_end_id': point['im_end_id'],
                      'eos_position': point['eos_position'], 'loss': losses,
                      'endpoint': distribution(value, tokenizer, tracked, top_k=10)}
            del outputs, batch, inputs
            prefix = {'input_ids': point['input_ids'][:point['eos_position']],
                      'stop_strings': ['<|im_end|>', '<|endoftext|>']}
            if point['generate']:
                prefix_output = forward(model, prefix['input_ids'], cache=False)
                prefix_value = prefix_output.logits[0, -1].float().detach().cpu()
                del prefix_output
                record['prefix_endpoint'] = distribution(prefix_value, tokenizer, tracked, top_k=10)
                record['endpoint_route_comparison'] = metric(value, prefix_value, dtype)
                vectors[point['id']] = prefix_value
            records.append(record)
            append_jsonl(args.output / 'scores.jsonl', record)
            if point['generate'] and args.mode == 'score':
                append_jsonl(args.output / 'generation.jsonl', {'point': point['id'],
                    **generation(model, tokenizer, prefix, config, False, 64)})
    torch.save(vectors, args.output / 'logits.pt')
    write_json(args.output / 'metrics.json', aggregate(records))
    partial = False
    if args.loss_check:
        try:
            loss_result = swift_loss_check(model, template, [point for point in selected if point['generate']],
                frozen['saved_loss_settings'], args.output / 'trainer', args.device)
        except Exception as error:
            import traceback
            traceback.print_exc()
            loss_result = {'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error)}
        write_json(args.output / 'loss_check.json', loss_result)
        partial = loss_result['state'] != 'complete'
    if args.mode == 'precision':
        reference = args.output.parent / spec['final_stage'] / 'logits.pt'
        if reference.exists():
            before = torch.load(reference, map_location='cpu', weights_only=True)
            if before.keys() != vectors.keys():
                raise ValueError('FP32/BF16 probe point sets differ')
            write_json(args.output / 'precision_comparison.json', {
                point: metric(before[point], value, 'bfloat16') for point, value in vectors.items()})
        else:
            partial = True
            write_json(args.output / 'precision_comparison.json', {'state': 'unavailable', 'reason': 'selected BF16 stage has no saved vectors'})
    write_json(args.output / 'status.json', {'state': 'partial' if partial else 'complete', 'points': len(records),
                                            'note': 'collection state; interpret EOS, loss matches and tensor differences separately'})
    if partial:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--samples', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--mode', choices=('score', 'precision', 'merge'), default='score')
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--dtype', choices=('bfloat16', 'float32'), default='bfloat16')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--loss-check', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        collect(args)
    except Exception as error:
        import traceback
        traceback.print_exc()
        write_json(args.output / 'status.json', {'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
        raise SystemExit(1)


if __name__ == '__main__':
    main()
