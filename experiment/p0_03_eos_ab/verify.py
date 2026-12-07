"""Adapter round trip, FP32 merge and temporary full-checkpoint serialization."""
import gc
import json
from pathlib import Path
import tempfile

from experiment.p0_03_eos.common import write_json
from experiment.p0_03_merge.compare import metric
from experiment.p0_03_token_rows.gradients import raw_layer
from scripts.evaluation.ppl.evaluate import load_model
from .evaluate import anchor_generations, anchors, bare_eval, geometry, precision_state
from .train import check_saved_state


def compare(left, right, dtype):
    if left.keys() != right.keys():
        raise ValueError('verification point sets differ')
    return {key: metric(left[key], right[key], dtype) for key in left}


def compare_generation(left, right):
    if left.keys() != right.keys():
        raise ValueError('generation verification point sets differ')
    return {key: {'same_ids': left[key]['generated_ids'] == right[key]['generated_ids'],
                  'lengths': [left[key]['generated_length'], right[key]['generated_length']],
                  'eos_counts': [len(left[key]['end_token_positions']), len(right[key]['end_token_positions'])]}
            for key in left}


def collect(data, arm, branch, output, device):
    import torch
    from peft import PeftModel
    from transformers import GenerationConfig

    spec = data['spec']
    adapter = branch / 'adapter'
    saved_vectors = torch.load(branch / 'final_logits.pt', map_location='cpu', weights_only=True)
    base, tokenizer, _ = load_model(spec['source_model'], 'bfloat16', device, 'sdpa')
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False, local_files_only=True).eval()
    model = bare_eval(model)
    state = check_saved_state(model, adapter)
    reloaded = anchors(model, data['anchors'])
    torch.save(reloaded, output / 'reload_logits.pt')
    result = {'adapter_state': state, 'adapter_reload': compare(saved_vectors, reloaded, 'bfloat16'),
              'reloaded_geometry': geometry(model, spec), 'fp32_matmul_precision': 'highest',
              'bf16_precision_context': precision_state(model)}
    original_generation = json.loads((branch / 'anchor_generation.json').read_text())
    reload_generation = anchor_generations(model, tokenizer, data)
    result['adapter_reload_generation'] = compare_generation(original_generation, reload_generation)
    write_json(output / 'verification.json', result)
    del model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    torch.set_float32_matmul_precision('highest')
    base, tokenizer, _ = load_model(spec['source_model'], 'float32', device, 'sdpa')
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False, local_files_only=True).eval()
    before = anchors(model, data['anchors'])
    expected_eos = (model.get_output_embeddings().token_adapter.trainable_tokens_delta['default'][0].detach().float().cpu().clone()
                    if arm == 'B' else raw_layer(model.get_output_embeddings()).weight[spec['eos_id']].detach().float().cpu().clone())
    fp32_generation = anchor_generations(model, tokenizer, data)
    native = model.merge_and_unload(safe_merge=True).eval()
    if native.get_input_embeddings().weight is not native.get_output_embeddings().weight:
        raise ValueError('merge broke base embedding/head tying')
    if not torch.equal(native.get_output_embeddings().weight[spec['eos_id']].detach().cpu(), expected_eos):
        raise ValueError('merge lost or altered the saved EOS row')
    merged = anchors(native, data['anchors'])
    torch.save(before, output / 'fp32_before.pt')
    torch.save(merged, output / 'fp32_merged.pt')
    result['fp32_merge'] = compare(before, merged, 'float32')
    result['merged_tying_and_eos_row_preserved'] = True
    config = json.loads((Path(spec['published_model']) / 'generation_config.json').read_text())
    native.generation_config = GenerationConfig.from_dict(config)
    # Retain only vectors/records. Full FP32 weights use one self-owned temporary
    # checkpoint at a time and are removed even if verification raises.
    scratch = output.parent.parent / '_scratch'
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'{arm}-merged-', dir=scratch) as directory:
        destination = Path(directory)
        native.to('cpu').save_pretrained(destination, safe_serialization=True)
        tokenizer.save_pretrained(destination)
        del native, model, base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        loaded, loaded_tokenizer, info = load_model(str(destination), 'float32', device, 'sdpa')
        disk = anchors(loaded, data['anchors'])
        torch.save(disk, output / 'fp32_reloaded.pt')
        result['fp32_disk_reload'] = compare(merged, disk, 'float32')
        result['native_loading'] = info
        result['native_tied'] = loaded.get_input_embeddings().weight is loaded.get_output_embeddings().weight
        result['native_eos_row_matches_saved_adapter'] = bool(torch.equal(
            loaded.get_output_embeddings().weight[spec['eos_id']].detach().cpu(), expected_eos))
        if not result['native_tied'] or not result['native_eos_row_matches_saved_adapter']:
            raise ValueError('serialized merged model lost EOS values or tying')
        native_gen = anchor_generations(loaded, loaded_tokenizer, data)
        result['fp32_merge_disk_generation'] = compare_generation(fp32_generation, native_gen)
        write_json(output / 'generation_roundtrip.json', {'adapter_reload': reload_generation,
                   'fp32_adapter': fp32_generation, 'fp32_native_disk': native_gen})
    result['temporary_full_checkpoint_removed'] = True
    result['numeric_checks_pass'] = all(item['numeric_close'] and item['argmax_same']
        for name in ('adapter_reload', 'fp32_merge', 'fp32_disk_reload') for item in result[name].values())
    result['generation_checks_pass'] = all(item['same_ids'] for name in
        ('adapter_reload_generation', 'fp32_merge_disk_generation') for item in result[name].values())
    result['scope'] = 'adapter saved/reloaded exactly; FP32 merge and full native disk round trip; no formal publication'
    write_json(output / 'verification.json', result)
    return result
